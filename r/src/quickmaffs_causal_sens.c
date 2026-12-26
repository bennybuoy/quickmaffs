/* Fixed-weight sensitivity and independent-control latent adjustment.
 * No global state or cross-gene floating point reductions. */
#include "qm_causal_sens.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
static int workers(uint32_t threads) {
    int n = omp_get_max_threads();
    return threads && threads < (unsigned)n ? (int)threads : n;
}
#endif
static int fits(uint64_t n, uint64_t p) { return n && p && n <= PTRDIFF_MAX / sizeof(double) / p; }
static int finite_vec(const double *x, size_t n) {
    if (!x)
        return 0;
    for (size_t i = 0; i < n; i++)
        if (!isfinite(x[i]))
            return 0;
    return 1;
}

/* Modified Lentz fraction for the incomplete beta. */
static double nz(double x) { return fabs(x) < 1e-290 ? copysign(1e-290, x) : x; }
static double beta_frac(double a, double b, double x) {
    double c = 1, d = 1 / nz(1 - (a + b) * x / (a + 1)), h = d;
    for (int i = 1; i <= 10000; i++) {
        double t = a + 2 * i, u = i * (b - i) * x / ((t - 1) * t);
        d = 1 / nz(1 + u * d);
        c = nz(1 + u / c);
        h *= d * c;
        u = -(a + i) * (a + b + i) * x / (t * (t + 1));
        d = 1 / nz(1 + u * d);
        c = nz(1 + u / c);
        h *= d * c;
        if (fabs(d * c - 1) < 4 * DBL_EPSILON)
            return h;
    }
    return NAN;
}
typedef struct {
    double df, log_norm;
} student;
static student law(double df) {
    if (isinf(df))
        return (student){df, 0.0};
    long double a = df / 2;
    /* Gamma ratio expansion avoids subtracting large log-gammas (critical on 64-bit long double). */
    long double lg = a > 64 ? logl(a) / 2 - 1 / (8 * a) + 1 / (192 * a * a * a) -
                                  1 / (640 * a * a * a * a * a)
                            : lgammal(a + 0.5L) - lgammal(a);
    return (student){df, (double)(lg - 0.57236494292470008707L)};
}
/* log P(|T| >= t); form both beta arguments directly near zero. */
static double logtail(student s, double t) {
    t = fabs(t);
    if (t == 0)
        return 0;
    if (isinf(t))
        return -INFINITY;
    if (isinf(s.df) || s.df >= 4096.0) {
        /* Hill (1970, Comm. ACM Alg. 395) normal-deviate transformation:
         * C^inf-smooth and < 1e-15 accurate for all df >= 4096, eliminating
         * Lentz beta_frac branch-switch steps on [9800, 1e12] under GK integration. */
        double z_h;
        if (isinf(s.df) || s.df > 1e15) {
            z_h = t;
        } else {
            double a_h = s.df - 0.5, b_h = 48.0 * a_h * a_h;
            double r_h = t / sqrt(s.df);
            double w_h = a_h * (r_h > 1e100 ? 2.0 * log(r_h) : log1p(r_h * r_h));
            z_h = sqrt(w_h);
            z_h += (((((0.4 * w_h + 3.3) * w_h + 24.0) * w_h + 85.5) /
                     (0.8 * w_h * w_h + 100.0 + b_h) +
                     w_h + 3.0) /
                    b_h) *
                   z_h;
        }
        if (z_h <= 26.0)
            return log(erfc(z_h * 0.70710678118654752440));
        double inv2 = 1.0 / (z_h * z_h);
        return -0.5 * z_h * z_h - log(z_h) - 0.22579135264472743236 +
               log1p(inv2 * (-1.0 + inv2 * (3.0 - inv2 * (15.0 - 105.0 * inv2))));
    }
    double a = s.df / 2, z = t / sqrt(s.df), v = z * z;
    double l = isinf(v) ? 2 * log(z) : log1p(v);
    double f = s.log_norm + log(z) - (a + .5) * l;
    if (v < 1.5 / (a + 1))
        return log1p(-exp(f) * 2 * beta_frac(.5, a, v / (1 + v)));
    return f + log(beta_frac(a, .5, 1 / (1 + v)) / a);
}
static double critical(student s, double alpha) {
    double lo = 0, hi = 1, l = log(alpha);
    while (logtail(s, hi) > l) {
        hi *= 2;
        if (!isfinite(hi))
            return NAN;
    }
    for (int i = 0; i < 65; i++) {
        double mid = (lo + hi) * .5, u = logtail(s, mid);
        if (isnan(u))
            return NAN;
        if (u > l)
            lo = mid;
        else
            hi = mid;
    }
    return hi;
}
typedef struct {
    student t;
    double d, se, gamma;
} integrand;
static double density(const integrand *f, double z) {
    double x = (f->d - f->gamma * z) / f->se, p = exp(logtail(f->t, x));
    return .398942280401432678 * exp(-.5 * z * z) * (x < 0 ? 2 - p : p);
}
/* Embedded Gauss 7 / Kronrod 15. Split at the tail transition explicitly. */
static double integrate(const integrand *f, double a, double b, double tol, int depth, double *err,
                        int *budget) {
    if (--*budget < 0)
        return NAN;
    static const double x[] = {.99145537112081264, .94910791234275852, .86486442335976907,
                               .74153118559939444, .58608723546769113, .40584515137739717,
                               .20778495500789847};
    static const double w[] = {.02293532201052922, .06309209262997855, .10479001032225018,
                               .14065325971552592, .16900472663926790, .19035057806478541,
                               .20443294007529889};
    static const double g[] = {.12948496616886969, .27970539148927667, .38183005050511894};
    double m = .5 * (a + b), h = .5 * (b - a), v = density(f, m), k = .20948214108472783 * v,
           r = .41795918367346939 * v;
    for (int j = 0; j < 7; j++) {
        v = density(f, m - h * x[j]) + density(f, m + h * x[j]);
        k += w[j] * v;
        if (j % 2)
            r += g[j / 2] * v;
    }
    double e = 4 * h * fabs(k - r);
    if (!isfinite(e))
        return NAN;
    if (e <= tol || e <= (h * fabs(k) < 1e-12 ? 1e-9 : 32 * DBL_EPSILON) * h * fabs(k)) {
        *err += e;
        return h * k;
    }
    if (!depth)
        return NAN;
    double left = integrate(f, a, m, tol / 2, depth - 1, err, budget);
    if (!isfinite(left))
        return NAN;
    return left + integrate(f, m, b, tol / 2, depth - 1, err, budget);
}
static double probability(integrand f, double *err) {
    int budget = 8192;
    *err = 0;
    if (f.d <= 0)
        return 1;
    if (f.se == 0)
        return f.gamma == 0 ? 0 : erfc(f.d / (sqrt(2) * f.gamma));
    if (f.gamma == 0)
        return exp(logtail(f.t, f.d / f.se));
    double center = f.d / f.gamma, span = 8 * f.se / f.gamma;
    double cuts[] = {-10, -5, -2, 0, 2, 5, 10, center - span, center, center + span};
    double a = -10, p = 0;
    while (a < 10) {
        double b = 10;
        for (int j = 0; j < 10; j++)
            if (cuts[j] > a && cuts[j] < b)
                b = cuts[j];
        p += integrate(&f, a, b, 2e-14, 28, err, &budget);
        a = b;
    }
    if (p < 1e-10) {
        /* Relative accuracy in the far tail. Include the Gaussian mass
         * beyond ten sigma, resolving its narrow Student transition. */
        a = -39;
        p = 0;
        *err = 0;
        while (a < 39) {
            double b = fmin(a + 1, 39);
            for (int j = 7; j < 10; j++)
                if (cuts[j] > a && cuts[j] < b)
                    b = cuts[j];
            double pilot = 0, approx = integrate(&f, a, b, 1, 1, &pilot, &budget);
            p += integrate(&f, a, b, fmax(1e-305, fmax(approx, erfc(center / sqrt(2))) * 1e-10), 36,
                           err, &budget);
            a = b;
        }
    }
    *err += 8 * DBL_EPSILON * p + (p >= 1e-10 ? 4e-23 : 0);
    return p;
}
typedef struct {
    student t;
    double L, prior_ratio, target, k, alpha;
} scenario;
static double bias(scenario s, double a, double b) {
    return s.L * sqrt(a * b) * exp(-.5 * log1p(-a));
}
static double adjusted(scenario s, double a, double b) {
    return s.L * sqrt(((1 - b) + s.prior_ratio) / s.t.df) * exp(-.5 * log1p(-a));
}
static double witness(scenario s, double a, double b) {
    return fmin(b, (1 + s.prior_ratio) * a / (a + s.k * s.k / s.t.df));
}
static double margin(scenario s, double a, double b) {
    return bias(s, a, b) + s.k * adjusted(s, a, b);
}
static double rv(scenario s, double target, int box) {
    if (target <= margin(s, 0, 0))
        return 0;
    double lo = 0, hi = 1;
    for (int i = 0; i < 64; i++) {
        double r = (lo + hi) / 2;
        if (r == 1)
            break;
        if (margin(s, r, box ? witness(s, r, r) : r) < target)
            lo = r;
        else
            hi = r;
    }
    return hi;
}
/* Invert the convolution at the target directly. J >= target iff max P
 * >= alpha, so no nested quantile root is needed. For x=sqrt(b), conditional
 * on the Student mixing variance V, the normal argument is
 * y=(target-A*x)/sqrt(gamma^2+K*(c-x^2)*V). P increases up to A*c/target
 * for every V. On [l,h] beyond that, -P'' <= sqrt(2/pi) E[max(y'',0)]
 * <= target*(1+3*h^2/(c-h^2))/(sqrt(K)*(c-h^2)^1.5), since
 * E[V^(-1/2)] <= 1. Thus chord interpolation plus M*width^2/8
 * bounds the interior, even at a stationary maximum. */
typedef struct {
    scenario s;
    double a, g;
    int budget;
    double found;
} search;
typedef struct {
    double p, e;
} estimate;
static estimate evaluate(search *f, double x) {
    scenario s = f->s;
    integrand i = {s.t, s.target - bias(s, f->a, x * x), adjusted(s, f->a, x * x), f->g};
    estimate val;
    val.p = probability(i, &val.e);
    return val;
}
/* 1 = certified crossing, -1 = below, 0 = unresolved. */
static int split(search *f, double l, double h, estimate u, estimate v, int depth) {
    if (u.p - u.e >= f->s.alpha || v.p - v.e >= f->s.alpha) {
        f->found = u.p - u.e > v.p - v.e ? l * l : h * h;
        return 1;
    }
    if (!isfinite(u.p + v.p))
        return 0;
    double t = (1 - h * h) + f->s.prior_ratio;
    if (t == 0) {
        /* For the saturated outcome bound the chord curvature diverges.
         * Bound the bias at the right and the SE at the left endpoint. */
        double err;
        double upper = probability((integrand){f->s.t, f->s.target - bias(f->s, f->a, h * h),
                                               adjusted(f->s, f->a, l * l), f->g},
                                   &err);
        if (upper + err < f->s.alpha)
            return -1;
    }
    double M =
        t == 0 ? INFINITY : f->s.target * (1 + 3 * h * h / t) / (t * adjusted(f->s, f->a, h * h));
    if (fmax(u.p + u.e, v.p + v.e) + M * (h - l) * (h - l) / 8 < f->s.alpha)
        return -1;
    if (!depth || --f->budget < 0)
        return 0;
    double mid = (l + h) / 2;
    estimate w = evaluate(f, mid);
    int i = split(f, mid, h, w, v, depth - 1);
    if (i == 1)
        return 1;
    int j = split(f, l, mid, u, w, depth - 1);
    return j == 1 ? 1 : (i && j ? -1 : 0);
}
static int cross_at(scenario s, double a, double b, double g, double *found) {
    if (g == 0) {
        *found = witness(s, a, b);
        return margin(s, a, *found) >= s.target ? 1 : -1;
    }
    if (a == 0)
        b = 0;
    search f = {s, a, g, 2048, NAN};
    double h = sqrt(b), l = fmin(h, bias(s, a, 1) * (1 + s.prior_ratio) / s.target);
    estimate v = evaluate(&f, h);
    if (l >= h) {
        *found = b;
        return v.p - v.e >= s.alpha ? 1 : (v.p + v.e < s.alpha ? -1 : 0);
    }
    estimate u = evaluate(&f, l);
    int result = split(&f, l, h, u, v, 40);
    *found = fmin(b, f.found);
    return result;
}
static int crossing(scenario s, double a, double b, double g) {
    double found;
    return cross_at(s, a, b, g, &found);
}
/* Inversion in the effect coordinate gives the actual adverse margin.
 * Retain a feasible witness for the lower endpoint throughout bisection. */
static int objective(scenario s, double a, double b, double g, double bounds[2], double *found) {
    double lo = margin(s, a, *found), hi = lo + g;
    if (g == 0) {
        bounds[0] = bounds[1] = lo;
        return 1;
    }
    if (!isfinite(hi) || hi <= lo)
        return 0;
    double trial = 0;
    for (int i = 0;; i++) {
        s.target = hi;
        int code = cross_at(s, a, b, g, &trial);
        if (code < 0)
            break;
        if (i > 80 || !isfinite(hi * 2))
            return 0;
        hi *= 2;
    }
    for (int i = 0; i < 100 && hi - lo > 2e-10; i++) {
        s.target = lo + (hi - lo) * .5;
        int code = cross_at(s, a, b, g, &trial);
        if (!code) {
            if (hi - lo <= 8e-9)
                break;
            s.target = lo + (hi - lo) * .375;
            code = cross_at(s, a, b, g, &trial);
            if (!code)
                return 0;
        }
        if (code > 0) {
            lo = s.target;
            *found = trial;
        } else
            hi = s.target;
    }
    if (hi - lo > 1e-8)
        return 0;
    bounds[0] = lo;
    bounds[1] = hi;
    return 1;
}
static int frontier(scenario s, double a, double b, double g, int conf, double out[2]) {
    out[0] = out[1] = NAN;
    if (s.target <= 0) {
        out[0] = out[1] = 0;
        return 1;
    }
    int start = conf ? crossing(s, 0, 0, g) : crossing(s, a, b, 0);
    if (start == 1) {
        out[0] = out[1] = 0;
        return 1;
    }
    if (!start)
        return 0;
    double lo = 0, hi = conf ? 1 : s.target;
    if (!conf) {
        while (crossing(s, a, b, hi) != 1) {
            hi *= 2;
            if (!isfinite(hi))
                return 0;
        }
    }
    for (int i = 0; i < 100 && hi - lo > 2e-10; i++) {
        double mid = lo + (hi - lo) * .5;
        int sign = conf ? crossing(s, mid, mid, g) : crossing(s, a, b, mid);
        if (!sign) {
            if (hi - lo <= 8e-9)
                break;
            mid = lo + (hi - lo) * .375;
            sign = conf ? crossing(s, mid, mid, g) : crossing(s, a, b, mid);
            if (!sign)
                return 0;
        }
        if (sign > 0)
            hi = mid;
        else
            lo = mid;
    }
    if (hi - lo > 1e-8)
        return 0;
    out[0] = lo;
    out[1] = hi;
    return 1;
}
static int sensitivity(qm_sens_in in, qm_sens_out *o, qm_sens_options op, qm_sens_details *d) {
    *o = (qm_sens_out){NAN, NAN,        NAN,        NAN,        NAN, NAN, NAN,
                       NAN, {NAN, NAN}, {NAN, NAN}, {NAN, NAN}, NAN, 0,   0};
    if (d)
        *d = (qm_sens_details){NAN, NAN,        NAN,        NAN, NAN,
                               NAN, {NAN, NAN}, {NAN, NAN}, NAN, {NAN, NAN}};
    double a = in.a, b = in.b;
    double args[] = {in.theta, in.rss, in.info,  in.df, in.d0,    in.s02,     a,
                     b,        in.mu,  in.gamma, in.q,  in.alpha, op.tau_min, op.scale_bound};
    if (!finite_vec(args, sizeof(args) / sizeof(double)) || in.rss < 0 || in.info < 0 ||
        in.d0 < 0 || in.s02 < 0 || a < 0 || a > 1 || b < 0 || b > 1 || in.gamma < 0 || in.q < 0 ||
        in.q > 1 || in.alpha <= 0 || in.alpha >= 1 || op.tau_min < 0 || op.scale_bound < 0)
        return QM_CS_BAD_INPUT;
    if (in.evidence || (in.mode & ~(QM_CS_NO_FRONTIER | QM_CS_BENCHMARK)))
        return QM_CS_UNSUPPORTED;
    if (in.df <= 1)
        return QM_CS_DF;
    if (!in.info)
        return QM_CS_ALIAS;
    if (!in.rss)
        return QM_CS_DEGENERATE;
    if (in.mode & QM_CS_BENCHMARK) {
        double kd = in.mult, ky = op.mult_y == 0 ? kd : op.mult_y;
        if (!(kd > 0 && ky > 0 && isfinite(kd + ky)))
            return QM_CS_BAD_INPUT;
        if (a >= 1 / (1 + kd))
            return QM_CS_UNBOUNDED;
        double h = sqrt(kd * a / (1 - kd * a)) * sqrt(a / (1 - a));
        a = kd * a / (1 - a);
        double m = sqrt(ky) + h;
        if (b == 1 || h >= 1 || m * m * b >= (1 - h * h) * (1 - b)) {
            b = 1;
            o->flags |= QM_CS_SATURATED;
        } else
            b = m * m * b / ((1 - h * h) * (1 - b));
    }
    if (a >= 1)
        return QM_CS_UNBOUNDED;
    double center = in.theta + in.mu, rss = in.rss, nu = in.df + in.d0 - 1;
    scenario s = {
        law(nu), sqrt(rss) / sqrt(in.info), in.d0 * in.s02 / rss, fabs(center) - op.tau_min, 0,
        in.alpha};
    s.k = critical(s.t, in.alpha);
    double target = in.q * fabs(in.theta), f = target / s.L;
    if (!isfinite(s.k + s.L + s.prior_ratio + s.target + nu) || !s.L)
        return QM_CS_NO_CONVERGENCE;
    o->nu = nu;
    o->bias = bias(s, a, b);
    o->se = adjusted(s, a, b);
    o->point_lo = center - o->bias;
    o->point_hi = center + o->bias;
    o->rv_q = f > 1 ? 2 / (hypot(1, 2 / f) + 1) : 2 * f / (hypot(f, 2) + f);
    o->rv_diag = rv(s, target, 0);
    o->rv_box = rv(s, target, 1);
    o->witness_b = witness(s, a, b);
    double distance = fmax(0, s.target - o->bias), err;
    double p = probability((integrand){s.t, distance, o->se, in.gamma}, &err);
    if (!isfinite(p + o->se + o->bias + err) || err > 5e-9)
        return QM_CS_NO_CONVERGENCE;
    o->p[0] = fmax(0, p - err);
    o->p[1] = fmin(1, p + err);
    if (d) {
        d->a = a;
        d->b = b;
        d->margin = margin(s, a, o->witness_b);
        d->scale_bound_star = fmax(0, s.target - d->margin);
        d->lower = o->point_lo - op.scale_bound;
        d->upper = o->point_hi + op.scale_bound;
        d->log_p = !in.gamma && distance > 0 ? logtail(s.t, distance / o->se) : log(p);
    }
    if (in.mode & QM_CS_NO_FRONTIER)
        return QM_CS_OK;
    double tmp[2];
    if (!objective(s, a, b, in.gamma, d ? d->joint_margin : tmp, &o->witness_b))
        return QM_CS_NO_CONVERGENCE;
    if (!frontier(s, a, b, 0, 0, o->gamma_star) || !frontier(s, 0, 0, in.gamma, 1, o->conf_star))
        return QM_CS_NO_CONVERGENCE;
    if (d) {
        if (!a && !b)
            memcpy(d->long_gamma, o->gamma_star, sizeof(d->long_gamma));
        else if (!frontier(s, 0, 0, 0, 0, d->long_gamma))
            return QM_CS_NO_CONVERGENCE;
        s.t = law(nu + 1);
        s.k = critical(s.t, in.alpha);
        if (!frontier(s, 0, 0, 0, 0, d->short_gamma))
            return QM_CS_NO_CONVERGENCE;
    }
    return QM_CS_OK;
}
int32_t qm_sensitivity_ex_c(uint32_t abi, uint64_t rows, const qm_sens_in *in, qm_sens_out *out,
                            uint32_t threads, const qm_sens_options *op, qm_sens_details *det) {
    if (abi != QM_CS_ABI || !in || !out || !rows || rows > PTRDIFF_MAX / sizeof(*out))
        return QM_CS_BAD_INPUT;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers(threads))
#else
    (void)threads;
#endif
    for (int64_t j = 0; j < (int64_t)rows; j++) {
        int status =
            sensitivity(in[j], out + j, op ? op[j] : (qm_sens_options){0}, det ? det + j : NULL);
        out[j].status = status;
    }
    return QM_CS_OK;
}
int32_t qm_sensitivity_bounds_c(uint32_t abi, uint64_t rows, const qm_sens_in *in, qm_sens_out *out,
                                uint32_t threads) {
    return qm_sensitivity_ex_c(abi, rows, in, out, threads, NULL, NULL);
}

/* Work matrices are column major to keep Householder vectors contiguous. */
static double dot(size_t n, const double *x, const double *y) {
    double s = 0, e = 0;
    for (size_t i = 0; i < n; i++) {
        double v = x[i] * y[i] - e, t = s + v;
        e = (t - s) - v;
        s = t;
    }
    return s;
}
/* Scale before squaring so a change of nuisance units cannot erase a column. */
static double norm(size_t n, const double *x) {
    double scale = 0, ss = 0;
    for (size_t i = 0; i < n; i++) {
        double a = fabs(x[i]);
        if (!isfinite(a))
            return NAN;
        if (a > scale) {
            double t = scale / a;
            ss = 1 + ss * t * t;
            scale = a;
        } else if (a > 0) {
            double t = a / scale;
            ss += t * t;
        }
    }
    return scale * sqrt(ss);
}
static void axpy(size_t n, double *y, double a, const double *x) {
    for (size_t i = 0; i < n; i++)
        y[i] += a * x[i];
}
static void reflect(size_t n, const double *v, double *y) { axpy(n, y, -2 * dot(n, v, y), v); }
static void swap_cols(size_t n, double *x, double *y) {
    for (size_t i = 0; i < n; i++) {
        double t = x[i];
        x[i] = y[i];
        y[i] = t;
    }
}
static double tolerance(size_t n) { return 32 * DBL_EPSILON * n; }
static size_t qr(size_t n, size_t p, double *a) {
    for (size_t j = 0; j < p; j++) {
        double *v = a + j * n, t = norm(n, v);
        if (!isfinite(t))
            return SIZE_MAX;
        if (t > 0)
            for (size_t i = 0; i < n; i++)
                v[i] /= t;
    }
    size_t r = 0;
    for (; r < p && r < n; r++) {
        size_t pivot = r;
        double best = 0;
        for (size_t j = r; j < p; j++) {
            double t = norm(n - r, a + n * j + r);
            if (!isfinite(t))
                return SIZE_MAX;
            if (t > best) {
                best = t;
                pivot = j;
            }
        }
        if (best <= tolerance(n))
            break;
        double *v = a + n * r + r;
        swap_cols(n - r, v, a + n * pivot + r);
        v[0] += copysign(best, v[0]);
        double s = norm(n - r, v);
        if (!(s > 0 && isfinite(s)))
            return SIZE_MAX;
        for (size_t i = 0; i < n - r; i++)
            v[i] /= s;
        for (size_t j = r + 1; j < p; j++)
            reflect(n - r, v, a + n * j + r);
    }
    return r;
}
static void project(size_t n, size_t r, const double *a, double *v) {
    for (size_t j = 0; j < r; j++)
        reflect(n - j, a + n * j + j, v + j);
    memset(v, 0, r * sizeof(double));
    while (r) {
        r--;
        reflect(n - r, a + n * r + r, v + r);
    }
}
static int valid(const qm_lat_in *in) {
    return in && fits(in->n, in->g) && in->n <= INT_MAX && in->p <= INT_MAX && in->m <= INT_MAX &&
           fits(in->n, in->p + in->m + 16) && in->y && (!in->p || in->x);
}
static int weights(const qm_lat_in *in, size_t g, double *sw) {
    for (size_t i = 0; i < in->n; i++) {
        double w = in->w ? in->w[g * in->n + i] : 1;
        if (!(w > 0 && isfinite(w)))
            return 0;
        sw[i] = sqrt(w);
    }
    return 1;
}
static int regression(size_t n, size_t p, double *a, double *d, double *y, qm_geometry *o) {
    double original = norm(n, d), ys = norm(n, y);
    size_t rank = qr(n, p, a);
    if (rank == SIZE_MAX || !isfinite(original) || !isfinite(ys))
        return QM_CS_BAD_INPUT;
    project(n, rank, a, d);
    project(n, rank, a, y);
    o->info = dot(n, d, d);
    o->df = (double)n - rank - 1;
    if (!isfinite(o->info))
        return QM_CS_BAD_INPUT;
    if (sqrt(o->info) <= original * tolerance(n))
        return QM_CS_ALIAS;
    if (o->df < 1)
        return QM_CS_DF;
    o->theta = dot(n, y, d) / o->info;
    axpy(n, y, -o->theta, d);
    o->rss = dot(n, y, y);
    if (!isfinite(o->rss + fabs(o->theta)))
        return QM_CS_BAD_INPUT;
    if (sqrt(o->rss) <= ys * tolerance(n)) {
        o->rss = 0;
        return QM_CS_DEGENERATE;
    }
    return QM_CS_OK;
}
/* Eliminate the coefficient with largest |c|, so its design column / c
 * multiplies theta and all remaining columns span the null of c'. */
static int geometry(const qm_lat_in *in, size_t g, const double *c, size_t pivot,
                    const uint8_t *omit, qm_geometry *o, double *buf) {
    size_t n = in->n, p = in->p;
    double *sw = buf, *d = sw + n, *y = d + n, *a = y + n;
    if (!weights(in, g, sw))
        return QM_CS_BAD_INPUT;
    for (int pass = 0; pass < 1 + (omit != NULL); pass++) {
        size_t k = 0;
        for (size_t i = 0; i < n; i++) {
            d[i] = sw[i] * in->x[i * p + pivot] / c[pivot];
            y[i] = sw[i] * in->y[g * n + i];
        }
        for (size_t j = 0; j < p; j++)
            if (j != pivot && !(pass && omit[j])) {
                for (size_t i = 0; i < n; i++)
                    a[k * n + i] =
                        sw[i] * (in->x[i * p + j] - (c[j] / c[pivot]) * in->x[i * p + pivot]);
                k++;
            }
        qm_geometry reduced = {0};
        int status = regression(n, k, a, d, y, pass ? &reduced : o);
        if (status)
            return status;
        if (pass) {
            o->block_rank = (uint32_t)(reduced.df - o->df);
            if (o->block_rank) {
                o->x = fmax(0, 1 - o->info / reduced.info);
                o->y = fmax(0, 1 - o->rss / reduced.rss);
            }
        }
    }
    return QM_CS_OK;
}
int32_t qm_geometry_c(uint32_t abi, const qm_lat_in *in, const double *c, const uint8_t *omit,
                      qm_geometry *out, uint32_t threads) {
    if (abi != QM_CS_ABI || !valid(in) || !in->p || !finite_vec(c, in->p) || !out ||
        !finite_vec(in->x, in->n * in->p) || in->g > PTRDIFF_MAX / sizeof(*out))
        return QM_CS_BAD_INPUT;
    size_t pivot = 0;
    for (size_t j = 0; j < in->p; j++) {
        if (omit && omit[j] && c[j] != 0)
            return QM_CS_BAD_INPUT;
        if (fabs(c[j]) > fabs(c[pivot]))
            pivot = j;
    }
    if (!c[pivot])
        return QM_CS_BAD_INPUT;
#ifdef _OPENMP
#pragma omp parallel num_threads(workers(threads))
#else
    (void)threads;
#endif
    {
        double *buf = calloc(in->n * (in->p + 3), sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t g = 0; g < (int64_t)in->g; g++) {
            qm_geometry o = {NAN, NAN, NAN, NAN, NAN, NAN, 0, 0};
            o.status = buf ? geometry(in, g, c, pivot, omit, &o, buf) : QM_CS_BAD_INPUT;
            out[g] = o;
        }
        free(buf);
    }
    return QM_CS_OK;
}

/* One-sided Jacobi. Optional rotation matrix also maps held-out rows.
 * For a wide control panel diagonalise its transpose in factor_space. */
static int jacobi(size_t n, size_t m, double *a, double *rot, size_t k, double *sigma) {
    if (rot) {
        memset(rot, 0, m * m * sizeof(double));
        for (size_t j = 0; j < m; j++)
            rot[j * m + j] = 1;
    }
    double largest = 0;
    for (size_t i = 0; i < m; i++)
        largest = fmax(largest, norm(n, a + n * i));
    double cutoff = tolerance(n + m) * largest;
    if (!(largest > 0 && isfinite(largest)))
        return QM_CS_NO_ANCHOR;
    for (int sweep = 0;; sweep++) {
        int changed = 0;
        for (size_t i = 0; i < m; i++)
            for (size_t j = i + 1; j < m; j++) {
                double *x = a + n * i, *y = a + n * j, xx = dot(n, x, x), yy = dot(n, y, y),
                       xy = dot(n, x, y);
                if (fmin(xx, yy) <= cutoff * cutoff ||
                    fabs(xy) <= 8 * DBL_EPSILON * sqrt(xx) * sqrt(yy))
                    continue;
                double tau = (yy - xx) / (2 * xy),
                       t = copysign(1, tau) / (fabs(tau) + hypot(1, tau)), c = 1 / hypot(1, t),
                       s = c * t;
                for (int pass = 0; pass < 1 + (rot != NULL); pass++) {
                    if (pass) {
                        x = rot + m * i;
                        y = rot + m * j;
                    }
                    for (size_t r = 0; r < (pass ? m : n); r++) {
                        double u = x[r];
                        x[r] = c * u - s * y[r];
                        y[r] = s * u + c * y[r];
                    }
                }
                changed = 1;
            }
        if (!changed)
            break;
        if (sweep >= 99)
            return QM_CS_NO_CONVERGENCE;
    }
    for (size_t i = 0; i < k; i++) {
        size_t pivot = i;
        double best = 0;
        for (size_t j = i; j < m; j++) {
            double v = norm(n, a + j * n);
            if (v > best) {
                best = v;
                pivot = j;
            }
        }
        if (best <= cutoff)
            return QM_CS_NO_ANCHOR;
        swap_cols(n, a + i * n, a + pivot * n);
        if (rot)
            swap_cols(m, rot + i * m, rot + pivot * m);
        for (size_t r = 0; r < n; r++)
            a[i * n + r] /= best;
        *sigma = best;
    }
    return QM_CS_OK;
}
static int factor_space(size_t n, size_t m, size_t k, double *z, double *scores, double *sigma,
                        double *discard) {
    if (!k)
        return QM_CS_OK;
    int status;
    if (m <= n) {
        status = jacobi(n, m, z, NULL, k, sigma);
        if (!status) {
            memcpy(scores, z, n * k * sizeof(double));
            for (size_t j = k; j < m; j++)
                *discard = fmax(*discard, norm(n, z + n * j));
        }
    } else {
        double *b = calloc(n * m, sizeof(double)), *rot = calloc(n * n, sizeof(double));
        if (!b || !rot) {
            free(b);
            free(rot);
            return QM_CS_BAD_INPUT;
        }
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < m; j++)
                b[i * m + j] = z[j * n + i];
        status = jacobi(m, n, b, rot, k, sigma);
        if (!status) {
            memcpy(scores, rot, n * k * sizeof(double));
            for (size_t j = k; j < n; j++)
                *discard = fmax(*discard, norm(m, b + m * j));
        }
        free(b);
        free(rot);
    }
    return status;
}

/* Fold-local ridge. Training-only Jacobi rotations and scaling are applied
 * to validation rows. Augmented QR via twice-reorthogonalised columns
 * transports the training least-squares predictor to those rows. */
static int fold_fit(const qm_lat_in *in, size_t g, const double *sw, int outer, int inner,
                    double ridge, double *v, double *u, double *loss, double *space,
                    double *minimum) {
    size_t n = in->n, p = in->p, k = in->k, m = k ? in->m : 0, r = p + k + 1, h = n + r;
    const int32_t *fold = in->fold;
    double *a = space, *z = a + h * r, *rot = z + n * m, *tw = rot + (m > n ? n * k : m * m),
           *yw = tw + h, *d = yw + h;
    memset(space, 0, (h * r + n * m + (m > n ? n * k : m * m) + 3 * h) * sizeof(double));
    double total = 0, sigma = 0;
    int count = 0;
    for (size_t i = 0; i < n; i++) {
        int train = fold[i] != outer && fold[i] != inner;
        a[i] = train ? sw[i] : 0;
        total += a[i] * a[i];
        count += train;
        d[i] = sw[i] * in->t[i];
        tw[i] = d[i];
        yw[i] = sw[i] * in->y[n * g + i];
    }
    if (count <= 1 || !(total > 0))
        return QM_CS_DF;
    for (size_t j = 0; j < p + m; j++) {
        double *col = j < p ? a + h * (j + 1) : z + n * (j - p);
        double mean = 0, ss = 0;
        for (size_t i = 0; i < n; i++) {
            col[i] = j < p ? in->x[i * p + j] : in->z[i * m + j - p];
            mean += a[i] * a[i] * col[i];
        }
        mean /= total;
        for (size_t i = 0; i < n; i++) {
            col[i] = (col[i] - mean) * sw[i];
            if (a[i])
                ss += col[i] * col[i];
        }
        double scale = sqrt(ss) > tolerance(n) * fabs(mean) * sqrt(total) ? sqrt(total / ss) : 0;
        for (size_t i = 0; i < n; i++) {
            if (j < p && !scale && !a[i] && fabs(col[i]) > tolerance(n) * fabs(mean) * sw[i])
                return QM_CS_UNIDENTIFIED;
            col[i] *= scale;
        }
        if (j >= p)
            for (size_t i = 0; i < n; i++)
                if (!a[i])
                    col[i] = 0;
    }
    if (k) {
        /* Centring only affects the intercept. Recover held-out scores by
         * applying the same training means, scales and right singular vectors. */
        double discard = 0;
        int code = m > n ? factor_space(n, m, k, z, rot, &sigma, &discard)
                         : jacobi(n, m, z, rot, k, &sigma);
        if (code)
            return code;
        for (size_t j = 0; j < m; j++) {
            double mean = 0, ss = 0;
            for (size_t i = 0; i < n; i++)
                mean += a[i] * a[i] * in->z[i * m + j];
            mean /= total;
            for (size_t i = 0; i < n; i++) {
                double t = a[i] * (in->z[i * m + j] - mean);
                ss += t * t;
            }
            if (sqrt(ss) <= tolerance(n) * fabs(mean) * sqrt(total))
                continue;
            for (size_t l = 0; l < k; l++) {
                double loading = m > n ? dot(n, z + j * n, rot + l * n) : rot[l * m + j];
                for (size_t i = 0; i < n; i++)
                    a[(1 + p + l) * h + i] +=
                        sw[i] * (in->z[i * m + j] - mean) * sqrt(total / ss) * loading;
            }
        }
    }
    if (m > n)
        for (size_t l = 0; l < k; l++) {
            double *v = a + (1 + p + l) * h, ss = 0;
            for (size_t i = 0; i < n; i++)
                if (a[i])
                    ss += v[i] * v[i];
            if (!(ss > 0))
                return QM_CS_NO_ANCHOR;
            for (size_t i = 0; i < n; i++)
                v[i] /= sqrt(sqrt(ss));
        }
    for (size_t i = 0; i < n; i++)
        a[i] = sw[i];
    double base_ss = 0;
    /* Exact training support test before introducing ridge. */
    for (int pass = 0; pass < 2; pass++) {
        double *b = a + h * r + n * m + (m > n ? n * k : m * m) + 3 * h;
        memcpy(b, a, h * r * sizeof(double));
        for (size_t j = 0; j < r; j++) {
            if (!pass && j == p + 1)
                for (size_t i = 0; i < n; i++)
                    if (fold[i] != outer && fold[i] != inner)
                        base_ss += d[i] * d[i];
            double *col = b + j * h;
            if (pass && j)
                col[n + j] = sqrt(ridge);
            for (int repeat = 0; repeat < 2; repeat++)
                for (size_t l = 0; l < j; l++) {
                    double *prev = b + l * h, c = 0;
                    for (size_t i = 0; i < h; i++)
                        if (i >= n || (fold[i] != outer && fold[i] != inner))
                            c += prev[i] * col[i];
                    axpy(h, col, -c, prev);
                }
            double ss = 0, ct = 0, cy = 0;
            for (size_t i = 0; i < h; i++)
                if (i >= n || (fold[i] != outer && fold[i] != inner)) {
                    ss += col[i] * col[i];
                    ct += col[i] * (pass ? tw[i] : d[i]);
                    cy += col[i] * yw[i];
                }
            if (sqrt(ss) <= tolerance(h) * sqrt(total)) {
                if (!pass && norm(n, col) > tolerance(h) * sqrt(total))
                    return QM_CS_UNIDENTIFIED;
                memset(col, 0, h * sizeof(double));
                continue;
            }
            for (size_t i = 0; i < h; i++)
                col[i] /= sqrt(ss);
            if (pass) {
                axpy(h, tw, -ct / sqrt(ss), col);
                axpy(h, yw, -cy / sqrt(ss), col);
            } else
                axpy(h, d, -ct / sqrt(ss), col);
        }
        if (!pass) {
            double ss = 0, orig = 0;
            for (size_t i = 0; i < n; i++)
                if (fold[i] != outer && fold[i] != inner) {
                    ss += d[i] * d[i];
                    orig += tw[i] * tw[i];
                }
            if (sqrt(ss) <= tolerance(n) * sqrt(orig)) {
                *minimum = 0;
                return QM_CS_UNIDENTIFIED;
            }
            if (k)
                *minimum = fmin(*minimum, ss / base_ss);
            if (*minimum < in->min_overlap)
                return QM_CS_WEAK;
        }
    }
    for (size_t i = 0; i < n; i++) {
        if (inner < 0 && fold[i] == outer) {
            v[i] = tw[i];
            u[i] = yw[i];
        }
        if (inner >= 0 && fold[i] == inner)
            *loss += tw[i] * tw[i] + yw[i] * yw[i];
    }
    return QM_CS_OK;
}
static int dml(const qm_lat_in *in, size_t g, const double *sw, const int32_t *cluster, double *v,
               double *u, double *scores, double *theta, double *se, double *rss, double *info,
               double *minimum) {
    size_t n = in->n, r = in->p + in->k + 1, h = n + r, m = in->k ? in->m : 0;
    if (!fits(h, 2 * r + 4) || !fits(m + 1, 2 * n + 1))
        return QM_CS_BAD_INPUT;
    size_t len = h * (2 * r + 3) + n * m + (m > n ? n * in->k : m * m);
    if (len > PTRDIFF_MAX / sizeof(double))
        return QM_CS_BAD_INPUT;
    double *space = calloc(len, sizeof(double));
    if (!space)
        return QM_CS_BAD_INPUT;
    int code = QM_CS_OK;
    for (int outer = 0; outer < (int)in->folds; outer++) {
        double ridge = in->ridge;
        if (ridge < 0) {
            double best = INFINITY;
            for (double lambda = .01; lambda <= 100; lambda *= 10) {
                double loss = 0;
                for (int inner = 0; inner < (int)in->folds; inner++)
                    if (inner != outer) {
                        code =
                            fold_fit(in, g, sw, outer, inner, lambda, v, u, &loss, space, minimum);
                        if (code)
                            goto done;
                    }
                if (loss < best) {
                    best = loss;
                    ridge = lambda;
                }
            }
        }
        code = fold_fit(in, g, sw, outer, -1, ridge, v, u, NULL, space, minimum);
        if (code)
            goto done;
    }
    *info = dot(n, v, v);
    if (!(*info > 0)) {
        code = QM_CS_UNIDENTIFIED;
        goto done;
    }
    *theta = dot(n, u, v) / *info;
    axpy(n, u, -*theta, v);
    *rss = dot(n, u, u);
    memset(scores, 0, n * sizeof(double));
    for (size_t i = 0; i < n; i++)
        scores[cluster ? (size_t)cluster[i] : i] += v[i] * u[i];
    *se = norm(n, scores) / *info;
    if (!isfinite(*se + fabs(*theta)) || !(*se > 0))
        code = QM_CS_DEGENERATE;
done:
    free(space);
    return code;
}

static int latent(const qm_lat_in *in, qm_lat_out *out, const qm_lat_details *extra, size_t g,
                  double *buf) {
    size_t n = in->n, p = in->p, k = in->k, m = in->m;
    double *sw = buf, *d = sw + n, *y = d + n, *a = y + n, *z = a + (p + k) * n, *tmp = z + n * m;
    if (!weights(in, g, sw))
        return QM_CS_BAD_INPUT;
    for (size_t i = 0; i < n; i++) {
        d[i] = sw[i] * in->t[i];
        y[i] = sw[i] * in->y[g * n + i];
        for (size_t j = 0; j < p; j++)
            a[n * j + i] = sw[i] * in->x[p * i + j];
    }
    qm_geometry base = {0};
    int status = regression(n, p, a, d, y, &base);
    if (status && status != QM_CS_DEGENERATE)
        return status;
    if (extra && extra->unadjusted)
        extra->unadjusted[g] = base.theta;
    if (status)
        return status;
    if (base.df < in->min_df)
        return QM_CS_DF;
    if (k > m || k >= n || (!k && in->mode != QM_CS_WLS && in->mode != QM_CS_DML))
        return QM_CS_NO_ANCHOR;
    size_t rank = n - (size_t)base.df - 1;
    double sigma = NAN, eta = 0, discard = 0;
    if (k && in->mode != QM_CS_DML) {
        for (size_t j = 0; j < m; j++) {
            double *col = z + n * j;
            for (size_t i = 0; i < n; i++)
                col[i] = sw[i] * in->z[i * m + j];
            double orig = norm(n, col);
            project(n, rank, a, col);
            if (in->mode == QM_CS_PRECISION_ONLY)
                axpy(n, col, -dot(n, col, d) / base.info, d);
            if (norm(n, col) <= orig * tolerance(n))
                memset(col, 0, n * sizeof(double));
        }
        status = factor_space(n, m, k, z, a + p * n, &sigma, &discard);
        if (status)
            return status;
        if (extra && extra->sigma_k)
            extra->sigma_k[g] = sigma;
        if (out->scores && g == 0 && in->mode != QM_CS_DML)
            for (size_t j = 0; j < k; j++)
                for (size_t i = 0; i < n; i++)
                    out->scores[i * k + j] = a[(p + j) * n + i] / sw[i];
    }
    /* Restore the restricted residualised outcome. */
    axpy(n, y, base.theta, d);
    for (size_t j = 0; j < k && in->mode != QM_CS_DML; j++) {
        double *col = a + (p + j) * n;
        axpy(n, d, -dot(n, d, col), col);
        axpy(n, y, -dot(n, y, col), col);
    }
    double info = dot(n, d, d), overlap = fmin(1, info / base.info), df = base.df - k;
    out->overlap[g] = overlap;
    if (!isfinite(info))
        return QM_CS_BAD_INPUT;
    if (sqrt(overlap) <= tolerance(n))
        return QM_CS_UNIDENTIFIED;
    if (in->mode == QM_CS_BOUNDED_PROXY) {
        if (!in->signal_cap || !isfinite(in->signal_cap[g]) || !isfinite(in->noise_op)) {
            out->evidence[g] |= QM_CS_SENSITIVITY_ONLY;
            return QM_CS_UNBOUNDED;
        }
        if (in->noise_op < 0 || in->signal_cap[g] < 0 ||
            discard > in->noise_op + tolerance(n + m) * sigma)
            return QM_CS_BAD_INPUT;
        eta = sigma > in->noise_op ? fmin(1, 2 * in->noise_op / (sigma - in->noise_op)) : 1;
    }
    if (extra && extra->eta)
        extra->eta[g] = eta;
    double lower = fmax(0, sqrt(overlap) - eta);
    lower *= lower;
    if (extra && extra->lower_overlap)
        extra->lower_overlap[g] = lower;
    if (lower < .2)
        out->evidence[g] |= QM_CS_HIGH_VIF;
    if (lower <= 0 || lower < in->min_overlap)
        return QM_CS_WEAK;
    if (df < 1 || df < in->min_df)
        return QM_CS_DF;
    double theta = dot(n, d, y) / info, cap = 0;
    axpy(n, y, -theta, d);
    double rss = dot(n, y, y), se = sqrt(rss / df / info), prob;
    if (in->mode == QM_CS_DML) {
        status = dml(in, g, sw, extra ? extra->cluster : NULL, d, y, tmp, &theta, &se, &rss, &info,
                     &overlap);
        out->overlap[g] = overlap;
        if (extra && extra->lower_overlap)
            extra->lower_overlap[g] = overlap;
        if (overlap < .2)
            out->evidence[g] |= QM_CS_HIGH_VIF;
        if (status)
            return status;
        out->evidence[g] |= QM_CS_ASYMPTOTIC;
        prob = erfc(fabs(theta) / (sqrt(2) * se));
        df = INFINITY;
    } else {
        if (norm(n, y) <= sqrt(base.rss) * tolerance(n))
            return QM_CS_DEGENERATE;
        if (in->mode == QM_CS_BOUNDED_PROXY)
            cap = eta * in->signal_cap[g] / sqrt(info);
        prob = exp(logtail(law(df), fmax(0, fabs(theta) - cap) / se));
        if (in->mode == QM_CS_BOUNDED_PROXY && isfinite(prob))
            prob = fmin(1, prob + in->delta);
    }
    if (!isfinite(prob + fabs(theta) + se + cap + rss) || se <= 0)
        return QM_CS_NO_CONVERGENCE;
    out->theta[g] = theta;
    out->se[g] = se;
    out->p[g] = prob;
    out->df[g] = df;
    out->rss[g] = rss;
    out->info[g] = info;
    out->bias_cap[g] = cap;
    return QM_CS_OK;
}
static int valid_folds(const qm_lat_in *in, const int32_t *cluster) {
    if (!in->fold || in->folds < 2 || in->folds > in->n || !isfinite(in->ridge) ||
        (in->ridge < 0 && in->folds < 3))
        return 0;
    int *seen = calloc(in->n + in->folds, sizeof(int));
    if (!seen)
        return 0;
    int ok = 1;
    for (size_t i = 0; i < in->n; i++) {
        int f = in->fold[i];
        if (f < 0 || f >= (int)in->folds) {
            ok = 0;
            break;
        }
        seen[f] = 1;
        if (cluster) {
            int id = cluster[i];
            if (id < 0 || id >= (int)in->n) {
                ok = 0;
                break;
            }
            int *group = seen + in->folds + id;
            if (*group && *group != f + 1) {
                ok = 0;
                break;
            }
            *group = f + 1;
        }
    }
    for (size_t j = 0; j < in->folds; j++)
        if (!seen[j])
            ok = 0;
    free(seen);
    return ok;
}
int32_t qm_latent_ex_c(uint32_t abi, const qm_lat_in *in, qm_lat_out *out, uint32_t threads,
                       const qm_lat_details *extra) {
    if (abi != QM_CS_ABI || !valid(in) || !out || !out->theta || !out->se || !out->p || !out->df ||
        !out->rss || !out->info || !out->overlap || !out->status || !out->evidence ||
        !out->bias_cap || !finite_vec(in->t, in->n) ||
        (in->p && !finite_vec(in->x, in->n * in->p)) ||
        (in->m && !finite_vec(in->z, in->n * in->m)) ||
        !(in->min_overlap >= 0 && in->min_overlap <= 1) || !fits(in->n, in->p + in->m + in->k + 8))
        return QM_CS_BAD_INPUT;
    /* Both public entry points pass here. Keep the ABI and reject legacy
     * precision calls unless the caller explicitly requests a replay. */
    qm_lat_in replay;
    if (in->mode == (QM_CS_PRECISION_ONLY | QM_ALLOW_UNCALIBRATED_GENE_SPLIT)) {
        replay = *in;
        replay.mode = QM_CS_PRECISION_ONLY;
        in = &replay;
    } else if (in->mode == QM_CS_PRECISION_ONLY || in->mode > QM_CS_DML)
        return QM_CS_UNSUPPORTED;
    if ((in->mode == QM_CS_WLS && in->k) ||
        (in->mode == QM_CS_BOUNDED_PROXY && !(in->delta >= 0 && in->delta <= 1)))
        return QM_CS_BAD_INPUT;
    if (in->mode == QM_CS_DML && !valid_folds(in, extra ? extra->cluster : NULL))
        return QM_CS_BAD_INPUT;
    if (out->scores)
        for (size_t j = 0; j < in->n * in->k; j++)
            out->scores[j] = NAN;
#ifdef _OPENMP
#pragma omp parallel num_threads(workers(threads))
#else
    (void)threads;
#endif
    {
        double *buf = calloc(in->n * (in->p + in->k + in->m + 4), sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t g = 0; g < (int64_t)in->g; g++) {
            out->theta[g] = out->se[g] = out->df[g] = out->p[g] = out->rss[g] = out->info[g] =
                out->overlap[g] = out->bias_cap[g] = NAN;
            out->evidence[g] = in->mode == QM_CS_PRECISION_ONLY ? QM_CS_UNCALIBRATED : 0;
            if (extra) {
                if (extra->unadjusted)
                    extra->unadjusted[g] = NAN;
                if (extra->eta)
                    extra->eta[g] = NAN;
                if (extra->lower_overlap)
                    extra->lower_overlap[g] = NAN;
                if (extra->sigma_k)
                    extra->sigma_k[g] = NAN;
            }
            out->status[g] = buf ? latent(in, out, extra, g, buf) : QM_CS_BAD_INPUT;
        }
        free(buf);
    }
    return QM_CS_OK;
}
int32_t qm_orthogonal_latent_c(uint32_t abi, const qm_lat_in *in, qm_lat_out *out,
                               uint32_t threads) {
    return qm_latent_ex_c(abi, in, out, threads, NULL);
}

/* Independent per-entry streams. The beta draw is on the log scale
 * to retain very asymmetric splits at high dispersion. */
static uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}
static double uniform(uint64_t *s) {
    *s += UINT64_C(0x9e3779b97f4a7c15);
    return ((mix(*s) >> 12) + .5) * 0x1p-52;
}
static double log_gamma_draw(double a, uint64_t *s) {
    double extra = 0;
    if (a < 1) {
        extra = log(uniform(s)) / a;
        a += 1;
    }
    double d = a - 1. / 3;
    for (;;) {
        double x = sqrt(-2 * log(uniform(s))) * cos(6.283185307179586 * uniform(s));
        double v = 1 + x / (3 * sqrt(d));
        if (v <= 0)
            continue;
        v = v * v * v;
        double u = uniform(s);
        if (u < 1 - .0331 * x * x * x * x || log(u) < .5 * x * x + d * (1 - v + log(v)))
            return log(d) + log(v) + extra;
    }
}
static double beta_draw(double a, double b, uint64_t *s) {
    double x = log_gamma_draw(a, s), y = log_gamma_draw(b, s);
    return 1 / (1 + exp(y - x));
}
static uint64_t binomial(uint64_t n, double p, uint64_t *s) {
    uint64_t count = 0;
    /* Condition on the middle uniform order statistic. */
    while (n > 48 && p > 0 && p < 1) {
        uint64_t k = n / 2;
        double u = beta_draw(k, n - k + 1, s);
        if (u > p) {
            n = k - 1;
            p /= u;
        } else {
            count += k;
            n -= k;
            p = (p - u) / (1 - u);
        }
    }
    if (p >= 1)
        return count + n;
    if (p > 0)
        for (uint64_t j = 0; j < n; j++)
            count += uniform(s) < p;
    return count;
}
int32_t qm_thin_c(uint64_t g, uint64_t n, const uint64_t *counts, const double *phi,
                  double fraction, uint64_t seed, uint64_t *train, uint32_t threads) {
    if (!fits(n, g) || !counts || !train || !finite_vec(phi, g) || !(fraction > 0 && fraction < 1))
        return QM_CS_BAD_INPUT;
    for (size_t i = 0; i < g; i++)
        if (phi[i] < 0 || (phi[i] > 0 && (!isfinite(1 / phi[i]) ||
                                          fmin(fraction, 1 - fraction) / phi[i] < 1e-300)))
            return QM_CS_BAD_INPUT;
    for (size_t i = 0; i < g * n; i++)
        if (counts[i] > UINT64_C(9007199254740991))
            return QM_CS_BAD_INPUT;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers(threads))
#else
    (void)threads;
#endif
    for (int64_t i = 0; i < (int64_t)g; i++)
        for (size_t j = 0; j < n; j++) {
            size_t idx = i * n + j;
            uint64_t rng = mix(seed ^ mix(i) ^ mix(j + UINT64_C(0x6a09e667f3bcc909)));
            double p =
                phi[i] ? beta_draw(fraction / phi[i], (1 - fraction) / phi[i], &rng) : fraction;
            train[idx] = binomial(counts[idx], p, &rng);
        }
    return QM_CS_OK;
}

/* Coupled log-F prior. Keep guard digits through the recurrence and the
 * subtraction of the within-gene sampling variance. */
static long double digamma_c(long double x) {
    long double sum = 0;
    while (x < 12) {
        sum -= 1 / x;
        x++;
    }
    long double u = 1 / (x * x);
    return sum + logl(x) - .5L / x -
           u * (1.L / 12 -
                u * (1.L / 120 -
                     u * (1.L / 252 -
                          u * (1.L / 240 - u * (1.L / 132 - u * (691.L / 32760 - u / 12))))));
}
static long double trigamma_c(long double x) {
    long double sum = 0;
    while (x < 12) {
        sum += 1 / (x * x);
        x++;
    }
    long double u = 1 / (x * x);
    return sum + 1 / x +
           u * (.5L + (1.L / 6 -
                       u * (1.L / 30 -
                            u * (1.L / 42 - u * (1.L / 30 - u * (5.L / 66 - u * (691.L / 2730 -
                                                                                 u * 7 / 6)))))) /
                          x);
}
static double inv_trigamma_c(long double v) {
    if (v <= 0)
        return INFINITY;
    /* max(1/x,1/x^2) <= psi1(x) <= 1/x + 1/x^2. Bisect log(x/base)
     * within a factor of two even in the far tails. */
    long double r = 1 / sqrtl(v), base = fmaxl(r, r * r);
    long double lo = 0, hi = log1pl(fminl(r, 1 / r));
    for (int i = 0; i < 52; ++i) {
        long double m = (lo + hi) / 2;
        if (trigamma_c(base * expl(m)) > v)
            lo = m;
        else
            hi = m;
    }
    return (double)(base * expl((lo + hi) / 2));
}
static double eta_c(double d) {
    long double x = d * .5L;
    return isinf(d) ? 0 : (double)(logl(x) - digamma_c(x));
}

typedef struct {
    double gap, weight, sum;
} rank_gap;
typedef struct {
    size_t n, k;
    double frac, variance, noise;
    double *prefix;
    rank_gap *gaps;
} gene_panel;

static int compare_real(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Linear quantile interpolation, as for np.clip(z, *np.quantile(z,...)).
 * The Winsor mean is linear on ordered inputs. Accumulate the two boundary
 * masses on their adjacent order statistics before sorting the gaps. */
static double quantile_mass(double rank, size_t i) { return fmax(0, 1 - fabs(rank - i)); }
static int prepare_panel(gene_panel *p, size_t n, const qm_sens_in *in, qm_sens_coupled_cfg c) {
    double *z = malloc(n * sizeof(*z));
    p->prefix = malloc((n + 1) * sizeof(double));
    p->gaps = calloc(2 * n, sizeof(rank_gap));
    if (!z || !p->prefix || !p->gaps) {
        free(z);
        return QM_CS_NO_CONVERGENCE;
    }
    long double noise = 0, sum = 0, ss = 0;
    for (size_t j = 0; j < n; ++j) {
        if (!(in[j].rss > 0 && in[j].df > 1 && isfinite(in[j].rss) && isfinite(in[j].df))) {
            free(z);
            return QM_CS_BAD_INPUT;
        }
        z[j] = log(in[j].rss) - log(in[j].df) + eta_c(in[j].df);
        noise += trigamma_c(in[j].df * .5L);
        sum += z[j];
    }
    qsort(z, n, sizeof(*z), compare_real);
    p->n = n;
    p->k = (size_t)(c.pi_z * n);
    p->frac = c.pi_z * n - p->k;
    p->noise = (double)(noise / n);
    p->prefix[0] = 0;
    double l = (n - 1) * c.winsor_lo, h = (n - 1) * (1 - c.winsor_hi);
    long double prefix = 0;
    for (size_t i = 0; i < n; ++i) {
        long double e = z[i] - sum / n;
        ss += e * e;
        prefix += e;
        p->prefix[i + 1] = (double)prefix;
        double w = (i >= l && i <= h) + ceil(l) * quantile_mass(l, i) +
                   (n - 1 - floor(h)) * quantile_mass(h, i);
        for (size_t j = 0; j < 2; ++j) {
            size_t k = p->k + j;
            rank_gap *g = p->gaps + 2 * i + j;
            g->gap = i < k ? INFINITY : z[i] - z[i - k];
            g->weight = w * (j ? p->frac : 1 - p->frac) / n;
        }
    }
    free(z);
    p->prefix[n] = 0;
    p->variance = (double)(ss / (n - 1));
    /* Each rank drops by min(Delta, gap). Prefixing both mass and weighted
     * gap makes arbitrary per-row caps logarithmic after the initial sort. */
    qsort(p->gaps, 2 * n, sizeof(rank_gap), compare_real);
    long double mass = 0, shift = 0;
    for (size_t i = 0; i < 2 * n; ++i) {
        rank_gap *g = p->gaps + i;
        mass += g->weight;
        if (isfinite(g->gap))
            shift += g->weight * g->gap;
        g->weight = (double)mass;
        g->sum = (double)shift;
    }
    return QM_CS_OK;
}
static double panel_shift(const gene_panel *p, double delta) {
    size_t l = 0, h = 2 * p->n;
    while (l < h) {
        size_t m = l + (h - l) / 2;
        if (p->gaps[m].gap <= delta)
            l = m + 1;
        else
            h = m;
    }
    if (!l)
        return delta;
    rank_gap g = p->gaps[l - 1];
    return fmin(delta, fmax(0, g.sum + (1 - g.weight) * delta));
}
static double inflation(const gene_panel *p, size_t m, double delta) {
    return delta * (-2 * p->prefix[m] + m * (1 - (double)m / p->n) * delta) / (p->n - 1);
}
static double max_inflation(const gene_panel *p, double delta) {
    /* Decreasing first differences, since the centred logs are sorted. */
    size_t l = 0, h = p->k;
    while (l < h) {
        size_t m = l + (h - l) / 2;
        if (inflation(p, m, delta) < inflation(p, m + 1, delta))
            l = m + 1;
        else
            h = m;
    }
    double v = inflation(p, l, delta);
    if (p->frac > 0)
        v += p->frac * fmax(0, inflation(p, p->k + 1, delta) - v);
    return v;
}

typedef struct {
    qm_sens_in x;
    qm_sens_coupled_cfg cfg;
    const gene_panel *panel;
    double noise, variance, radius, eta, target, normal_k;
} coupled_fit;
typedef struct {
    double lo, hi;
} df_range;

static df_range prior_range(const coupled_fit *f, double b) {
    double d = f->x.d0, cap = fmax(b, f->cfg.r_y_max);
    if (cap == 0)
        return (df_range){d, d};
    double delta = -log1p(-cap), shift = delta * f->radius;
    double sd = sqrt(f->variance), low = fmax(0, sd - shift);
    double high =
        f->panel ? f->variance + max_inflation(f->panel, delta) : (sd + shift) * (sd + shift);
    return (df_range){fmin(d, 2 * inv_trigamma_c(high - f->noise)),
                      fmax(d, 2 * inv_trigamma_c(low * low - f->noise))};
}
static double contracted(const coupled_fit *f, double cap) {
    qm_sens_coupled_cfg c = f->cfg;
    double w = fmin(1, c.pi_z / (1 - c.winsor_lo - c.winsor_hi));
    if (c.pi_z == 1 || (!f->panel && w == 1))
        return f->x.s02 * (1 - cap);
    double delta = -log1p(-cap);
    return f->x.s02 * exp(-(f->panel ? panel_shift(f->panel, delta) : w * delta));
}

typedef struct {
    double d, scale;
    scenario s;
} prior_point;
static prior_point prior_at(const coupled_fit *f, double d) {
    qm_sens_in x = f->x;
    double scale = d == x.d0 ? x.s02 : x.s02 * exp(f->eta - eta_c(d));
    student t = isinf(d) ? (student){INFINITY, 0} : law(x.df + d - 1);
    scenario s = {t, sqrt(x.rss) / sqrt(x.info), d * scale / x.rss, f->target, 0, x.alpha};
    return (prior_point){d, scale, s};
}
static double prior_se(const coupled_fit *f, prior_point p, double a, double b) {
    if (isinf(p.d))
        return sqrt(p.scale) / sqrt(f->x.info) / sqrt(1 - a);
    return adjusted(p.s, a, b);
}
static double normal_critical(double alpha) {
    double l = 0, h = 40;
    for (int i = 0; i < 64; ++i) {
        double m = (l + h) / 2;
        if (erfc(m / sqrt(2)) > alpha)
            l = m;
        else
            h = m;
    }
    return h;
}
static estimate prior_tail(student t, double dist, double se, double gamma) {
    if (dist <= 0)
        return (estimate){1, 0};
    if (isinf(t.df) || t.df > 1e12)
        return (estimate){erfc(dist / (sqrt(2) * hypot(se, gamma))), 0};
    /* At high df the incomplete-beta argument loses digits near one.
     * Integrate over the standardised chi-square mixture instead. The
     * density is smooth on this grid, with negligible mass beyond 14 SD. */
    if (gamma > 0 && t.df > 1024) {
        long double k = t.df / 2, root = sqrtl(k), mass = 0, sum = 0;
        for (int j = -56; j <= 56; ++j) {
            long double z = j / (4 * root);
            long double w = expl(k * (log1pl(z) - z)) / (1 + z);
            mass += w;
            sum += w * erfc(dist / (sqrt(2) * hypot(se / sqrt(1 + z), gamma)));
        }
        return (estimate){(double)(sum / mass), 4e-14};
    }
    estimate e;
    e.p = probability((integrand){t, dist, se, gamma}, &e.e);
    return e;
}

/* For fixed b the moderated variance cannot exceed the larger endpoint.
 * With x=d/2, the second derivative of x exp(-eta(2x)) has the sign of
 * psi1(x)^2 + psi2(x). Its Laplace kernel is g*g - t g(t), nonnegative
 * since g(t)=t/(1-exp(-t)) is log-concave and g(0)=1. The numerator is
 * therefore convex and the denominator positive affine. On any interval
 * we can bound tails by pairing each endpoint SE with the smaller df.
 * Convolution with symmetric Gaussian noise preserves the central-mass
 * ordering. This also covers the tail beyond the finite search grid. */
static double midpoint_df(double l, double h) {
    /* Split on the same binary lattice as prevalence increases. An
     * enlarged interval keeps all earlier interior cuts, so a finite
     * subdivision budget cannot make the larger family look safer. */
    int e;
    frexp(l, &e);
    double cut = ldexp(1, e);
    if (cut < h)
        return cut;
    for (int i = 1; i <= DBL_MANT_DIG; ++i) {
        double step = ldexp(1, e - i);
        if (cut - step > l)
            cut -= step;
        if (cut < h)
            break;
    }
    return cut;
}
static double tail_ceiling(const coupled_fit *f, prior_point l, prior_point h, double dist,
                           double best, int *budget, int depth) {
    double se = fmax(prior_se(f, l, f->x.a, f->x.b), prior_se(f, h, f->x.a, f->x.b));
    estimate e = prior_tail(l.s.t, dist, se, f->x.gamma);
    double upper = e.p + e.e;
    if (!isfinite(upper))
        return 1;
    if (upper <= best + 2e-11 || !depth || *budget <= 0)
        return upper;
    --*budget;
    prior_point m = prior_at(f, midpoint_df(l.d, h.d));
    double a = tail_ceiling(f, l, m, dist, best, budget, depth - 1);
    double b = tail_ceiling(f, m, h, dist, best, budget, depth - 1);
    return fmin(upper, fmax(a, b));
}

/* Minimise clipped t over b via x=sqrt(b). The derivative changes sign at
 * x = bias(a,1)*(1+prior_ratio)/target. For gamma>0 use the original
 * certified box crossing routine. An unresolved interval counts as adverse. */
static int reaches(const coupled_fit *f, prior_point p, student t, double r, double target,
                   double gamma, int box) {
    scenario s = p.s;
    if (isinf(p.d)) {
        double dist = target - bias(s, r, r);
        return dist <= f->normal_k * hypot(prior_se(f, p, r, r), gamma) ? 1 : -1;
    }
    if (gamma > 0) {
        s.target = target;
        if (t.df < s.t.df) {
            /* The density ratio (high df / low df) peaks at |t|=1.
             * The same ratio bounds central masses after convolution.
             * This allows pruning without changing the SE geometry. */
            double u = t.df, v = s.t.df;
            double log_ratio =
                s.t.log_norm - t.log_norm +
                .5 * (log(u) - log(v) + (u + 1) * log1p(1 / u) - (v + 1) * log1p(1 / v));
            s.alpha -= (1 - s.alpha) * expm1(fmax(0, log_ratio));
            if (s.alpha <= 0)
                return 0;
        }
        return crossing(s, r, r, gamma);
    }
    double b = r;
    if (box) {
        double z = bias(s, r, 1) * (1 + s.prior_ratio) / target;
        b = fmin(r, z * z);
    }
    double dist = target - bias(s, r, b);
    if (dist <= 0)
        return 1;
    /* At very large df the beta argument rounds to one. Expand the
     * Student quantile about the Gaussian limit through order df^-3. */
    if (t.df >= 65536 && f->normal_k <= 8) {
        double z = f->normal_k, u = z * z, v = 1 / t.df;
        double k = z * (1 + v * ((u + 1) / 4 + v * ((5 * u * u + 16 * u + 3) / 96 +
                                                    v * (((3 * u + 19) * u + 17) * u - 15) / 384)));
        return dist <= k * prior_se(f, p, r, b) ? 1 : -1;
    }
    double lp = logtail(t, dist / prior_se(f, p, r, b));
    return !isfinite(lp) && lp != -INFINITY ? 0 : (lp >= log(s.alpha) ? 1 : -1);
}
static int possible_cross(const coupled_fit *f, prior_point l, prior_point h, double r,
                          double target, double gamma, int box, int *budget, int depth) {
    int lc = reaches(f, l, l.s.t, r, target, gamma, box);
    int hc = reaches(f, h, h.s.t, r, target, gamma, box);
    if (lc == 1 || hc == 1)
        return 1;
    if (!lc || !hc)
        return 0;
    if (l.d == h.d)
        return -1;
    if (!isinf(h.d)) {
        if (reaches(f, h, l.s.t, r, target, gamma, box) < 0)
            return -1;
    } else {
        /* At infinity SE is independent of b. */
        double se = prior_se(f, h, r, box ? 0 : r);
        estimate e = prior_tail(l.s.t, target - bias(l.s, r, r), se, gamma);
        if (e.p + e.e < f->x.alpha)
            return -1;
    }
    if (!depth || --*budget < 0)
        return 0;
    double cut = midpoint_df(l.d, h.d);
    if (!(cut > l.d && cut < h.d))
        return 0;
    prior_point m = prior_at(f, cut);
    int left = possible_cross(f, l, m, r, target, gamma, box, budget, depth - 1);
    if (left == 1)
        return 1;
    int right = possible_cross(f, m, h, r, target, gamma, box, budget, depth - 1);
    return left > right ? left : right;
}
static double coupled_rv(const coupled_fit *f, double target, int box, double gamma,
                         double *upper) {
    *upper = 0;
    if (target <= 0)
        return 0;
    double l = 0, h = 1;
    *upper = 1;
    df_range bg = prior_range(f, 0);
    for (int i = 0; i < 40; ++i) {
        double r = i ? (l + h) / 2 : 0;
        if (r == 1)
            break;
        df_range range = r <= f->cfg.r_y_max ? bg : prior_range(f, r);
        int budget = 256;
        int code = possible_cross(f, prior_at(f, range.lo), prior_at(f, range.hi), r, target, gamma,
                                  box, &budget, 96);
        if (code >= 0)
            h = r;
        else
            l = r;
        if (code > 0)
            *upper = r;
        if (h == 0)
            break;
    }
    return l;
}

enum prior_goal { MARGIN, TAIL, JOINT, GAMMA_STAR, LONG_STAR, SHORT_STAR };
typedef struct {
    double value, error, b;
} optimum;

static optimum score_prior(const coupled_fit *f, double d, enum prior_goal goal) {
    prior_point p = prior_at(f, d);
    scenario s = p.s;
    double a = f->x.a, b = f->x.b, gamma = f->x.gamma;
    if (goal == TAIL) {
        if (gamma == 0) {
            double dist = fmax(0, s.target - bias(s, a, b));
            double t = dist / prior_se(f, p, a, b);
            double lp = isinf(d) ? log(erfc(t / sqrt(2))) : logtail(s.t, t);
            return (optimum){fmax(-DBL_MAX / 4, lp), 0, b};
        }
        estimate e = prior_tail(s.t, s.target - bias(s, a, b), prior_se(f, p, a, b), gamma);
        return (optimum){e.p, e.e, b};
    }
    if (goal == LONG_STAR || goal == SHORT_STAR)
        a = b = 0;
    /* A Gaussian evaluated at b is a feasible lower bound on the adverse
     * objective for very large finite df. The outer bracket below still
     * uses a heavier-tailed Student law. */
    if (isinf(d) || (goal != MARGIN && s.t.df > 1024)) {
        double se = prior_se(f, p, a, b), shift = bias(s, a, b);
        if (goal == MARGIN || goal == JOINT)
            return (optimum){shift + f->normal_k * hypot(se, goal == JOINT ? gamma : 0), 0, b};
        double q = fmax(0, s.target - shift) / f->normal_k;
        return (optimum){-sqrt(fmax(0, (q - se) * (q + se))), 0, b};
    }
    if (goal == SHORT_STAR)
        s.t = law(s.t.df + 1);
    s.k = critical(s.t, s.alpha);
    double w = witness(s, a, b), limits[2];
    if (goal == MARGIN)
        return (optimum){margin(s, a, w), 0, w};
    if (goal == JOINT) {
        if (!objective(s, a, b, gamma, limits, &w))
            return (optimum){NAN, 0, 0};
        return (optimum){limits[0], limits[1] - limits[0], w};
    }
    if (!frontier(s, a, b, 0, 0, limits))
        return (optimum){NAN, 0, 0};
    return (optimum){-limits[1], limits[1] - limits[0], w};
}

/* Optimise each objective independently. Always retain the exact observed
 * prior and both endpoints, including the Gaussian limit. */
static optimum maximise_prior(const coupled_fit *f, df_range range, enum prior_goal goal) {
    optimum best = score_prior(f, f->x.d0, goal);
    if (range.lo == range.hi)
        return best;
    optimum right = score_prior(f, range.hi, goal);
    if (!isfinite(right.value) || right.value > best.value)
        best = right;
    double l = log(range.lo), h = log(fmax(range.lo, fmin(1e6, range.hi)));
    double step = (h - l) / 16;
    optimum grid[17];
    for (int i = 0; i <= 16; ++i) {
        double d = i == 0 ? range.lo : exp(l + step * i);
        grid[i] = i == 16 && range.hi <= 1e6 ? right : score_prior(f, d, goal);
        if (!isfinite(grid[i].value))
            return grid[i];
        if (grid[i].value > best.value)
            best = grid[i];
    }
    for (int i = 1; i < 16; ++i) {
        if (grid[i].value <= grid[i - 1].value || grid[i].value < grid[i + 1].value)
            continue;
        double a = l + (i - 1) * step, b = l + (i + 1) * step;
        const double phi = .61803398874989485;
        for (int j = 0; j < 42; ++j) {
            double u = b - phi * (b - a), v = a + phi * (b - a);
            optimum x = score_prior(f, exp(u), goal), y = score_prior(f, exp(v), goal);
            if (!isfinite(x.value + y.value))
                return (optimum){NAN, 0, 0};
            if (x.value > best.value)
                best = x;
            if (y.value > best.value)
                best = y;
            if (x.value > y.value)
                b = v;
            else
                a = u;
        }
    }
    return best;
}

/* Guard the optional frontier brackets independently of grid resolution.
 * At the lowest df use a prior ratio large enough to dominate both endpoint
 * variances at b. Its slope versus outcome strength is the most negative,
 * so this also dominates every smaller strength. The endpoint convexity
 * argument above then covers the entire interval. */
static double frontier_ceiling(const coupled_fit *f, prior_point l, prior_point h,
                               enum prior_goal goal) {
    double a = f->x.a, b = f->x.b;
    if (goal == LONG_STAR || goal == SHORT_STAR)
        a = b = 0;
    double extra = goal == SHORT_STAR ? 1 : 0;
    scenario s = l.s;
    s.t = law(fmin(1024, l.s.t.df + extra));
    double vl = (1 - b + l.s.prior_ratio) / (l.s.t.df + extra);
    double vh = isinf(h.d) ? h.scale / f->x.rss : (1 - b + h.s.prior_ratio) / (h.s.t.df + extra);
    s.prior_ratio = fmax(0, s.t.df * fmax(vl, vh) - (1 - b));
    s.k = critical(s.t, s.alpha);
    double limits[2], w = witness(s, a, b);
    if (goal == JOINT)
        return objective(s, a, b, f->x.gamma, limits, &w) ? limits[1] : INFINITY;
    return frontier(s, a, b, 0, 0, limits) ? -limits[0] : 0;
}

static int coupled_row(qm_sens_in x, qm_sens_options op, qm_sens_coupled_cfg cfg,
                       const gene_panel *panel, qm_sens_coupled_out *o, qm_sens_details *det) {
    *o = (qm_sens_coupled_out){.t_adj_lo = NAN,
                               .s02_contracted = NAN,
                               .s02_lo = NAN,
                               .s02_hi = NAN,
                               .d0_lo = NAN,
                               .d0_hi = NAN,
                               .d0_worst = NAN,
                               .s02_worst = NAN};
    qm_sens_out *base = &o->base;
    qm_sens_details tmp;
    if (!det)
        det = &tmp;
    int fixed = cfg.pi_z == 0 || x.d0 == 0;
    qm_sens_in initial = x;
    if (!fixed)
        initial.mode |= QM_CS_NO_FRONTIER;
    int status = sensitivity(initial, base, op, det);
    if (status)
        return status;
    x.a = det->a;
    x.b = det->b;
    double target = fabs(x.theta + x.mu) - op.tau_min, dist = fmax(0, target - base->bias);
    o->t_adj_lo = dist == 0 ? 0 : dist / base->se;
    o->s02_contracted = o->s02_lo = o->s02_hi = o->s02_worst = x.s02;
    o->d0_lo = o->d0_hi = o->d0_worst = x.d0;
    if (cfg.pi_z == 0)
        return QM_CS_OK;
    if (x.b >= 1)
        return QM_CS_UNBOUNDED;
    double n = panel ? panel->n : cfg.g_total, pi = fmin(.5, cfg.pi_z);
    coupled_fit f = {.x = x,
                     .cfg = cfg,
                     .panel = panel,
                     .eta = x.d0 ? eta_c(x.d0) : 0,
                     .target = target,
                     .normal_k = normal_critical(x.alpha)};
    if (x.d0 == 0) {
        o->s02_contracted = o->s02_lo = contracted(&f, fmax(cfg.r_y_max, x.b));
        return QM_CS_OK;
    }
    f.radius = sqrt(pi * (1 - pi) * (n ? n / (n - 1) : 1));
    f.noise = panel ? panel->noise : (double)trigamma_c(x.df * .5L);
    f.variance = panel ? panel->variance : f.noise + (double)trigamma_c(x.d0 * .5L);
    if (!isfinite(f.variance + f.eta) || !isfinite(x.s02 * exp(f.eta)))
        return QM_CS_NO_CONVERGENCE;
    double cap = fmax(cfg.r_y_max, x.b);
    df_range range = prior_range(&f, cap);
    o->d0_lo = range.lo;
    o->d0_hi = range.hi;
    o->s02_contracted = contracted(&f, cap);
    prior_point l = prior_at(&f, range.lo), h = prior_at(&f, range.hi);
    double sl = prior_se(&f, l, x.a, x.b), sh = prior_se(&f, h, x.a, x.b);
    prior_point worst = sl >= sh ? l : h;
    base->nu = worst.s.t.df;
    base->se = fmax(sl, sh);
    o->d0_worst = worst.d;
    o->s02_hi = o->s02_worst = worst.scale;
    o->s02_lo = o->s02_contracted * exp(f.eta - eta_c(worst.d));
    /* Round outwards at a nontrivial envelope. The subtraction forming
     * distance can lose relative accuracy near a sign reversal. */
    double guard = cap > 0 ? 16 * DBL_EPSILON : 0;
    double safe_dist = fmax(0, dist - guard * (fabs(x.theta) + fabs(x.mu) + base->bias));
    o->t_adj_lo = safe_dist == 0 ? 0 : (1 - guard) * safe_dist / base->se;
    optimum p = maximise_prior(&f, range, TAIL), m = maximise_prior(&f, range, MARGIN);
    double log_p = x.gamma ? log(p.value) : p.value;
    if (!x.gamma)
        p.value = exp(log_p);
    if (!isfinite(sl + sh + p.value + p.error + m.value))
        return QM_CS_NO_CONVERGENCE;
    int budget = 256;
    base->p[0] = fmax(0, p.value - p.error);
    double ceiling = tail_ceiling(&f, l, h, safe_dist, p.value, &budget, 48);
    base->p[1] = fmin(1, fmax(p.value + p.error, ceiling) + 2 * guard);
    det->log_p = log_p;
    det->margin = m.value;
    det->scale_bound_star = fmax(0, target - m.value);
    base->witness_b = m.b;
    double q = x.q * fabs(x.theta), upper;
    base->rv_diag = coupled_rv(&f, q, 0, 0, &upper);
    base->rv_box = coupled_rv(&f, q, 1, 0, &upper);
    if (x.mode & QM_CS_NO_FRONTIER)
        return QM_CS_OK;
    optimum joint = x.gamma == 0 ? m : maximise_prior(&f, range, JOINT);
    base->witness_b = joint.b;
    det->joint_margin[0] = joint.value;
    det->joint_margin[1] = fmax(joint.value + joint.error, frontier_ceiling(&f, l, h, JOINT));
    double *brackets[] = {base->gamma_star, det->long_gamma, det->short_gamma};
    for (int j = 0; j < 3; ++j) {
        optimum v = maximise_prior(&f, range, (enum prior_goal)(GAMMA_STAR + j));
        if (!isfinite(v.value))
            return QM_CS_NO_CONVERGENCE;
        double bound = frontier_ceiling(&f, l, h, (enum prior_goal)(GAMMA_STAR + j));
        brackets[j][0] = fmax(0, fmin(-v.value - v.error, -bound));
        brackets[j][1] = -v.value;
    }
    double r = !x.gamma && target == q ? base->rv_box : coupled_rv(&f, target, 1, x.gamma, &upper);
    base->conf_star[0] = r;
    base->conf_star[1] = upper;
    return isfinite(joint.value + det->joint_margin[1]) ? QM_CS_OK : QM_CS_NO_CONVERGENCE;
}

int32_t qm_causal_sens_coupled_c(uint32_t abi, uint64_t rows, const qm_sens_in *in,
                                 const qm_sens_coupled_cfg *cfg, const qm_sens_options *options,
                                 qm_sens_coupled_out *out, qm_sens_details *details,
                                 uint32_t threads) {
    if (abi != QM_CS_ABI || !in || !out || !cfg || !rows || rows > PTRDIFF_MAX / sizeof(*out) ||
        cfg->reserved || (cfg->coupled_flags & ~QM_CS_COUPLED_PANEL) || cfg->g_total == 1 ||
        !(cfg->pi_z >= 0 && cfg->pi_z <= 1 && cfg->r_y_max >= 0 && cfg->r_y_max < 1 &&
          cfg->winsor_lo >= 0 && cfg->winsor_lo < .45 && cfg->winsor_hi >= 0 &&
          cfg->winsor_hi < .45))
        return QM_CS_BAD_INPUT;
    gene_panel panel = {0};
    if (cfg->coupled_flags && cfg->pi_z > 0) {
        if (rows < 2 || (cfg->g_total && cfg->g_total != rows))
            return QM_CS_BAD_INPUT;
        int status = prepare_panel(&panel, rows, in, *cfg);
        if (status) {
            free(panel.prefix);
            free(panel.gaps);
            return status;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers(threads))
#else
    (void)threads;
#endif
    for (int64_t i = 0; i < (int64_t)rows; ++i) {
        int status = coupled_row(in[i], options ? options[i] : (qm_sens_options){0}, *cfg,
                                 panel.n ? &panel : NULL, out + i, details ? details + i : NULL);
        out[i].base.status = status;
    }
    free(panel.prefix);
    free(panel.gaps);
    return QM_CS_OK;
}
