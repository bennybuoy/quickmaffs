/*
 * quickmaffs_glmm_eb.c
 *
 * Pure ISO C99 + OpenMP native port of the zero-SciPy QuickMAFFS v1.2
 * GLMM-EB engine (quickmaffs/glmm_eb.py), Lane 3 of the v1.2 native sprint.
 *
 * Ports, line-for-line:
 *   - DiDonato-Morris TOMS 708 regularized incomplete beta (BFRAC continued
 *     fraction + BASYM uniform asymptotic expansion) backing the exact
 *     F-distribution survival function and two-sided Student-t p-values
 *     (quickmaffs/_special.py),
 *   - vectorized digamma / trigamma (quickmaffs/_special.py),
 *   - exact log-F quantiles + 32-point Gauss-Legendre Winsorized log-F
 *     moments (quickmaffs/ql_deviance.py::_winsorized_log_f_moments),
 *   - Phipson-Smyth (2016) stratified Winsorized log-F robust empirical
 *     Bayes moderation with BH-calibrated upper-tail outlier attenuation
 *     (glmm_eb.py::fit_smyth_eb_robust),
 *   - the df-centered Winsorized between-cluster log-trend
 *     (glmm_eb.py::_fit_between_log_trend),
 *   - per-feature FWL-REML / Henderson Method III variance components on
 *     observed-row subsets with the 4-df residual floor
 *     (glmm_eb.py::run_glmm_reml_eb stage A),
 *   - exact GLS + Kenward-Roger (1997) Phi_KR = Phi + 2 Phi Lambda Phi with
 *     posterior Fisher-information Satterthwaite df and finite-cluster
 *     identifiability cap (glmm_eb.py::_kr_satterthwaite_batch),
 *   - pair-wise Multiome E2G designs (glmm_eb.py::run_glmm_pair_eb),
 *   - full-family Benjamini-Hochberg q-values (inference.py::bh_adjust).
 *
 * Compile (release gate):
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -fPIC -shared -fopenmp \
 *       native/quickmaffs_glmm_eb.c -lm -o native/libquickmaffs_glmm_eb.so
 *
 * Zero external dependencies beyond ISO C99, <math.h> and <omp.h>.
 */
#include "qm_glmm_eb.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define QM_EPS DBL_EPSILON
#define QM_PI 3.14159265358979323846264338327950288
#define QM_INV_SQRT_2 0.70710678118654752440084436210485
#define QM_HALF_LOG_2PI 0.91893853320467274178032973640562
#define QM_SQRT_PI 1.7724538509055160272981674833411
#define QM_HALF_LOG_PI 0.57236494292470008707171367567653

/* 32-point Gauss-Legendre nodes / weights on [-1, 1] (numpy leggauss(32)). */
static const double QM_GL32_T[32] = {
    -0.9972638618494816, -0.9856115115452684, -0.9647622555875064,
    -0.9349060759377397, -0.8963211557660521, -0.84936761373257,
    -0.7944837959679424, -0.7321821187402897, -0.6630442669302152,
    -0.5877157572407623, -0.5068999089322294, -0.42135127613063533,
    -0.33186860228212767, -0.23928736225213706, -0.1444719615827965,
    -0.048307665687738324, 0.048307665687738324, 0.1444719615827965,
    0.23928736225213706, 0.33186860228212767, 0.42135127613063533,
    0.5068999089322294, 0.5877157572407623, 0.6630442669302152,
    0.7321821187402897, 0.7944837959679424, 0.84936761373257,
    0.8963211557660521, 0.9349060759377397, 0.9647622555875064,
    0.9856115115452684, 0.9972638618494816
};
static const double QM_GL32_W[32] = {
    0.007018610009470506, 0.016274394730905743, 0.025392065309262024,
    0.034273862913021765, 0.042835898022226836, 0.05099805926237609,
    0.058684093478535565, 0.06582222277636168, 0.07234579410884834,
    0.07819389578707023, 0.08331192422694671, 0.08765209300440378,
    0.09117387869576378, 0.09384439908080451, 0.09563872007927471,
    0.09654008851472766, 0.09654008851472766, 0.09563872007927471,
    0.09384439908080451, 0.09117387869576378, 0.08765209300440378,
    0.08331192422694671, 0.07819389578707023, 0.07234579410884834,
    0.06582222277636168, 0.058684093478535565, 0.05099805926237609,
    0.042835898022226836, 0.034273862913021765, 0.025392065309262024,
    0.016274394730905743, 0.007018610009470506
};

/* digamma near-root polynomial (numpy _special.digamma), 21 coefficients. */
static const double QM_DIGAMMA_ROOT_COEFFS[21] = {
    0.9676722454476212, -0.4427631689835921, 0.258499760955651,
    -0.16394270544240652, 0.10782405069126237, -0.07219956125645471,
    0.04880428816414311, -0.03316112647484736, 0.022597648232218104,
    -0.01542476590494896, 0.010538791616612175, -0.007204534386356869,
    0.004926781395729853, -0.003369801655439328, 0.002305126326734928,
    -0.0015769367714301972, 0.0010788252019162967, -0.0007380709389960052,
    0.000504953265834602, -0.0003454680251063077, 0.00023635601564027053
};
static const double QM_DIGAMMA_X0_HI = 1.4616321449683622;
static const double QM_DIGAMMA_X0_LO = 9.549995429965697e-17;

/* ------------------------------------------------------------------ */
/* Special functions (scalar ports of quickmaffs/_special.py)          */
/* ------------------------------------------------------------------ */

static double qm_stirling_corr(double u)
{
    double inv = 1.0 / u;
    double inv2 = inv * inv;
    return inv * (1.0 / 12.0 + inv2 * (-1.0 / 360.0 + inv2 * (1.0 / 1260.0 +
                  inv2 * (-1.0 / 1680.0 + inv2 * (1.0 / 1188.0 -
                  inv2 * (691.0 / 360360.0))))));
}

static double qm_log1p_minus_x(double t)
{
    if (fabs(t) < 0.15) {
        double total = 0.0;
        double pow_t = -t * t;
        int k;
        for (k = 2; k < 28; ++k) {
            double term = pow_t / (double)k;
            total += term;
            if (fabs(term) <= fabs(total) * 1e-16)
                break;
            pow_t *= -t;
        }
        return total;
    }
    return log1p(t) - t;
}

static double qm_log_beta_inv(double a, double b)
{
    if (a < 10.0 && b < 10.0)
        return lgamma(a + b) - lgamma(a) - lgamma(b);
    if (a >= 10.0 && b >= 10.0) {
        double ab = a + b;
        double p = a / ab;
        double q = b / ab;
        double pref = 0.5 * log((a * b) / (2.0 * QM_PI * ab));
        double corr = qm_stirling_corr(ab) - qm_stirling_corr(a) -
                      qm_stirling_corr(b);
        return pref + corr - a * log(p) - b * log(q);
    }
    if (a >= 10.0) {
        double r = b / a;
        double lg_diff = (b - 0.5) * log1p(r) + a * qm_log1p_minus_x(r) +
                         qm_stirling_corr(a + b) - qm_stirling_corr(a);
        return lg_diff - lgamma(b) + b * log(a);
    }
    {
        double r = a / b;
        double lg_diff = (a - 0.5) * log1p(r) + b * qm_log1p_minus_x(r) +
                         qm_stirling_corr(a + b) - qm_stirling_corr(b);
        return lg_diff - lgamma(a) + a * log(b);
    }
}

static double qm_log_beta_term(double a, double b, double z, double w)
{
    double log_z = (z < 0.5) ? log(z) : log1p(-w);
    double log_w = (w < 0.5) ? log(w) : log1p(-z);

    if (a < 10.0 && b < 10.0)
        return lgamma(a + b) - lgamma(a) - lgamma(b) + a * log_z + b * log_w;

    if (a >= 10.0 && b >= 10.0) {
        double ab = a + b;
        double p = a / ab;
        double q = b / ab;
        double delta = (z < 0.5) ? (z - p) : (q - w);
        double tp = delta / p;
        double tq = -delta / q;
        double term_a = (fabs(tp) < 0.15) ? a * qm_log1p_minus_x(tp)
                                          : a * (log_z - log(p) - tp);
        double term_b = (fabs(tq) < 0.15) ? b * qm_log1p_minus_x(tq)
                                          : b * (log_w - log(q) - tq);
        double pref = 0.5 * log((a * b) / (2.0 * QM_PI * ab));
        double corr = qm_stirling_corr(ab) - qm_stirling_corr(a) -
                      qm_stirling_corr(b);
        return pref + corr + term_a + term_b;
    }

    if (a >= 10.0) {
        double r = b / a;
        double lg_diff = (b - 0.5) * log1p(r) + a * qm_log1p_minus_x(r) +
                         qm_stirling_corr(a + b) - qm_stirling_corr(a);
        double aw = a * w;
        double log_aw = (aw > 0.0 && isfinite(aw)) ? log(aw)
                                                   : (log(a) + log_w);
        return lg_diff - lgamma(b) + a * log_z + b * log_aw;
    }

    {
        double r = a / b;
        double lg_diff = (a - 0.5) * log1p(r) + b * qm_log1p_minus_x(r) +
                         qm_stirling_corr(a + b) - qm_stirling_corr(b);
        double bz = b * z;
        double log_bz = (bz > 0.0 && isfinite(bz)) ? log(bz)
                                                   : (log(b) + log_z);
        return lg_diff - lgamma(a) + b * log_w + a * log_bz;
    }
}

/* DiDonato & Morris (1992, TOMS 708) BASYM uniform asymptotic expansion. */
static double qm_beta_basym(double a, double b, double z, double w, double lam)
{
    double ab = a + b;
    double p = a / ab;
    double q = b / ab;
    double r0_kl = -lam / a;
    double r1_kl = lam / b;
    double log_z = (z < 0.5) ? log(z) : log1p(-w);
    double log_w = (w < 0.5) ? log(w) : log1p(-z);
    double t_a = (fabs(r0_kl) < 0.15) ? a * qm_log1p_minus_x(r0_kl)
                                      : a * (log_z - log(p) - r0_kl);
    double t_b = (fabs(r1_kl) < 0.15) ? b * qm_log1p_minus_x(r1_kl)
                                      : b * (log_w - log(q) - r1_kl);
    double f = -(t_a + t_b);
    double h, r0, r1, w0, z0, bcorr, j0, j1, total, s, h2, hn, w_pow, z_pow;
    double a_c[22], b_c[22], c_c[22], d_c[22];
    int n, i, m, j;

    if (f < 0.0)
        f = 0.0;
    if (f > 750.0)
        return 0.0;

    if (a <= b) {
        h = a / b;
        r0 = 1.0 / (1.0 + h);
        r1 = (b - a) / b;
        w0 = sqrt(2.0 / (a * (1.0 + h)));
    } else {
        h = b / a;
        r0 = 1.0 / (1.0 + h);
        r1 = (b - a) / a;
        w0 = sqrt(2.0 / (b * (1.0 + h)));
    }

    z0 = sqrt(f);
    bcorr = qm_stirling_corr(a) + qm_stirling_corr(b) - qm_stirling_corr(ab);

    if (z0 < 26.0) {
        j0 = 0.5 * QM_SQRT_PI * erfc(z0) * exp(f);
    } else {
        double inv2 = 0.5 / f;
        j0 = (0.5 / z0) * (1.0 - inv2 * (1.0 - 3.0 * inv2 *
             (1.0 - 5.0 * inv2 * (1.0 - 7.0 * inv2))));
    }
    j1 = 0.5;

    for (i = 0; i < 22; ++i) {
        a_c[i] = 0.0;
        b_c[i] = 0.0;
        c_c[i] = 0.0;
        d_c[i] = 0.0;
    }

    a_c[0] = (2.0 / 3.0) * r1;
    c_c[0] = -0.5 * a_c[0];
    d_c[0] = -c_c[0];

    total = j0 + d_c[0] * w0 * j1;
    s = 1.0;
    h2 = h * h;
    hn = 1.0;
    w_pow = w0;
    z_pow = z0;

    for (n = 2; n < 21; n += 2) {
        double t0, t1;
        hn *= h2;
        a_c[n - 1] = 2.0 * r0 * (1.0 + h * hn) / ((double)n + 2.0);
        s += hn;
        a_c[n] = 2.0 * r1 * s / ((double)n + 3.0);

        for (i = n; i < n + 2; ++i) {
            double r = -0.5 * ((double)i + 1.0);
            double bsum, dsum;
            b_c[0] = r * a_c[0];
            for (m = 2; m <= i; ++m) {
                bsum = 0.0;
                for (j = 1; j < m; ++j) {
                    int mmj = m - j;
                    bsum += ((double)j * r - (double)mmj) *
                            a_c[j - 1] * b_c[mmj - 1];
                }
                b_c[m - 1] = r * a_c[m - 1] + bsum / (double)m;
            }
            c_c[i - 1] = b_c[i - 1] / ((double)i + 1.0);
            dsum = 0.0;
            for (j = 1; j < i; ++j)
                dsum += d_c[i - j - 1] * c_c[j - 1];
            d_c[i - 1] = -(dsum + c_c[i - 1]);
        }

        j0 = 0.5 * ((double)n - 1.0) * j0 + 0.5 * z_pow;
        z_pow *= z0;
        j1 = 0.5 * (double)n * j1 + 0.5 * z_pow;
        z_pow *= z0;

        w_pow *= w0;
        t0 = d_c[n - 1] * w_pow * j0;
        w_pow *= w0;
        t1 = d_c[n] * w_pow * j1;
        total += t0 + t1;
        if (fabs(t0) + fabs(t1) <= 1e-16 * fabs(total))
            break;
    }

    if (total <= 0.0)
        return 0.0;
    {
        double log_val = -f - bcorr + log(total) - QM_HALF_LOG_PI;
        double v;
        if (log_val <= -745.0)
            return 0.0;
        v = exp(log_val);
        if (v < 0.0) v = 0.0;
        if (v > 1.0) v = 1.0;
        return v;
    }
}

/* DiDonato & Morris (1992, TOMS 708) BFRAC continued fraction. */
static double qm_bfrac(double a, double b, double x, double y, double lam)
{
    double c = 1.0 + lam;
    double c0 = b / a;
    double c1 = 1.0 + 1.0 / a;
    double yp1 = y + 1.0;
    double n = 0.0, p = 1.0, s = a + 1.0;
    double an = 0.0, bn = 1.0, anp1 = 1.0, bnp1 = c / c1;
    double r = c1 / c;
    int iter;

    for (iter = 0; iter < 2000; ++iter) {
        double t, w, e1, alpha, e2, beta, an_next, bn_next, r0;
        n += 1.0;
        t = n / a;
        w = n * (b - n) * x;
        e1 = a / s;
        alpha = (p * (p + c0) * e1 * e1) * (w * x);
        e2 = (1.0 + t) / (c1 + t + t);
        beta = n + w / s + e2 * (c + n * yp1);
        p = 1.0 + t;
        s += 2.0;

        an_next = beta * anp1 + alpha * an;
        bn_next = beta * bnp1 + alpha * bn;
        an = anp1;
        anp1 = an_next;
        bn = bnp1;
        bnp1 = bn_next;

        if (fabs(bnp1) > 1e100 || (bnp1 != 0.0 && fabs(bnp1) < 1e-100)) {
            double scale = 1.0 / bnp1;
            an *= scale;
            bn *= scale;
            anp1 *= scale;
            bnp1 = 1.0;
        }

        if (bnp1 == 0.0)
            break;
        r0 = r;
        r = anp1 / bnp1;
        if (fabs(r - r0) <= 1e-15 * fabs(r))
            break;
    }
    return r;
}

/* Regularized incomplete beta I_z(a, b) with exact complement w = 1 - z. */
static double qm_betainc_zw(double a, double b, double z, double w,
                            double lam_in, int have_lam)
{
    double lam;
    int use_basym = 0;

    if (z <= 0.0)
        return 0.0;
    if (w <= 0.0)
        return 1.0;
    lam = (have_lam && isfinite(lam_in)) ? lam_in : (a * w - b * z);

    if (a >= 100.0 && b >= 100.0) {
        if (lam >= 0.0)
            use_basym = (lam <= 0.5 * a) && (lam <= 0.5 * b);
        else
            use_basym = (-lam <= 0.5 * b) && (-lam <= 0.5 * a);
    }
    if (use_basym) {
        if (lam >= 0.0)
            return qm_beta_basym(a, b, z, w, lam);
        return 1.0 - qm_beta_basym(b, a, w, z, -lam);
    }

    {
        double log_bt = qm_log_beta_term(a, b, z, w);
        if (lam >= 0.0) {
            double r = qm_bfrac(a, b, z, w, lam);
            double log_res;
            if (!(r > 0.0))
                return 0.0;
            log_res = log_bt + log(r);
            if (log_res <= -745.0)
                return 0.0;
            {
                double v = exp(log_res);
                if (v < 0.0) v = 0.0;
                if (v > 1.0) v = 1.0;
                return v;
            }
        } else {
            double r = qm_bfrac(b, a, w, z, -lam);
            double log_comp;
            if (!(r > 0.0))
                return 1.0;
            log_comp = log_bt + log(r);
            if (log_comp <= -745.0)
                return 1.0;
            {
                double v = 1.0 - exp(log_comp);
                if (v < 0.0) v = 0.0;
                if (v > 1.0) v = 1.0;
                return v;
            }
        }
    }
}

/* Regularized lower/upper incomplete gamma (P(a, x), Q(a, x)). */
static void qm_gammainc_p_q(double a, double x, double *p_out, double *q_out)
{
    double mu, log_pref;

    if (isnan(a) || isnan(x) || a <= 0.0) {
        *p_out = NAN;
        *q_out = NAN;
        return;
    }
    if (x <= 0.0) {
        *p_out = 0.0;
        *q_out = 1.0;
        return;
    }
    if (isinf(x)) {
        *p_out = 1.0;
        *q_out = 0.0;
        return;
    }

    mu = (x - a) / a;
    if (a >= 10.0 && 0.5 * a <= x && x <= 1.5 * a) {
        double f_kl = -a * qm_log1p_minus_x(mu);
        if (f_kl < 0.0)
            f_kl = 0.0;
        log_pref = -f_kl + 0.5 * log(a / (2.0 * QM_PI)) - qm_stirling_corr(a);
    } else {
        log_pref = -x + a * log(x) - lgamma(a);
    }

    if (a >= 100.0 && fabs(mu) <= 0.5) {
        /* Temme uniform asymptotic expansion. */
        double f = -a * qm_log1p_minus_x(mu);
        double sgn, w0, z0, bcorr, j0, j1, total, w_pow, z_pow;
        double a_c[22], b_c[22], c_c[22], d_c[22];
        int n, i, m, j;
        double val;
        if (f < 0.0)
            f = 0.0;
        if (f > 750.0) {
            if (mu < 0.0) {
                *p_out = 0.0; *q_out = 1.0;
            } else {
                *p_out = 1.0; *q_out = 0.0;
            }
            return;
        }
        sgn = (mu <= 0.0) ? 1.0 : -1.0;
        w0 = sqrt(2.0 / a);
        z0 = sqrt(f);
        bcorr = qm_stirling_corr(a);
        if (z0 < 26.0) {
            j0 = 0.5 * QM_SQRT_PI * erfc(z0) * exp(f);
        } else {
            double inv2 = 0.5 / f;
            j0 = (0.5 / z0) * (1.0 - inv2 * (1.0 - 3.0 * inv2 *
                 (1.0 - 5.0 * inv2 * (1.0 - 7.0 * inv2))));
        }
        j1 = 0.5;
        for (i = 0; i < 22; ++i) {
            a_c[i] = 0.0; b_c[i] = 0.0; c_c[i] = 0.0; d_c[i] = 0.0;
        }
        a_c[0] = (2.0 / 3.0) * sgn;
        c_c[0] = -0.5 * a_c[0];
        d_c[0] = -c_c[0];
        total = j0 + d_c[0] * w0 * j1;
        w_pow = w0;
        z_pow = z0;
        for (n = 2; n < 21; n += 2) {
            double t0, t1;
            a_c[n - 1] = 2.0 / ((double)n + 2.0);
            a_c[n] = 2.0 * sgn / ((double)n + 3.0);
            for (i = n; i < n + 2; ++i) {
                double r = -0.5 * ((double)i + 1.0);
                double bsum, dsum;
                b_c[0] = r * a_c[0];
                for (m = 2; m <= i; ++m) {
                    bsum = 0.0;
                    for (j = 1; j < m; ++j) {
                        int mmj = m - j;
                        bsum += ((double)j * r - (double)mmj) *
                                a_c[j - 1] * b_c[mmj - 1];
                    }
                    b_c[m - 1] = r * a_c[m - 1] + bsum / (double)m;
                }
                c_c[i - 1] = b_c[i - 1] / ((double)i + 1.0);
                dsum = 0.0;
                for (j = 1; j < i; ++j)
                    dsum += d_c[i - j - 1] * c_c[j - 1];
                d_c[i - 1] = -(dsum + c_c[i - 1]);
            }
            j0 = 0.5 * ((double)n - 1.0) * j0 + 0.5 * z_pow;
            z_pow *= z0;
            j1 = 0.5 * (double)n * j1 + 0.5 * z_pow;
            z_pow *= z0;
            w_pow *= w0;
            t0 = d_c[n - 1] * w_pow * j0;
            w_pow *= w0;
            t1 = d_c[n] * w_pow * j1;
            total += t0 + t1;
            if (fabs(t0) + fabs(t1) <= 1e-16 * fabs(total))
                break;
        }
        if (total <= 0.0) {
            val = 0.0;
        } else {
            double log_val = -f - bcorr + log(total) - QM_HALF_LOG_PI;
            val = (log_val > -745.0) ? exp(log_val) : 0.0;
            if (val < 0.0) val = 0.0;
            if (val > 1.0) val = 1.0;
        }
        if (mu <= 0.0) {
            *p_out = val;
            *q_out = 1.0 - val;
        } else {
            *p_out = 1.0 - val;
            *q_out = val;
        }
        return;
    }

    if (x < a + 1.0) {
        /* Series representation for P(a, x). */
        double ap = a;
        double term = 1.0 / a;
        double total = term;
        double log_p, p_val;
        int it;
        for (it = 0; it < 1000; ++it) {
            ap += 1.0;
            term *= x / ap;
            total += term;
            if (fabs(term) <= fabs(total) * 1e-15)
                break;
        }
        log_p = log_pref + log(total);
        p_val = (log_p > -745.0) ? exp(log_p) : 0.0;
        if (p_val < 0.0) p_val = 0.0;
        if (p_val > 1.0) p_val = 1.0;
        *p_out = p_val;
        *q_out = 1.0 - p_val;
        return;
    }

    {
        /* Continued fraction for Q(a, x). */
        const double fpmin = 1e-300;
        double b_cf = x + 1.0 - a;
        double c_cf = 1.0 / fpmin;
        double d_cf = (fabs(b_cf) >= fpmin) ? (1.0 / b_cf) : (1.0 / fpmin);
        double h_cf = d_cf;
        double log_q, q_val;
        int i;
        for (i = 1; i <= 1000; ++i) {
            double an = -(double)i * ((double)i - a);
            double delta;
            b_cf += 2.0;
            d_cf = an * d_cf + b_cf;
            if (fabs(d_cf) < fpmin)
                d_cf = fpmin;
            c_cf = b_cf + an / c_cf;
            if (fabs(c_cf) < fpmin)
                c_cf = fpmin;
            d_cf = 1.0 / d_cf;
            delta = d_cf * c_cf;
            h_cf *= delta;
            if (fabs(delta - 1.0) < 1e-15)
                break;
        }
        log_q = log_pref + log(h_cf > fpmin ? h_cf : fpmin);
        q_val = (log_q > -745.0) ? exp(log_q) : 0.0;
        if (q_val < 0.0) q_val = 0.0;
        if (q_val > 1.0) q_val = 1.0;
        *p_out = 1.0 - q_val;
        *q_out = q_val;
    }
}

/* Exact scalar F(d1, d2) survival function P(F >= x). */
static double qm_f_sf_scalar(double x, double d1, double d2)
{
    double a, b, log_r;

    if (isnan(x) || isnan(d1) || isnan(d2) || d1 <= 0.0 || d2 <= 0.0)
        return NAN;
    if (x <= 0.0)
        return 1.0;
    if (isinf(x))
        return 0.0;
    if (isinf(d2)) {
        if (isinf(d1))
            return (x > 1.0) ? 0.0 : ((x < 1.0) ? 1.0 : 0.5);
        {
            double p, q;
            qm_gammainc_p_q(0.5 * d1, 0.5 * d1 * x, &p, &q);
            return q;
        }
    }
    if (isinf(d1)) {
        double p, q;
        qm_gammainc_p_q(0.5 * d2, 0.5 * d2 / x, &p, &q);
        return p;
    }

    a = 0.5 * d2;
    b = 0.5 * d1;
    log_r = log(d1) - log(d2) + log(x);

    if (log_r > 690.0) {
        double log_p = qm_log_beta_inv(a, b) - a * log_r - log(a);
        double v;
        if (log_p >= 0.0)
            return 1.0;
        if (log_p <= -745.0)
            return 0.0;
        v = exp(log_p);
        if (v < 0.0) v = 0.0;
        if (v > 1.0) v = 1.0;
        return v;
    }
    if (log_r < -690.0) {
        double log_q = qm_log_beta_inv(b, a) + b * log_r - log(b);
        double v;
        if (log_q <= -54.0)
            return 1.0;
        v = 1.0 - exp(log_q);
        if (v < 0.0) v = 0.0;
        if (v > 1.0) v = 1.0;
        return v;
    }

    {
        double z, w, lam_exact;
        if (x < 1e150 && d1 < 1e150 && d2 < 1e150) {
            double num_w = d1 * x;
            double denom = d2 + num_w;
            z = d2 / denom;
            w = num_w / denom;
        } else if (log_r >= 0.0) {
            double inv_r = exp(-log_r);
            z = inv_r / (1.0 + inv_r);
            w = 1.0 / (1.0 + inv_r);
        } else {
            double r = exp(log_r);
            w = r / (1.0 + r);
            z = 1.0 / (1.0 + r);
        }
        lam_exact = (0.5 <= x && x <= 2.0) ? (z * b * (x - 1.0))
                                           : (a * w - b * z);
        return qm_betainc_zw(a, b, z, w, lam_exact, 1);
    }
}

/* Exact two-sided Student-t p-value 2 * P(T_df >= |t|). */
static double qm_t_sf_two_sided(double t_stat, double df)
{
    double at;

    if (isnan(t_stat) || isnan(df) || df <= 0.0)
        return NAN;
    at = fabs(t_stat);
    if (at == 0.0)
        return 1.0;
    if (isinf(at))
        return 0.0;
    if (isinf(df))
        return erfc(at * QM_INV_SQRT_2);
    if (at > 1e150) {
        double log_ratio = log(df) - 2.0 * log(at);
        if (log_ratio > 40.0)
            return 0.0;
        if (log_ratio < -40.0) {
            double a = 0.5 * df;
            double log_p = qm_log_beta_inv(a, 0.5) + a * log_ratio - log(a);
            double v;
            if (log_p >= 0.0)
                return 1.0;
            if (log_p <= -745.0)
                return 0.0;
            v = exp(log_p);
            if (v < 0.0) v = 0.0;
            if (v > 1.0) v = 1.0;
            return v;
        }
        if (log_ratio >= 0.0) {
            double e_neg = exp(-log_ratio);
            double z = 1.0 / (1.0 + e_neg);
            double w = e_neg / (1.0 + e_neg);
            return qm_betainc_zw(0.5 * df, 0.5, z, w, 0.0, 0);
        } else {
            double e_pos = exp(log_ratio);
            double z = e_pos / (1.0 + e_pos);
            double w = 1.0 / (1.0 + e_pos);
            return qm_betainc_zw(0.5 * df, 0.5, z, w, 0.0, 0);
        }
    }
    return qm_f_sf_scalar(at * at, 1.0, df);
}

/* Vectorized-algorithm digamma psi(z), z > 0 (scalar port). */
static double qm_digamma(double z)
{
    int bad = !isfinite(z) || z <= 0.0;
    int near_root = !bad && z >= 1.25 && z <= 1.75;
    double x = (bad || near_root) ? 12.0 : z;
    double acc = 0.0;
    double inv, inv2, res;
    int it;

    for (it = 0; it < 16; ++it) {
        if (x < 12.0) {
            acc -= 1.0 / x;
            x += 1.0;
        } else {
            break;
        }
    }
    inv = 1.0 / x;
    inv2 = inv * inv;
    res = acc + log(x) - 0.5 * inv -
          inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 *
          (1.0 / 252.0 - inv2 * (1.0 / 240.0 - inv2 / 132.0))));

    if (near_root) {
        double dx = (z - QM_DIGAMMA_X0_HI) - QM_DIGAMMA_X0_LO;
        double p_val = 0.0;
        int k;
        for (k = 20; k >= 0; --k)
            p_val = p_val * dx + QM_DIGAMMA_ROOT_COEFFS[k];
        res = p_val * dx;
    }
    if (bad)
        res = (z == INFINITY) ? INFINITY : NAN;
    return res;
}

/* Vectorized-algorithm trigamma psi_1(z), z > 0 (scalar port). */
static double qm_trigamma(double z)
{
    int bad = !isfinite(z) || z <= 0.0;
    double x = bad ? 12.0 : z;
    double acc = 0.0;
    double inv, inv2, res;
    int it;

    for (it = 0; it < 16; ++it) {
        if (x < 12.0) {
            acc += 1.0 / (x * x);
            x += 1.0;
        } else {
            break;
        }
    }
    inv = 1.0 / x;
    inv2 = inv * inv;
    res = acc + inv * (1.0 + 0.5 * inv + inv2 * (1.0 / 6.0 + inv2 *
          (-1.0 / 30.0 + inv2 * (1.0 / 42.0 + inv2 *
          (-1.0 / 30.0 + inv2 * (5.0 / 66.0))))));
    if (bad)
        res = (z == INFINITY) ? 0.0 : NAN;
    return res;
}

/* ------------------------------------------------------------------ */
/* Exact log-F quantiles + Winsorized log-F moments                    */
/* (ql_deviance.py::_log_f_quantile_scalar / _winsorized_log_f_moments) */
/* ------------------------------------------------------------------ */

static double qm_log_f_quantile(double prob, double d1, double d2)
{
    double target_sf = 1.0 - prob;
    double lo = -2.0, hi = 2.0;
    int it;

    while (qm_f_sf_scalar(exp(lo), d1, d2) < target_sf && lo > -600.0)
        lo *= 2.0;
    while (qm_f_sf_scalar(exp(hi), d1, d2) > target_sf && hi < 600.0)
        hi *= 2.0;
    for (it = 0; it < 56; ++it) {
        double mid = 0.5 * (lo + hi);
        if (qm_f_sf_scalar(exp(mid), d1, d2) > target_sf)
            lo = mid;
        else
            hi = mid;
        if (hi - lo <= 1e-13 * fmax(1.0, fabs(mid)))
            break;
    }
    return 0.5 * (lo + hi);
}

static double qm_logaddexp0(double u)
{
    /* numpy logaddexp(0, u) = max(0, u) + log1p(exp(-|u|)). */
    if (u > 0.0)
        return u + log1p(exp(-u));
    return log1p(exp(u));
}

/* Exact mean / variance of Z = log(F(d1, d2)) Winsorized at (p_lo, 1-p_hi). */
static void qm_winsorized_log_f_moments(double d1, double d2,
                                        double p_lo, double p_hi,
                                        double *mean_out, double *var_out)
{
    double z_lo = qm_log_f_quantile(p_lo, d1, d2);
    double z_hi = qm_log_f_quantile(1.0 - p_hi, d1, d2);
    double half_w = 0.5 * (z_hi - z_lo);
    double mid = 0.5 * (z_hi + z_lo);
    double a = 0.5 * d1;
    double b = 0.5 * d2;
    double ld = log(d1 / d2);
    double log_norm = lgamma(a + b) - lgamma(a) - lgamma(b) + a * ld;
    double int_z = 0.0, int_z2 = 0.0;
    double mean_w, ex2_w, var_w;
    int i;

    for (i = 0; i < 32; ++i) {
        double z = mid + half_w * QM_GL32_T[i];
        double w = half_w * QM_GL32_W[i];
        double u = ld + z;
        double log_1pu = qm_logaddexp0(u);
        double log_pdf = log_norm + a * z - (a + b) * log_1pu;
        double pdf;
        if (log_pdf < -745.0)
            log_pdf = -745.0;
        if (log_pdf > 700.0)
            log_pdf = 700.0;
        pdf = exp(log_pdf);
        int_z += w * z * pdf;
        int_z2 += w * z * z * pdf;
    }

    mean_w = p_lo * z_lo + p_hi * z_hi + int_z;
    ex2_w = p_lo * z_lo * z_lo + p_hi * z_hi * z_hi + int_z2;
    var_w = ex2_w - mean_w * mean_w;
    if (var_w < 1e-12)
        var_w = 1e-12;
    *mean_out = mean_w;
    *var_out = var_w;
}


/* ------------------------------------------------------------------ */
/* numpy-compatible array helpers                                      */
/* ------------------------------------------------------------------ */

/* Stable merge sort of doubles ascending.  scratch must hold n doubles. */
static void qm_sort_double(int n, double *a, double *scratch)
{
    int width, i;
    double *src = a;
    double *dst = scratch;

    if (n <= 1)
        return;
    for (width = 1; width < n; width *= 2) {
        int lo;
        for (lo = 0; lo < n; lo += 2 * width) {
            int mid = lo + width;
            int hi = lo + 2 * width;
            int i1 = lo, i2 = mid, o = lo;
            if (mid > n) mid = n;
            if (hi > n) hi = n;
            while (i1 < mid && i2 < hi) {
                if (src[i2] < src[i1])
                    dst[o++] = src[i2++];
                else
                    dst[o++] = src[i1++];
            }
            while (i1 < mid)
                dst[o++] = src[i1++];
            while (i2 < hi)
                dst[o++] = src[i2++];
        }
        {
            double *tmp = src;
            src = dst;
            dst = tmp;
        }
    }
    if (src != a) {
        for (i = 0; i < n; ++i)
            a[i] = src[i];
    }
}

/* Stable argsort ascending: on return idx[k] = original position of the
 * k-th smallest value.  idx_scratch holds n ints, val_scratch n doubles. */
static void qm_argsort(int n, const double *a, int *idx, int *idx_scratch,
                       double *val_scratch)
{
    int i, width;
    int *src = idx;
    int *dst = idx_scratch;

    for (i = 0; i < n; ++i) {
        idx[i] = i;
        val_scratch[i] = a[i];
    }
    if (n <= 1)
        return;
    for (width = 1; width < n; width *= 2) {
        int lo;
        for (lo = 0; lo < n; lo += 2 * width) {
            int mid = lo + width;
            int hi = lo + 2 * width;
            int i1 = lo, i2 = mid, o = lo;
            if (mid > n) mid = n;
            if (hi > n) hi = n;
            while (i1 < mid && i2 < hi) {
                if (val_scratch[src[i2]] < val_scratch[src[i1]])
                    dst[o++] = src[i2++];
                else
                    dst[o++] = src[i1++];
            }
            while (i1 < mid)
                dst[o++] = src[i1++];
            while (i2 < hi)
                dst[o++] = src[i2++];
        }
        {
            int *tmp = src;
            src = dst;
            dst = tmp;
        }
    }
    if (src != idx) {
        for (i = 0; i < n; ++i)
            idx[i] = src[i];
    }
}

/* numpy _lerp: a + (b-a)*t for t < 0.5, else b - (b-a)*(1-t). */
static double qm_lerp(double a, double b, double t)
{
    double diff = b - a;
    double r = a + diff * t;
    if (t >= 0.5)
        r = b - diff * (1.0 - t);
    return r;
}

/* numpy quantile (method="linear") on an already-sorted array. */
static double qm_quantile_sorted(const double *s, int n, double q)
{
    double virtual = (double)(n - 1) * q;
    int prev;
    double gamma;

    if (n <= 1)
        return s[0];
    if (virtual >= (double)(n - 1))
        return s[n - 1];
    if (virtual < 0.0)
        return s[0];
    prev = (int)floor(virtual);
    gamma = virtual - (double)prev;
    return qm_lerp(s[prev], s[prev + 1], gamma);
}

/* numpy quantile (method="linear"); scratch must hold 2n doubles. */
static double qm_quantile(int n, const double *a, double q, double *scratch)
{
    int i;
    for (i = 0; i < n; ++i)
        scratch[i] = a[i];
    qm_sort_double(n, scratch, scratch + n);
    return qm_quantile_sorted(scratch, n, q);
}

/* numpy median; scratch must hold 2n doubles. */
static double qm_median(int n, const double *a, double *scratch)
{
    int i;
    if (n <= 0)
        return NAN;
    for (i = 0; i < n; ++i)
        scratch[i] = a[i];
    qm_sort_double(n, scratch, scratch + n);
    if (n % 2 == 1)
        return scratch[n / 2];
    return (scratch[n / 2 - 1] + scratch[n / 2]) / 2.0;
}

static double qm_mean(int n, const double *a)
{
    double s = 0.0;
    int i;
    for (i = 0; i < n; ++i)
        s += a[i];
    return s / (double)n;
}

/* numpy var with ddof=1 (callers guarantee n >= 2). */
static double qm_var_ddof1(int n, const double *a)
{
    double m = qm_mean(n, a);
    double s = 0.0;
    int i;
    for (i = 0; i < n; ++i) {
        double d = a[i] - m;
        s += d * d;
    }
    return s / (double)(n - 1);
}

/* numpy std with ddof=0. */
static double qm_std_ddof0(int n, const double *a)
{
    double m = qm_mean(n, a);
    double s = 0.0;
    int i;
    for (i = 0; i < n; ++i) {
        double d = a[i] - m;
        s += d * d;
    }
    return sqrt(s / (double)n);
}

/* numpy round(x, 4): scale by 1e4, rint (half-to-even), scale back. */
static double qm_round4(double x)
{
    return rint(x * 10000.0) / 10000.0;
}

/* numpy linspace(0, 1, num) with endpoint=True. */
static void qm_linspace01(int num, double *y)
{
    double step;
    int i;
    if (num <= 1) {
        if (num == 1)
            y[0] = 0.0;
        return;
    }
    step = 1.0 / (double)(num - 1);
    for (i = 0; i < num; ++i)
        y[i] = (double)i * step;
    y[num - 1] = 1.0;
}

/* Benjamini-Hochberg adjustment preserving NaN positions
 * (inference.py::bh_adjust).  Serial sections only; manages its own
 * scratch.  p and q may not alias. */
static void qm_bh_adjust(int n, const double *p, double *q)
{
    int m = 0, i, k;
    int *cp, *order, *oscr;
    double *cv, *vs, *qs;

    if (n <= 0)
        return;
    cp = (int *)malloc((size_t)n * sizeof(int));
    order = (int *)malloc((size_t)n * sizeof(int));
    oscr = (int *)malloc((size_t)n * sizeof(int));
    cv = (double *)malloc((size_t)n * sizeof(double));
    vs = (double *)malloc((size_t)n * sizeof(double));
    qs = (double *)malloc((size_t)n * sizeof(double));
    if (!cp || !order || !oscr || !cv || !vs || !qs) {
        free(cp); free(order); free(oscr); free(cv); free(vs); free(qs);
        for (i = 0; i < n; ++i)
            q[i] = NAN;
        return;
    }
    for (i = 0; i < n; ++i)
        q[i] = NAN;
    for (i = 0; i < n; ++i) {
        if (isfinite(p[i])) {
            cv[m] = p[i];
            cp[m] = i;
            ++m;
        }
    }
    if (m > 0) {
        qm_argsort(m, cv, order, oscr, vs);
        for (k = 0; k < m; ++k)
            qs[k] = cv[order[k]] * ((double)m / (double)(k + 1));
        for (k = m - 2; k >= 0; --k) {
            if (qs[k + 1] < qs[k])
                qs[k] = qs[k + 1];
        }
        for (k = 0; k < m; ++k) {
            double val = qs[k];
            if (val < 0.0) val = 0.0;
            if (val > 1.0) val = 1.0;
            q[cp[order[k]]] = val;
        }
    }
    free(cp); free(order); free(oscr); free(cv); free(vs); free(qs);
}

/* ------------------------------------------------------------------ */
/* Small dense linear algebra                                          */
/* ------------------------------------------------------------------ */

/* Symmetric eigendecomposition via cyclic Jacobi rotations.
 * a_in: (n x n) row-major symmetric (not modified); n >= 1.
 * On return eig[0..n-1] are ascending eigenvalues and v (n x n row-major)
 * stores eigenvectors as columns: v[p + i*n] = component p of eigenvector i.
 * work must hold 2*n*n + 2*n doubles; iwork must hold n ints. */
static void qm_eigh(int n, const double *a_in, double *eig, double *v,
                    double *work, int *iwork)
{
    double *w = work;
    double *vtmp = work + (size_t)n * n;
    double *colbuf = work + 2 * (size_t)n * n;
    double *eigs = colbuf + n;
    int *order = iwork;
    double frobsq = 0.0;
    int i, j, p, q, sweep;

    for (i = 0; i < n * n; ++i)
        w[i] = a_in[i];
    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j)
            vtmp[i * n + j] = (i == j) ? 1.0 : 0.0;
        frobsq += w[i * n + i] * w[i * n + i];
    }
    for (i = 0; i < n; ++i)
        for (j = i + 1; j < n; ++j)
            frobsq += 2.0 * w[i * n + j] * w[i * n + j];

    if (n > 1 && frobsq > 0.0) {
        double thresh = QM_EPS * sqrt(frobsq);
        for (sweep = 0; sweep < 100; ++sweep) {
            double off = 0.0;
            for (i = 0; i < n; ++i)
                for (j = i + 1; j < n; ++j)
                    off += w[i * n + j] * w[i * n + j];
            if (sqrt(off) <= thresh)
                break;
            for (p = 0; p < n - 1; ++p) {
                for (q = p + 1; q < n; ++q) {
                    double apq = w[p * n + q];
                    double app, aqq, theta, t, c, s;
                    if (apq == 0.0)
                        continue;
                    app = w[p * n + p];
                    aqq = w[q * n + q];
                    theta = (aqq - app) / (2.0 * apq);
                    t = 1.0 / (fabs(theta) + sqrt(1.0 + theta * theta));
                    if (theta < 0.0)
                        t = -t;
                    c = 1.0 / sqrt(t * t + 1.0);
                    s = t * c;
                    for (i = 0; i < n; ++i) {
                        if (i != p && i != q) {
                            double aip = w[i * n + p];
                            double aiq = w[i * n + q];
                            double np_ = c * aip - s * aiq;
                            double nq_ = s * aip + c * aiq;
                            w[i * n + p] = np_;
                            w[p * n + i] = np_;
                            w[i * n + q] = nq_;
                            w[q * n + i] = nq_;
                        }
                    }
                    w[p * n + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                    w[q * n + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                    w[p * n + q] = 0.0;
                    w[q * n + p] = 0.0;
                    for (i = 0; i < n; ++i) {
                        double vip = vtmp[i * n + p];
                        double viq = vtmp[i * n + q];
                        vtmp[i * n + p] = c * vip - s * viq;
                        vtmp[i * n + q] = s * vip + c * viq;
                    }
                }
            }
        }
    }

    /* extract diagonal, sort ascending, permute eigenvector columns */
    for (i = 0; i < n; ++i) {
        eig[i] = w[i * n + i];
        order[i] = i;
    }
    for (i = 1; i < n; ++i) {
        int key = order[i];
        double kv = eig[key];
        j = i - 1;
        while (j >= 0 && eig[order[j]] > kv) {
            order[j + 1] = order[j];
            --j;
        }
        order[j + 1] = key;
    }
    for (i = 0; i < n; ++i) {
        int src = order[i];
        eigs[i] = eig[src];
        for (p = 0; p < n; ++p)
            colbuf[p] = vtmp[p * n + src];
        for (p = 0; p < n; ++p)
            v[p * n + i] = colbuf[p];
    }
    for (i = 0; i < n; ++i)
        eig[i] = eigs[i];
}

/* Column-equilibrated orthonormalization matching
 * glmm_eb.py::_orthonormalize_design (Householder QR).
 * Returns 0 ok, or QM_GLMM_EB_ERR_* (-1 non-finite, -2 zero column,
 * -3 rank deficient, -4 zero contrast).  On success writes Q (N*P),
 * c_q (P) and *scale_out.
 * work must hold 2*N*P + P*P + 4*P doubles. */
static int qm_orthonormalize_design(int N, int P, const double *X,
                                    const double *contrast, double *Q,
                                    double *c_q, double *scale_out,
                                    double *work)
{
    double *A = work;                       /* N*P */
    double *V = work + (size_t)N * P;       /* N*P reflectors */
    double *col_norm = V + (size_t)N * P;   /* P */
    double *c_eq = col_norm + P;            /* P */
    double *wv = c_eq + P;                  /* P */
    double *R = wv + P;                     /* P*P */
    double *tau = R + (size_t)P * P;        /* P */
    int i, j, k;
    double r_max, tol, scale;

    for (i = 0; i < N * P; ++i) {
        if (!isfinite(X[i]))
            return QM_GLMM_EB_ERR_NONFINITE_DESIGN;
    }
    for (j = 0; j < P; ++j) {
        if (!isfinite(contrast[j]))
            return QM_GLMM_EB_ERR_NONFINITE_DESIGN;
    }
    for (j = 0; j < P; ++j) {
        double s = 0.0;
        for (i = 0; i < N; ++i) {
            double x = X[i * P + j];
            s += x * x;
        }
        col_norm[j] = sqrt(s);
        if (!(col_norm[j] > 0.0))
            return QM_GLMM_EB_ERR_ZERO_COLUMN;
    }
    for (i = 0; i < N; ++i)
        for (j = 0; j < P; ++j)
            A[i * P + j] = X[i * P + j] / col_norm[j];
    for (j = 0; j < P; ++j)
        c_eq[j] = contrast[j] / col_norm[j];

    /* Householder QR of A (N x P, N > P). */
    for (j = 0; j < P; ++j) {
        double norm = 0.0, alpha, beta, v0, vnorm2, tauj;
        for (i = j; i < N; ++i) {
            double x = A[i * P + j];
            norm += x * x;
        }
        norm = sqrt(norm);
        if (norm == 0.0) {
            tau[j] = 0.0;
            for (i = j; i < N; ++i)
                V[i * P + j] = 0.0;
            continue;
        }
        alpha = A[j * P + j];
        beta = (alpha >= 0.0) ? -norm : norm;
        v0 = alpha - beta;
        vnorm2 = v0 * v0 + (norm * norm - alpha * alpha);
        tauj = 2.0 / vnorm2;
        tau[j] = tauj;
        V[j * P + j] = v0;
        for (i = j + 1; i < N; ++i)
            V[i * P + j] = A[i * P + j];
        for (k = j; k < P; ++k) {
            double dot = v0 * A[j * P + k];
            for (i = j + 1; i < N; ++i)
                dot += V[i * P + j] * A[i * P + k];
            dot *= tauj;
            A[j * P + k] -= v0 * dot;
            for (i = j + 1; i < N; ++i)
                A[i * P + k] -= V[i * P + j] * dot;
        }
        A[j * P + j] = beta;
        for (i = j + 1; i < N; ++i)
            A[i * P + j] = 0.0;
    }

    for (i = 0; i < P; ++i)
        for (j = 0; j < P; ++j)
            R[i * P + j] = (j >= i) ? A[i * P + j] : 0.0;

    r_max = 0.0;
    for (j = 0; j < P; ++j) {
        double d = fabs(R[j * P + j]);
        if (d > r_max)
            r_max = d;
    }
    tol = (double)(N > P ? N : P) * QM_EPS * 64.0 * fmax(r_max, 1.0);
    for (j = 0; j < P; ++j) {
        if (fabs(R[j * P + j]) <= tol)
            return QM_GLMM_EB_ERR_RANK_DEFICIENT;
    }

    /* w = solve(R^T, c_eq): forward substitution (R^T lower triangular) */
    for (i = 0; i < P; ++i) {
        double s = c_eq[i];
        for (j = 0; j < i; ++j)
            s -= R[j * P + i] * wv[j];
        wv[i] = s / R[i * P + i];
    }
    scale = 0.0;
    for (i = 0; i < P; ++i)
        scale += wv[i] * wv[i];
    scale = sqrt(scale);
    if (!(scale > 0.0 && isfinite(scale)))
        return QM_GLMM_EB_ERR_ZERO_CONTRAST;
    for (i = 0; i < P; ++i)
        c_q[i] = wv[i] / scale;
    *scale_out = scale;

    /* Q = H_0 H_1 ... H_{P-1} I[:, :P]: apply reflectors in reverse */
    for (i = 0; i < N; ++i)
        for (j = 0; j < P; ++j)
            Q[i * P + j] = (i == j) ? 1.0 : 0.0;
    for (j = P - 1; j >= 0; --j) {
        double tauj = tau[j];
        if (tauj == 0.0)
            continue;
        for (k = 0; k < P; ++k) {
            double dot = V[j * P + j] * Q[j * P + k];
            for (i = j + 1; i < N; ++i)
                dot += V[i * P + j] * Q[i * P + k];
            dot *= tauj;
            Q[j * P + k] -= V[j * P + j] * dot;
            for (i = j + 1; i < N; ++i)
                Q[i * P + k] -= V[i * P + j] * dot;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Phipson-Smyth (2016) robust EB moderation                           */
/* (glmm_eb.py::fit_smyth_eb_robust)                                   */
/* ------------------------------------------------------------------ */

/* Context for the Winsorized log-F mixture moment matching. */
typedef struct {
    int het;                 /* heterogeneous-df stratified matching */
    int n_strata;
    double strata_df[5];
    double strata_w[5];
    double d_ref;
    double ref_off;
    double p_lo, p_hi;
} qm_mix_ctx;

static void qm_mix_moments(const qm_mix_ctx *ctx, double d0_val,
                           double *mm_out, double *vv_out)
{
    if (!ctx->het) {
        qm_winsorized_log_f_moments(ctx->d_ref, d0_val, ctx->p_lo, ctx->p_hi,
                                    mm_out, vv_out);
        return;
    }
    {
        double mm = 0.0, vv = 0.0;
        int s;
        for (s = 0; s < ctx->n_strata; ++s) {
            double mk, vk, dk_off;
            qm_winsorized_log_f_moments(ctx->strata_df[s], d0_val,
                                        ctx->p_lo, ctx->p_hi, &mk, &vk);
            dk_off = qm_digamma(0.5 * ctx->strata_df[s]) -
                     log(0.5 * ctx->strata_df[s]);
            mm += ctx->strata_w[s] * (mk - (dk_off - ctx->ref_off));
            vv += ctx->strata_w[s] * vk;
        }
        *mm_out = mm;
        *vv_out = vv;
    }
}

/*
 * Scale-invariant Phipson-Smyth (2016) Winsorized log-F empirical Bayes
 * variance moderation.  Port of glmm_eb.py::fit_smyth_eb_robust.
 *
 * s2, df: (n_feat,) unbiased variance estimates and residual dfs (NaN allowed).
 * trend_log: (n_feat,) optional independent log-scale prior covariate or NULL.
 * Outputs: *d0_global_out, d0_vec / s2_post / prior_sq (n_feat,).
 * Returns 0 on success, QM_GLMM_EB_ERR_INTERNAL on allocation failure.
 */
static int qm_eb_fit_robust(int n_feat, const double *s2, const double *df,
                            const double *trend_log, int eb_robust,
                            double win_lo, double win_hi, double d0_cap,
                            double d0_min, double outlier_fdr,
                            double *d0_global_out, double *d0_vec,
                            double *s2_post, double *prior_sq)
{
    int f, i, j, n_fit = 0;
    int *ok_fit = NULL, *ok_nonneg = NULL, *valid = NULL;
    int *cidx = NULL, *cpos = NULL, *stratum_of = NULL;
    int *order = NULL, *oscr = NULL;
    double *dbuf = NULL;
    int *ibuf = NULL;
    double *log_s2, *base_log, *ratio_buf, *ls2_ok, *s2_ok, *df_ok;
    double *z_raw, *z_fit, *e_fit, *cbuf, *cbuf2, *rounded, *ssort;
    double *cv, *cd, *pc, *qup;
    int *i_ok_fit, *i_ok_nonneg, *i_valid, *i_cidx, *i_cpos, *i_stratum;
    int *i_order, *i_oscr;
    double d0_g = 0.0, log_offset = 0.0;
    double d_ref = 0.0, e_ref = 0.0;
    int het_df = 0;
    size_t n_dbl, n_int;

    if (n_feat <= 0) {
        *d0_global_out = 0.0;
        return 0;
    }

    /* worst case n_fit = n_feat */
    n_dbl = (size_t)18 * n_feat + 64;
    n_int = (size_t)9 * n_feat + 64;
    dbuf = (double *)malloc(n_dbl * sizeof(double));
    ibuf = (int *)malloc(n_int * sizeof(int));
    if (!dbuf || !ibuf) {
        free(dbuf);
        free(ibuf);
        return QM_GLMM_EB_ERR_INTERNAL;
    }

    /* partition double block */
    log_s2 = dbuf;
    base_log = log_s2 + n_feat;
    ratio_buf = base_log + n_feat;
    ls2_ok = ratio_buf + n_feat;
    s2_ok = ls2_ok + n_feat;
    df_ok = s2_ok + n_feat;
    z_raw = df_ok + n_feat;
    z_fit = z_raw + n_feat;
    e_fit = z_fit + n_feat;
    cbuf = e_fit + n_feat;
    cbuf2 = cbuf + n_feat;
    rounded = cbuf2 + n_feat;
    ssort = rounded + n_feat;          /* 2*n_feat */
    cv = ssort + 2 * (size_t)n_feat;
    cd = cv + n_feat;
    pc = cd + n_feat;
    qup = pc + n_feat;
    /* partition int block */
    i_ok_fit = ibuf;
    i_ok_nonneg = i_ok_fit + n_feat;
    i_valid = i_ok_nonneg + n_feat;
    i_cidx = i_valid + n_feat;
    i_cpos = i_cidx + n_feat;
    i_stratum = i_cpos + n_feat;
    i_order = i_stratum + n_feat;
    i_oscr = i_order + n_feat;
    ok_fit = i_ok_fit;
    ok_nonneg = i_ok_nonneg;
    valid = i_valid;
    cidx = i_cidx;
    cpos = i_cpos;
    stratum_of = i_stratum;
    order = i_order;
    oscr = i_oscr;

    for (f = 0; f < n_feat; ++f) {
        ok_fit[f] = isfinite(s2[f]) && s2[f] > 0.0 &&
                    isfinite(df[f]) && df[f] >= 1.0;
        ok_nonneg[f] = isfinite(s2[f]) && s2[f] >= 0.0 &&
                       isfinite(df[f]) && df[f] >= 1.0;
        if (ok_fit[f])
            ++n_fit;
        log_s2[f] = log(fmax(s2[f], 1e-300));
    }

    if (n_fit < 3) {
        *d0_global_out = 0.0;
        for (f = 0; f < n_feat; ++f) {
            d0_vec[f] = 0.0;
            s2_post[f] = ok_fit[f] ? s2[f] : NAN;
            prior_sq[f] = ok_fit[f] ? s2[f] : 1.0;
        }
        free(dbuf);
        free(ibuf);
        return 0;
    }

    /* compact ok_fit features */
    j = 0;
    for (f = 0; f < n_feat; ++f) {
        if (ok_fit[f]) {
            cidx[j] = f;
            s2_ok[j] = s2[f];
            df_ok[j] = df[f];
            ls2_ok[j] = log_s2[f];
            ++j;
        }
    }

    /* base_log */
    if (trend_log == NULL) {
        double med = qm_median(n_fit, ls2_ok, ssort);
        for (f = 0; f < n_feat; ++f)
            base_log[f] = med;
    } else {
        int cnt = 0;
        double med_tr;
        for (i = 0; i < n_fit; ++i) {
            double t = trend_log[cidx[i]];
            if (isfinite(t))
                cbuf[cnt++] = t;
        }
        if (cnt > 0)
            med_tr = qm_median(cnt, cbuf, ssort);
        else
            med_tr = qm_median(n_fit, ls2_ok, ssort);
        for (f = 0; f < n_feat; ++f)
            base_log[f] = isfinite(trend_log[f]) ? trend_log[f] : med_tr;
    }

    for (i = 0; i < n_fit; ++i)
        z_raw[i] = ls2_ok[i] - base_log[cidx[i]];

    d_ref = qm_median(n_fit, df_ok, ssort);
    {
        double maxdev = 0.0;
        for (i = 0; i < n_fit; ++i) {
            double d = fabs(df_ok[i] - d_ref);
            if (d > maxdev)
                maxdev = d;
        }
        het_df = maxdev > 1e-6;
    }
    if (het_df) {
        e_ref = qm_digamma(0.5 * d_ref) - log(0.5 * d_ref);
        for (i = 0; i < n_fit; ++i) {
            double hd = 0.5 * df_ok[i];
            double e_i = qm_digamma(hd) - log(hd);
            z_fit[i] = z_raw[i] - (e_i - e_ref);
        }
    } else {
        for (i = 0; i < n_fit; ++i)
            z_fit[i] = z_raw[i];
    }

    {
        double d0_lo = fmax(d0_min, 1e-3);
        double d0_hi = fmax(d0_cap, d0_lo);

        if (eb_robust && n_fit >= 10) {
            qm_mix_ctx ctx;
            double emp_var = 0.0, emp_mean = 0.0;
            double m_min, v_min, m_max, v_max, exp_mean;
            int n_strata = 0;
            int strata_cnt[5];
            double strata_df[5], strata_w[5];

            ctx.het = het_df;
            ctx.p_lo = win_lo;
            ctx.p_hi = win_hi;
            ctx.d_ref = d_ref;
            ctx.ref_off = e_ref;

            if (het_df) {
                /* stratified Winsorized moment matching across df strata */
                int n_unique = 0;
                double uvals[6];
                int ucnts[6];
                int too_many = 0;

                for (i = 0; i < n_fit; ++i)
                    rounded[i] = qm_round4(df_ok[i]);
                qm_argsort(n_fit, rounded, order, oscr, ssort);
                /* scan runs of equal rounded values in sorted order */
                i = 0;
                while (i < n_fit) {
                    double val = rounded[order[i]];
                    int cnt = 1;
                    while (i + cnt < n_fit &&
                           rounded[order[i + cnt]] == val)
                        ++cnt;
                    if (n_unique < 6) {
                        uvals[n_unique] = val;
                        ucnts[n_unique] = cnt;
                    }
                    ++n_unique;
                    i += cnt;
                }
                if (n_unique > 5)
                    too_many = 1;
                else {
                    int min_cnt = ucnts[0];
                    for (j = 1; j < n_unique; ++j)
                        if (ucnts[j] < min_cnt)
                            min_cnt = ucnts[j];
                    if (min_cnt < 10)
                        too_many = 1;
                }

                for (i = 0; i < n_fit; ++i)
                    stratum_of[i] = -1;

                if (!too_many) {
                    /* one stratum per unique rounded df value (ascending) */
                    for (j = 0; j < n_unique; ++j) {
                        int cnt = 0;
                        for (i = 0; i < n_fit; ++i) {
                            if (rounded[i] == uvals[j]) {
                                stratum_of[i] = n_strata;
                                ++cnt;
                            }
                        }
                        strata_cnt[n_strata] = cnt;
                        ++n_strata;
                    }
                } else {
                    /* quantile-bin strata */
                    int n_bins = n_fit / 20;
                    double qbuf[6], edges[6];
                    int b;
                    if (n_bins < 1) n_bins = 1;
                    if (n_bins > 5) n_bins = 5;
                    qm_linspace01(n_bins + 1, qbuf);
                    for (i = 0; i < n_fit; ++i)
                        ssort[i] = df_ok[i];
                    qm_sort_double(n_fit, ssort, ssort + n_fit);
                    for (b = 0; b <= n_bins; ++b)
                        edges[b] = qm_quantile_sorted(ssort, n_fit, qbuf[b]);
                    for (b = 0; b < n_bins; ++b) {
                        int cnt = 0;
                        for (i = 0; i < n_fit; ++i) {
                            int in = (df_ok[i] >= edges[b]) &&
                                ((b == n_bins - 1)
                                     ? (df_ok[i] <= edges[b + 1])
                                     : (df_ok[i] < edges[b + 1]));
                            if (in)
                                ++cnt;
                        }
                        if (cnt >= 5) {
                            for (i = 0; i < n_fit; ++i) {
                                int in = (df_ok[i] >= edges[b]) &&
                                    ((b == n_bins - 1)
                                         ? (df_ok[i] <= edges[b + 1])
                                         : (df_ok[i] < edges[b + 1]));
                                if (in)
                                    stratum_of[i] = n_strata;
                            }
                            strata_cnt[n_strata] = cnt;
                            ++n_strata;
                        }
                    }
                }
                if (n_strata == 0) {
                    for (i = 0; i < n_fit; ++i)
                        stratum_of[i] = 0;
                    strata_cnt[0] = n_fit;
                    n_strata = 1;
                }

                /* per-stratum Winsorized empirical moments */
                {
                    double tot_cnt = 0.0;
                    int s;
                    for (s = 0; s < n_strata; ++s)
                        tot_cnt += (double)strata_cnt[s];
                    for (s = 0; s < n_strata; ++s) {
                        int cnt = 0;
                        double dk, ql, qh, m, v, wk;
                        for (i = 0; i < n_fit; ++i) {
                            if (stratum_of[i] == s)
                                cbuf[cnt++] = df_ok[i];
                        }
                        dk = qm_median(cnt, cbuf, ssort);
                        cnt = 0;
                        for (i = 0; i < n_fit; ++i) {
                            if (stratum_of[i] == s)
                                cbuf2[cnt++] = z_fit[i];
                        }
                        ql = qm_quantile(cnt, cbuf2, win_lo, ssort);
                        qh = qm_quantile(cnt, cbuf2, 1.0 - win_hi, ssort);
                        m = 0.0;
                        for (j = 0; j < cnt; ++j) {
                            double z = cbuf2[j];
                            if (z < ql) z = ql;
                            if (z > qh) z = qh;
                            cbuf2[j] = z;
                            m += z;
                        }
                        m /= (double)cnt;
                        v = 0.0;
                        for (j = 0; j < cnt; ++j) {
                            double d = cbuf2[j] - m;
                            v += d * d;
                        }
                        v /= (double)(cnt - 1);
                        wk = (double)cnt / tot_cnt;
                        emp_var += wk * v;
                        emp_mean += wk * m;
                        strata_df[s] = dk;
                        strata_w[s] = wk;
                    }
                }
                ctx.n_strata = n_strata;
                for (j = 0; j < n_strata; ++j) {
                    ctx.strata_df[j] = strata_df[j];
                    ctx.strata_w[j] = strata_w[j];
                }
            } else {
                /* homogeneous df: single Winsorized sample */
                double q_lo = qm_quantile(n_fit, z_fit, win_lo, ssort);
                double q_hi = qm_quantile(n_fit, z_fit, 1.0 - win_hi, ssort);
                double m = 0.0, v = 0.0;
                for (i = 0; i < n_fit; ++i) {
                    double z = z_fit[i];
                    if (z < q_lo) z = q_lo;
                    if (z > q_hi) z = q_hi;
                    cbuf[i] = z;
                    m += z;
                }
                m /= (double)n_fit;
                for (i = 0; i < n_fit; ++i) {
                    double d = cbuf[i] - m;
                    v += d * d;
                }
                v /= (double)(n_fit - 1);
                emp_var = v;
                emp_mean = m;
                ctx.n_strata = 0;
            }

            qm_mix_moments(&ctx, d0_lo, &m_min, &v_min);
            qm_mix_moments(&ctx, d0_hi, &m_max, &v_max);
            if (emp_var <= v_max) {
                d0_g = d0_hi;
                exp_mean = m_max;
            } else if (emp_var >= v_min) {
                d0_g = d0_lo;
                exp_mean = m_min;
            } else {
                double lo_l = log(d0_lo), hi_l = log(d0_hi);
                int it;
                double m_mid, v_mid;
                for (it = 0; it < 44; ++it) {
                    double mid_l = 0.5 * (lo_l + hi_l);
                    qm_mix_moments(&ctx, exp(mid_l), &m_mid, &v_mid);
                    if (v_mid > emp_var)
                        lo_l = mid_l;
                    else
                        hi_l = mid_l;
                    if (hi_l - lo_l <= 1e-10)
                        break;
                }
                d0_g = exp(0.5 * (lo_l + hi_l));
                qm_mix_moments(&ctx, d0_g, &exp_mean, &v_mid);
            }
            log_offset = emp_mean - exp_mean;
        } else {
            /* trigamma moment matching (eb_robust = 0 or n_fit < 10) */
            double trig_mean = 0.0, excess_var, trig_hi, trig_lo;
            for (i = 0; i < n_fit; ++i) {
                double hd = 0.5 * df_ok[i];
                e_fit[i] = z_raw[i] - qm_digamma(hd) + log(hd);
                trig_mean += qm_trigamma(hd);
            }
            trig_mean /= (double)n_fit;
            excess_var = qm_var_ddof1(n_fit, e_fit) - trig_mean;
            trig_hi = qm_trigamma(0.5 * d0_hi);
            trig_lo = qm_trigamma(0.5 * d0_lo);
            if (excess_var <= trig_hi) {
                d0_g = d0_hi;
            } else if (excess_var >= trig_lo) {
                d0_g = d0_lo;
            } else {
                double lo_l = log(d0_lo), hi_l = log(d0_hi);
                int it;
                for (it = 0; it < 52; ++it) {
                    double mid_l = 0.5 * (lo_l + hi_l);
                    if (qm_trigamma(0.5 * exp(mid_l)) > excess_var)
                        lo_l = mid_l;
                    else
                        hi_l = mid_l;
                }
                d0_g = exp(0.5 * (lo_l + hi_l));
            }
            log_offset = qm_mean(n_fit, e_fit) + qm_digamma(0.5 * d0_g) -
                         log(0.5 * d0_g);
        }
    }

    for (f = 0; f < n_feat; ++f) {
        double v = base_log[f] + log_offset;
        if (v < -100.0) v = -100.0;
        if (v > 100.0) v = 100.0;
        prior_sq[f] = exp(v);
        d0_vec[f] = d0_g;
    }

    /* BH-calibrated upper-tail outlier attenuation of d0_g */
    if (eb_robust && d0_g > 0.0 && outlier_fdr > 0.0) {
        int n_valid = 0;
        for (f = 0; f < n_feat; ++f) {
            double ratio = s2[f] / fmax(prior_sq[f], 1e-300);
            ratio_buf[f] = ratio;
            valid[f] = ok_fit[f] && isfinite(ratio);
            if (valid[f])
                ++n_valid;
        }
        if (n_valid > 0) {
            j = 0;
            for (f = 0; f < n_feat; ++f) {
                if (valid[f]) {
                    cv[j] = ratio_buf[f];
                    cd[j] = df[f];
                    cpos[j] = f;
                    ++j;
                }
            }
            for (j = 0; j < n_valid; ++j) {
                double p = qm_f_sf_scalar(cv[j], cd[j], d0_g);
                if (isfinite(p)) {
                    if (p < 0.0) p = 0.0;
                    if (p > 1.0) p = 1.0;
                    pc[j] = p;
                } else {
                    pc[j] = 1.0;
                }
            }
            qm_bh_adjust(n_valid, pc, qup);
            for (j = 0; j < n_valid; ++j) {
                if (isfinite(qup[j]) && qup[j] < outlier_fdr) {
                    double att = qup[j] / outlier_fdr;
                    if (att < 0.0) att = 0.0;
                    if (att > 1.0) att = 1.0;
                    d0_vec[cpos[j]] = d0_g * att;
                }
            }
        }
    }

    for (f = 0; f < n_feat; ++f) {
        if (ok_nonneg[f]) {
            double denom = fmax(d0_vec[f] + df[f], 1e-12);
            s2_post[f] = (d0_vec[f] * prior_sq[f] + df[f] * s2[f]) / denom;
        } else {
            s2_post[f] = prior_sq[f];
        }
    }
    *d0_global_out = d0_g;

    free(dbuf);
    free(ibuf);
    return 0;
}

/* ------------------------------------------------------------------ */
/* Between-cluster df-centered Winsorized log-trend                    */
/* (glmm_eb.py::_fit_between_log_trend)                                */
/* ------------------------------------------------------------------ */

/*
 * Returns 1 and fills trend_out (n_feat,) on success; returns 0 when the
 * Python reference returns None (< 20 eligible features, degenerate
 * denominator, or singular 2x2 system).
 */
static int qm_fit_between_log_trend(int n_feat, const double *msb,
                                     const double *nu_b,
                                     const double *sig2_post,
                                     const double *m_B, double *trend_out)
{
    int f, i, n_ok = 0;
    int *ok = NULL;
    double *dbuf = NULL;
    double *ly, *lyw, *lyc, *lx1, *lx1c, *lx2, *lx2c, *lx1_all, *lx2_all;
    double *ssort;
    int rc = 0;

    if (n_feat <= 0)
        return 0;
    ok = (int *)malloc((size_t)n_feat * sizeof(int));
    dbuf = (double *)malloc(((size_t)11 * n_feat + 64) * sizeof(double));
    if (!ok || !dbuf) {
        free(ok);
        free(dbuf);
        return 0;
    }
    ly = dbuf;
    lyw = ly + n_feat;
    lyc = lyw + n_feat;
    lx1 = lyc + n_feat;
    lx1c = lx1 + n_feat;
    lx2 = lx1c + n_feat;
    lx2c = lx2 + n_feat;
    lx1_all = lx2c + n_feat;
    lx2_all = lx1_all + n_feat;
    ssort = lx2_all + n_feat; /* 2*n_feat */

    for (f = 0; f < n_feat; ++f) {
        ok[f] = isfinite(msb[f]) && msb[f] > 0.0 &&
                isfinite(nu_b[f]) && nu_b[f] >= 1.0 &&
                isfinite(sig2_post[f]) && sig2_post[f] > 0.0 &&
                isfinite(m_B[f]) && m_B[f] > 0.0;
        if (ok[f])
            ++n_ok;
        lx1_all[f] = log(fmax(sig2_post[f], 1e-300));
        lx2_all[f] = log(fmax(m_B[f], 1e-12));
    }
    if (n_ok < 20)
        goto cleanup;

    i = 0;
    for (f = 0; f < n_feat; ++f) {
        if (ok[f]) {
            double hd = 0.5 * nu_b[f];
            ly[i] = log(msb[f]) - qm_digamma(hd) + log(hd);
            lx1[i] = lx1_all[f];
            lx2[i] = lx2_all[f];
            ++i;
        }
    }

    {
        double ql = qm_quantile(n_ok, ly, 0.05, ssort);
        double qh = qm_quantile(n_ok, ly, 0.90, ssort);
        double ly_mean, lx1_mean, lx2_mean;
        int use_m_term;

        for (i = 0; i < n_ok; ++i) {
            double v = ly[i];
            if (v < ql) v = ql;
            if (v > qh) v = qh;
            lyw[i] = v;
        }
        ly_mean = qm_mean(n_ok, lyw);
        for (i = 0; i < n_ok; ++i)
            lyc[i] = lyw[i] - ly_mean;

        lx1_mean = qm_mean(n_ok, lx1);
        for (i = 0; i < n_ok; ++i)
            lx1c[i] = lx1[i] - lx1_mean;

        use_m_term = qm_std_ddof0(n_ok, lx2) > 0.05;

        if (!use_m_term) {
            double denom = 0.0, num = 0.0, slope1;
            for (i = 0; i < n_ok; ++i) {
                denom += lx1c[i] * lx1c[i];
                num += lx1c[i] * lyc[i];
            }
            if (denom <= 1e-12)
                goto cleanup;
            slope1 = num / denom;
            if (slope1 < 0.0) slope1 = 0.0;
            if (slope1 > 1.5) slope1 = 1.5;
            for (f = 0; f < n_feat; ++f)
                trend_out[f] = ly_mean + slope1 * (lx1_all[f] - lx1_mean);
            rc = 1;
            goto cleanup;
        }

        lx2_mean = qm_mean(n_ok, lx2);
        for (i = 0; i < n_ok; ++i)
            lx2c[i] = lx2[i] - lx2_mean;

        {
            double a = 1e-8, b = 0.0, d = 1e-8, r0 = 0.0, r1 = 0.0;
            double det, beta0, beta1, slope1, slope2;
            for (i = 0; i < n_ok; ++i) {
                a += lx1c[i] * lx1c[i];
                b += lx1c[i] * lx2c[i];
                d += lx2c[i] * lx2c[i];
                r0 += lx1c[i] * lyc[i];
                r1 += lx2c[i] * lyc[i];
            }
            det = a * d - b * b;
            if (!(det > 0.0) || !isfinite(det))
                goto cleanup;
            beta0 = (r0 * d - b * r1) / det;
            beta1 = (a * r1 - b * r0) / det;
            slope1 = beta0;
            if (slope1 < 0.0) slope1 = 0.0;
            if (slope1 > 1.5) slope1 = 1.5;
            slope2 = beta1;
            if (slope2 < 0.0) slope2 = 0.0;
            if (slope2 > 1.0) slope2 = 1.0;
            for (f = 0; f < n_feat; ++f)
                trend_out[f] = ly_mean + slope1 * (lx1_all[f] - lx1_mean) +
                               slope2 * (lx2_all[f] - lx2_mean);
            rc = 1;
        }
    }

cleanup:
    free(ok);
    free(dbuf);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Per-thread workspace for the OpenMP gene/pair loops                 */
/* ------------------------------------------------------------------ */

typedef struct {
    int P, G;
    double *dbuf;
    int *ibuf;
    double *extra; /* caller-sized extension (pair path: x_orth/u_k/proj) */
    /* stage A */
    double *Gt, *Bs, *Ginv, *XZZX, *eig, *U, *proj, *Yqt, *ework;
    /* KR */
    double *A, *Phi, *mP1, *mP2, *Q11, *Q12, *Q22, *PhiM1, *PhiM2;
    double *Lam, *Aref, *Phiref, *U2, *eig2, *ework2, *tmp;
    double *v1, *v2, *v3, *phic;
    double *ivc, *w1, *w2, *w2m, *w3, *w3m, *w3m2, *wref;
    int *eiwork, *eiwork2;
} qm_ws;

static qm_ws *qm_ws_alloc(int P, int G, int extra)
{
    qm_ws *ws = (qm_ws *)calloc(1, sizeof(qm_ws));
    size_t n_dbl, n_int;
    double *d;
    int *ii;
    if (!ws)
        return NULL;
    ws->P = P;
    ws->G = G;
    if (extra < 0)
        extra = 0;
    /* stage A: Gt,Bs,Ginv,XZZX,U (5 P^2) + eig,proj,Yqt (3 P) + ework (2P^2+2P)
     * KR: A,Phi,mP1,mP2,Q11,Q12,Q22,PhiM1,PhiM2,Lam,Aref,Phiref,U2,tmp (14 P^2)
     *     + eig2,v1,v2,v3,phic (5 P) + ework2 (2P^2+2P)
     *     + ivc,w1,w2,w2m,w3,w3m,w3m2,wref (8 G) + extra */
    n_dbl = (size_t)23 * P * P + (size_t)12 * P + (size_t)8 * G +
            (size_t)extra + 64;
    n_int = (size_t)2 * P + 16;
    ws->dbuf = (double *)malloc(n_dbl * sizeof(double));
    ws->ibuf = (int *)malloc(n_int * sizeof(int));
    if (!ws->dbuf || !ws->ibuf) {
        free(ws->dbuf);
        free(ws->ibuf);
        free(ws);
        return NULL;
    }
    d = ws->dbuf;
    ii = ws->ibuf;
    ws->Gt = d; d += (size_t)P * P;
    ws->Bs = d; d += (size_t)P * P;
    ws->Ginv = d; d += (size_t)P * P;
    ws->XZZX = d; d += (size_t)P * P;
    ws->U = d; d += (size_t)P * P;
    ws->eig = d; d += P;
    ws->proj = d; d += P;
    ws->Yqt = d; d += P;
    ws->ework = d; d += 2 * (size_t)P * P + 2 * P;
    ws->A = d; d += (size_t)P * P;
    ws->Phi = d; d += (size_t)P * P;
    ws->mP1 = d; d += (size_t)P * P;
    ws->mP2 = d; d += (size_t)P * P;
    ws->Q11 = d; d += (size_t)P * P;
    ws->Q12 = d; d += (size_t)P * P;
    ws->Q22 = d; d += (size_t)P * P;
    ws->PhiM1 = d; d += (size_t)P * P;
    ws->PhiM2 = d; d += (size_t)P * P;
    ws->Lam = d; d += (size_t)P * P;
    ws->Aref = d; d += (size_t)P * P;
    ws->Phiref = d; d += (size_t)P * P;
    ws->U2 = d; d += (size_t)P * P;
    ws->tmp = d; d += (size_t)P * P;
    ws->eig2 = d; d += P;
    ws->v1 = d; d += P;
    ws->v2 = d; d += P;
    ws->v3 = d; d += P;
    ws->phic = d; d += P;
    ws->ework2 = d; d += 2 * (size_t)P * P + 2 * P;
    ws->ivc = d; d += G;
    ws->w1 = d; d += G;
    ws->w2 = d; d += G;
    ws->w2m = d; d += G;
    ws->w3 = d; d += G;
    ws->w3m = d; d += G;
    ws->w3m2 = d; d += G;
    ws->wref = d; d += G;
    ws->extra = d; d += extra;
    ws->eiwork = ii; ii += P;
    ws->eiwork2 = ii; ii += P;
    return ws;
}

static void qm_ws_free(qm_ws *ws)
{
    if (!ws)
        return;
    free(ws->dbuf);
    free(ws->ibuf);
    free(ws);
}

/* ------------------------------------------------------------------ */
/* Matrix helpers                                                      */
/* ------------------------------------------------------------------ */

/* out = base_scale * base + sum_g wg[g] * outer(Q_bar[g]) (upper triangle
 * accumulated, then mirrored — FP-exact by product commutativity).
 * base may be NULL when base_scale == 0. */
static void qm_gram_cluster(int P, int G, const double *Q_bar_f,
                            const double *wg, double base_scale,
                            const double *base, double *out)
{
    int p, q, g;
    for (p = 0; p < P; ++p) {
        for (q = p; q < P; ++q) {
            double s = 0.0;
            for (g = 0; g < G; ++g)
                s += wg[g] * Q_bar_f[g * P + p] * Q_bar_f[g * P + q];
            if (base != NULL)
                s = base_scale * base[p * P + q] + s;
            out[p * P + q] = s;
        }
    }
    for (p = 0; p < P; ++p)
        for (q = p + 1; q < P; ++q)
            out[q * P + p] = out[p * P + q];
}

/* C = A @ B (n x n row-major). */
static void qm_matmul(int n, const double *A, const double *B, double *C)
{
    int i, j, k;
    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) {
            double s = 0.0;
            for (k = 0; k < n; ++k)
                s += A[i * n + k] * B[k * n + j];
            C[i * n + j] = s;
        }
    }
}

/* x^T M x (n x n row-major). */
static double qm_quadratic(int n, const double *x, const double *M)
{
    double s = 0.0;
    int i, j;
    for (i = 0; i < n; ++i)
        for (j = 0; j < n; ++j)
            s += x[i] * M[i * n + j] * x[j];
    return s;
}

/* ------------------------------------------------------------------ */
/* Stage A — per-gene FWL-REML / Henderson-III components              */
/* ------------------------------------------------------------------ */

/* With 1 in col(Q), centre for REML. Restore the location for a level
 * contrast before handing the cluster means to the GLS stage. */
enum { QM_NO_CENTRE, QM_CENTRE, QM_RESTORE_LEVEL };
static int qm_centre_mode(int N, int P, const double *Q, const double *c_q)
{
    double b[QM_GLMM_EB_MAX_P] = {0}, error = 0, level = 0;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < P; ++j)
            b[j] += Q[i * P + j];
    for (int j = 0; j < P; ++j)
        level += b[j] * c_q[j];
    for (int i = 0; i < N; ++i) {
        double r = 1;
        for (int j = 0; j < P; ++j)
            r -= Q[i * P + j] * b[j];
        error += r * r;
    }
    if (error > 1e-22 * N)
        return QM_NO_CENTRE;
    return fabs(level) <= 1e-11 * sqrt(N) ? QM_CENTRE : QM_RESTORE_LEVEL;
}

static void qm_reml_one_gene(int N, int P, int G, const double *Y,
                             const double *Q, const int *cl_inv, int f, int centre,
                             qm_ws *ws, double *Q_bar_f, double *W_tot_f,
                             double *YtQt_f, double *Y_bar_f, double *m_fc_f,
                             int *has_cl_f, double *N_obs_out,
                             double *G_obs_out, double *nu_w_out,
                             double *nu_b_out, double *m_B_out,
                             double *msw_out, double *msb_out,
                             int *full_rank_out)
{
    const double *Yf = Y + (size_t)f * N;
    double *Gt = ws->Gt, *Bs = ws->Bs, *Ginv = ws->Ginv, *XZZX = ws->XZZX;
    double *eig = ws->eig, *U = ws->U, *proj = ws->proj, *Yqt = ws->Yqt;
    double *eig2 = ws->eig2, *U2 = ws->U2;
    int n, g, p, q, i;
    double N_obs = 0.0, G_obs = 0.0;
    double max_eg, tol_g, tol_w, sst_res, ssw, ssb, rank_w = 0.0;
    double yy_within = 0.0, ref = 0.0;
    int full_rank;

    for (g = 0; g < G; ++g) {
        m_fc_f[g] = 0.0;
        Y_bar_f[g] = 0.0;
        has_cl_f[g] = 0;
        for (p = 0; p < P; ++p)
            Q_bar_f[g * P + p] = 0.0;
    }
    for (p = 0; p < P * P; ++p)
        Gt[p] = 0.0;
    for (p = 0; p < P; ++p)
        Yqt[p] = 0.0;

    for (n = 0; n < N; ++n) {
        double y = Yf[n];
        if (!isfinite(y))
            continue;
        if (centre && !N_obs)
            ref = y;
        y -= ref;
        N_obs += 1.0;
        g = cl_inv[n];
        m_fc_f[g] += 1.0;
        Y_bar_f[g] += y;
        for (p = 0; p < P; ++p) {
            double qp = Q[n * P + p];
            Yqt[p] += y * qp;
            Q_bar_f[g * P + p] += qp;
            for (q = p; q < P; ++q)
                Gt[p * P + q] += qp * Q[n * P + q];
        }
    }
    for (p = 0; p < P; ++p)
        for (q = p + 1; q < P; ++q)
            Gt[q * P + p] = Gt[p * P + q];
    /* symmetrize G_tot (FP no-op on exactly symmetric input) */
    for (p = 0; p < P; ++p)
        for (q = p + 1; q < P; ++q) {
            double v = 0.5 * (Gt[p * P + q] + Gt[q * P + p]);
            Gt[p * P + q] = v;
            Gt[q * P + p] = v;
        }

    for (g = 0; g < G; ++g) {
        double m = m_fc_f[g];
        if (m > 0.5) {
            has_cl_f[g] = 1;
            G_obs += 1.0;
            for (p = 0; p < P; ++p)
                Q_bar_f[g * P + p] /= m;
            Y_bar_f[g] /= m;
        }
    }

    /* B_sum and W_tot = G_tot - B_sum */
    for (p = 0; p < P * P; ++p)
        Bs[p] = 0.0;
    for (g = 0; g < G; ++g) {
        double m = m_fc_f[g];
        if (m <= 0.0)
            continue;
        for (p = 0; p < P; ++p) {
            double w = m * Q_bar_f[g * P + p];
            for (q = p; q < P; ++q)
                Bs[p * P + q] += w * Q_bar_f[g * P + q];
        }
    }
    for (p = 0; p < P; ++p)
        for (q = p + 1; q < P; ++q)
            Bs[q * P + p] = Bs[p * P + q];
    for (p = 0; p < P * P; ++p)
        W_tot_f[p] = Gt[p] - Bs[p];
    for (p = 0; p < P; ++p)
        for (q = p + 1; q < P; ++q) {
            double v = 0.5 * (W_tot_f[p * P + q] + W_tot_f[q * P + p]);
            W_tot_f[p * P + q] = v;
            W_tot_f[q * P + p] = v;
        }

    /* YtQt = Yq_tot - sum_g m_fc*Y_bar*Q_bar */
    for (p = 0; p < P; ++p) {
        double s = 0.0;
        for (g = 0; g < G; ++g)
            s += m_fc_f[g] * Y_bar_f[g] * Q_bar_f[g * P + p];
        YtQt_f[p] = Yqt[p] - s;
    }

    for (n = 0; n < N; ++n) {
        double y = Yf[n];
        if (!isfinite(y))
            continue;
        g = cl_inv[n];
        {
            double d = (y - ref) - Y_bar_f[g];
            yy_within += d * d;
        }
    }

    /* eigh(G_tot): rank, sst_res */
    qm_eigh(P, Gt, eig, U, ws->ework, ws->eiwork);
    max_eg = fmax(eig[P - 1], 1e-30);
    tol_g = (double)(N > P ? N : P) * QM_EPS * 64.0 * max_eg;
    full_rank = (eig[0] > tol_g) && (N_obs >= (double)(P + 4)) &&
                (G_obs >= 2.0);
    /* On a partial row the observed Q is no longer orthonormal.
     * Project using (Q_obs' Q_obs)^+ and sum explicit squared residuals. */
    for (i = 0; i < P; ++i) {
        double pr = 0.0;
        for (p = 0; p < P; ++p)
            pr += U[p * P + i] * Yqt[p];
        proj[i] = eig[i] > tol_g ? pr / eig[i] : 0.0;
    }
    for (p = 0; p < P; ++p) {
        Yqt[p] = 0;
        for (i = 0; i < P; ++i)
            Yqt[p] += U[p * P + i] * proj[i];
    }
    sst_res = 0;
    for (n = 0; n < N; ++n) {
        if (!isfinite(Yf[n]))
            continue;
        double r = Yf[n] - ref;
        for (p = 0; p < P; ++p)
            r -= Q[n * P + p] * Yqt[p];
        sst_res += r * r;
    }

    /* eigh(W_tot): rank_w, ssw, ssb (tol_w uses max_eg from G_tot) */
    qm_eigh(P, W_tot_f, eig2, U2, ws->ework2, ws->eiwork2);
    tol_w = (double)(N > P ? N : P) * QM_EPS * 64.0 * max_eg;
    {
        double explained_w = 0.0;
        for (i = 0; i < P; ++i) {
            double pr = 0.0;
            for (p = 0; p < P; ++p)
                pr += U2[p * P + i] * YtQt_f[p];
            if (eig2[i] > tol_w) {
                double iv = 1.0 / fmax(eig2[i], 1e-300);
                explained_w += pr * pr * iv;
                rank_w += 1.0;
            }
        }
        ssw = yy_within - explained_w;
        if (ssw < 0.0)
            ssw = 0.0;
        ssb = sst_res - ssw;
        if (ssb < 0.0)
            ssb = 0.0;
    }
    *nu_w_out = N_obs - G_obs - rank_w;
    *nu_b_out = G_obs + rank_w - (double)P;

    /* Henderson Method III effective cluster size m_B */
    for (p = 0; p < P * P; ++p)
        XZZX[p] = 0.0;
    for (g = 0; g < G; ++g) {
        double m2 = m_fc_f[g] * m_fc_f[g];
        if (m2 == 0.0)
            continue;
        for (p = 0; p < P; ++p) {
            double w = m2 * Q_bar_f[g * P + p];
            for (q = p; q < P; ++q)
                XZZX[p * P + q] += w * Q_bar_f[g * P + q];
        }
    }
    for (p = 0; p < P; ++p)
        for (q = p + 1; q < P; ++q)
            XZZX[q * P + p] = XZZX[p * P + q];
    for (p = 0; p < P; ++p) {
        for (q = 0; q < P; ++q) {
            double s = 0.0;
            for (i = 0; i < P; ++i) {
                if (eig[i] > tol_g) {
                    double iv = 1.0 / fmax(eig[i], 1e-300);
                    s += U[p * P + i] * iv * U[q * P + i];
                }
            }
            Ginv[p * P + q] = s;
        }
    }
    {
        double tr_xzzx = 0.0;
        for (p = 0; p < P; ++p)
            for (q = 0; q < P; ++q)
                tr_xzzx += Ginv[p * P + q] * XZZX[q * P + p];
        if (*nu_b_out >= 1.0) {
            double v = (N_obs - tr_xzzx) / fmax(*nu_b_out, 1.0);
            *m_B_out = fmax(1e-12, v);
        } else {
            *m_B_out = fmax(1e-12, N_obs / fmax(G_obs, 1.0));
        }
    }

    if (full_rank && *nu_w_out >= 1.0)
        *msw_out = ssw / fmax(*nu_w_out, 1.0);
    else
        *msw_out = NAN;
    if (full_rank && *nu_b_out >= 1.0)
        *msb_out = ssb / fmax(*nu_b_out, 1.0);
    else
        *msb_out = NAN;
    *full_rank_out = full_rank ? 1 : 0;
    if (centre == QM_RESTORE_LEVEL)
        for (g = 0; g < G; ++g)
            if (has_cl_f[g])
                Y_bar_f[g] += ref;
    *N_obs_out = N_obs;
    *G_obs_out = G_obs;
}

/* ------------------------------------------------------------------ */
/* Kenward-Roger + Satterthwaite, pass 1 (w_ref-independent part)      */
/* ------------------------------------------------------------------ */

/* Returns 1 when the gene passes the SPD check, 0 when dropped. */
static int qm_kr_pass1(qm_ws *ws, int P, int G, const double *c_q,
                       double d0_b_global, const double *Q_bar_f,
                       const double *W_tot_f, const double *YtQt_f,
                       const double *Y_bar_f, const double *m_fc_f,
                       const int *has_cl_f, double N_obs, double G_obs,
                       double nu_b, double m_B, double sig2, double tau2,
                       double vb_eff, double d0w, double d0b, double scale,
                       double *delta_store, double *se_store,
                       double *vkr_store, double *varv_store,
                       int *unident_store)
{
    double *A = ws->A, *Phi = ws->Phi, *mP1 = ws->mP1, *mP2 = ws->mP2;
    double *Q11 = ws->Q11, *Q12 = ws->Q12, *Q22 = ws->Q22;
    double *PhiM1 = ws->PhiM1, *PhiM2 = ws->PhiM2, *Lam = ws->Lam;
    double *eig = ws->eig, *U = ws->U, *tmp = ws->tmp;
    double *v1 = ws->v1, *v2 = ws->v2, *phic = ws->phic;
    double *ivc = ws->ivc, *w1 = ws->w1, *w2 = ws->w2, *w2m = ws->w2m;
    double *w3 = ws->w3, *w3m = ws->w3m, *w3m2 = ws->w3m2;
    int g, p, q, i;
    double is2, max_ea;
    double tr_V2, tr_V2ZZ, tr_VZZ2, I11, I12, I22, pw, pb;
    double J11, J12, J22, det, scale_j, W11, W12, W22;
    double g1, g2, v_wald, kr_add, v_kr, var_v;
    int unident;

    is2 = 1.0 / fmax(sig2, 1e-300);
    for (g = 0; g < G; ++g) {
        double vc = sig2 + tau2 * m_fc_f[g];
        double iv = has_cl_f[g] ? 1.0 / fmax(vc, 1e-300) : 0.0;
        ivc[g] = iv;
        w1[g] = iv * m_fc_f[g];
        w2[g] = iv * iv * m_fc_f[g];
        w2m[g] = w2[g] * m_fc_f[g];
        w3[g] = iv * iv * iv * m_fc_f[g];
        w3m[g] = w3[g] * m_fc_f[g];
        w3m2[g] = w3m[g] * m_fc_f[g];
    }

    /* A = is2*W_tot + sum_g w1*outer(Q_bar) */
    qm_gram_cluster(P, G, Q_bar_f, w1, is2, W_tot_f, A);
    for (p = 0; p < P; ++p)
        for (q = p + 1; q < P; ++q) {
            double v = 0.5 * (A[p * P + q] + A[q * P + p]);
            A[p * P + q] = v;
            A[q * P + p] = v;
        }

    /* rhs = is2*YtQt + sum_g w1*Y_bar*Q_bar */
    for (p = 0; p < P; ++p) {
        double s = 0.0;
        for (g = 0; g < G; ++g)
            s += w1[g] * Y_bar_f[g] * Q_bar_f[g * P + p];
        v1[p] = is2 * YtQt_f[p] + s;
    }

    qm_eigh(P, A, eig, U, ws->ework, ws->eiwork);
    max_ea = fmax(eig[P - 1], 1e-30);
    if (!(eig[0] > 1e-13 * max_ea))
        return 0;

    /* Phi = U diag(1/eig) U^T */
    for (p = 0; p < P; ++p) {
        for (q = 0; q < P; ++q) {
            double s = 0.0;
            for (i = 0; i < P; ++i)
                s += U[p * P + i] * (1.0 / eig[i]) * U[q * P + i];
            Phi[p * P + q] = s;
        }
    }
    /* gamma = Phi @ rhs */
    for (p = 0; p < P; ++p) {
        double s = 0.0;
        for (q = 0; q < P; ++q)
            s += Phi[p * P + q] * v1[q];
        v2[p] = s;
    }
    {
        double d = 0.0;
        for (p = 0; p < P; ++p)
            d += v2[p] * c_q[p];
        *delta_store = scale * d;
    }
    /* phic = Phi @ c_q ; v_wald = phic . c_q */
    for (p = 0; p < P; ++p) {
        double s = 0.0;
        for (q = 0; q < P; ++q)
            s += Phi[p * P + q] * c_q[q];
        phic[p] = s;
    }
    {
        double vw = 0.0;
        for (p = 0; p < P; ++p)
            vw += phic[p] * c_q[p];
        v_wald = vw;
    }

    qm_gram_cluster(P, G, Q_bar_f, w2, is2 * is2, W_tot_f, mP1);
    qm_gram_cluster(P, G, Q_bar_f, w2m, 0.0, NULL, mP2);
    qm_gram_cluster(P, G, Q_bar_f, w3, pow(is2, 3.0), W_tot_f, Q11);
    qm_gram_cluster(P, G, Q_bar_f, w3m, 0.0, NULL, Q12);
    qm_gram_cluster(P, G, Q_bar_f, w3m2, 0.0, NULL, Q22);

    qm_matmul(P, Phi, mP1, PhiM1);
    qm_matmul(P, Phi, mP2, PhiM2);

    {
        double s_ivc2 = 0.0, s_w2 = 0.0, s_w2m = 0.0;
        double t11 = 0.0, t12 = 0.0, t22 = 0.0;
        double m11 = 0.0, m12 = 0.0, m22 = 0.0;
        for (g = 0; g < G; ++g) {
            s_ivc2 += ivc[g] * ivc[g];
            s_w2 += w2[g];
            s_w2m += w2m[g];
        }
        tr_V2 = (N_obs - G_obs) * (is2 * is2) + s_ivc2;
        tr_V2ZZ = s_w2;
        tr_VZZ2 = s_w2m;
        for (p = 0; p < P; ++p) {
            for (q = 0; q < P; ++q) {
                t11 += Phi[p * P + q] * Q11[q * P + p];
                t12 += Phi[p * P + q] * Q12[q * P + p];
                t22 += Phi[p * P + q] * Q22[q * P + p];
                m11 += PhiM1[p * P + q] * PhiM1[q * P + p];
                m12 += PhiM1[p * P + q] * PhiM2[q * P + p];
                m22 += PhiM2[p * P + q] * PhiM2[q * P + p];
            }
        }
        I11 = 0.5 * (tr_V2 - 2.0 * t11 + m11);
        I12 = 0.5 * (tr_V2ZZ - 2.0 * t12 + m12);
        I22 = 0.5 * (tr_VZZ2 - 2.0 * t22 + m22);
    }

    pw = 0.5 * d0w / fmax(sig2 * sig2, 1e-300);
    pb = 0.5 * d0b / fmax(vb_eff * vb_eff, 1e-300);
    J11 = fmax(I11, 0.0) + pw + pb;
    J12 = I12 + pb * m_B;
    J22 = fmax(I22, 0.0) + pb * (m_B * m_B);

    det = J11 * J22 - J12 * J12;
    scale_j = fmax(J11 * J22, 1e-300);
    if (det > 1e-12 * scale_j) {
        W11 = J22 / det;
        W12 = -J12 / det;
        W22 = J11 / det;
    } else {
        W11 = (J11 > 0.0) ? 1.0 / fmax(J11, 1e-300) : 0.0;
        W12 = 0.0;
        W22 = 0.0;
    }

    g1 = qm_quadratic(P, phic, mP1);
    g2 = qm_quadratic(P, phic, mP2);
    unident = (nu_b < 1.0) && (d0_b_global <= 0.0) &&
              (g2 > 1e-10 * fmax(g1, 1e-30));

    /* Lam = W11*(Q11 - mP1@PhiM1) + W12*(2*Q12 - mP1@PhiM2 - (mP1@PhiM2)^T)
     *      + W22*(Q22 - mP2@PhiM2) */
    qm_matmul(P, mP1, PhiM1, tmp);
    for (p = 0; p < P * P; ++p)
        Lam[p] = W11 * (Q11[p] - tmp[p]);
    qm_matmul(P, mP1, PhiM2, tmp);
    for (p = 0; p < P; ++p) {
        for (q = 0; q < P; ++q) {
            double t2 = 2.0 * Q12[p * P + q] - tmp[p * P + q] -
                        tmp[q * P + p];
            Lam[p * P + q] += W12 * t2;
        }
    }
    qm_matmul(P, mP2, PhiM2, tmp);
    for (p = 0; p < P * P; ++p)
        Lam[p] += W22 * (Q22[p] - tmp[p]);

    kr_add = 2.0 * qm_quadratic(P, phic, Lam);
    v_kr = v_wald + fmax(0.0, kr_add);
    *se_store = scale * sqrt(fmax(v_kr, 1e-300));

    var_v = W11 * g1 * g1 + 2.0 * W12 * g1 * g2 + W22 * g2 * g2;

    *vkr_store = v_kr;
    *varv_store = var_v;
    *unident_store = unident ? 1 : 0;
    return 1;
}

/* ------------------------------------------------------------------ */
/* Kenward-Roger + Satterthwaite, pass 2 (df / t / p)                  */
/* ------------------------------------------------------------------ */

static void qm_kr_pass2(qm_ws *ws, int P, int G, const double *c_q,
                        int use_hascl_for_wref, const double *Q_bar_f,
                        const double *W_tot_f, const double *m_fc_f,
                        const int *has_cl_f, double nu_w, double nu_b,
                        double d0w, double d0b, double v_kr, double var_v,
                        double delta, double se, int unident,
                        double *df_out, double *t_out, double *p_out,
                        int *good_out)
{
    double *Aref = ws->Aref, *Phiref = ws->Phiref, *eig2 = ws->eig2;
    double *U2 = ws->U2, *wref = ws->wref, *v1 = ws->v1;
    int g, p, q, i;
    double max_er, f_w, df_w_cap, df_b_cap, ident_df_cap, df_k, t_k, p_k;
    int good;

    for (g = 0; g < G; ++g) {
        double m = m_fc_f[g];
        int present = use_hascl_for_wref ? has_cl_f[g] : (m > 0.5);
        wref[g] = present ? m / (1.0 + m) : 0.0;
    }

    qm_gram_cluster(P, G, Q_bar_f, wref, 1.0, W_tot_f, Aref);
    for (p = 0; p < P; ++p)
        for (q = p + 1; q < P; ++q) {
            double v = 0.5 * (Aref[p * P + q] + Aref[q * P + p]);
            Aref[p * P + q] = v;
            Aref[q * P + p] = v;
        }

    qm_eigh(P, Aref, eig2, U2, ws->ework2, ws->eiwork2);
    max_er = fmax(eig2[P - 1], 1e-30);
    /* Phi_ref = U2 diag(inv_r) U2^T */
    for (p = 0; p < P; ++p) {
        for (q = 0; q < P; ++q) {
            double s = 0.0;
            for (i = 0; i < P; ++i) {
                if (eig2[i] > 1e-13 * max_er) {
                    double iv = 1.0 / fmax(eig2[i], 1e-300);
                    s += U2[p * P + i] * iv * U2[q * P + i];
                }
            }
            Phiref[p * P + q] = s;
        }
    }
    /* pr_c = Phi_ref @ c_q (in v1) */
    for (p = 0; p < P; ++p) {
        double s = 0.0;
        for (q = 0; q < P; ++q)
            s += Phiref[p * P + q] * c_q[q];
        v1[p] = s;
    }
    {
        double num_w = qm_quadratic(P, v1, W_tot_f);
        double den_r = 0.0;
        if (num_w < 0.0)
            num_w = 0.0;
        for (p = 0; p < P; ++p)
            den_r += v1[p] * c_q[p];
        den_r = fmax(den_r, 1e-300);
        f_w = num_w / den_r;
        if (f_w < 0.0) f_w = 0.0;
        if (f_w > 1.0) f_w = 1.0;
    }
    df_w_cap = fmax(1.0, fmax(nu_w, 0.0) + d0w);
    df_b_cap = fmax(1.0, fmax(nu_b, 0.0) + d0b);
    ident_df_cap = f_w * df_w_cap + (1.0 - f_w) * df_b_cap;
    df_k = 2.0 * (v_kr * v_kr) / fmax(var_v, 1e-300);
    if (df_k < 1.0)
        df_k = 1.0;
    if (df_k > ident_df_cap)
        df_k = ident_df_cap;
    t_k = delta / fmax(se, 1e-300);
    p_k = qm_t_sf_two_sided(t_k, df_k);

    good = (!unident) && isfinite(delta) && isfinite(se) && (se > 0.0) &&
           isfinite(df_k) && (df_k >= 1.0) && isfinite(p_k);
    if (good) {
        *df_out = df_k;
        *t_out = t_k;
        *p_out = p_k;
        *good_out = 1;
    } else {
        *good_out = 0;
    }
}

/* ------------------------------------------------------------------ */
/* Pair-wise Multiome E2G                                              */
/* ------------------------------------------------------------------ */

/*
 * Build the shared orthonormal covariate basis Qw (U x C0, column-major:
 * Qw[u + j*U]) from W_cov via column-equilibrated one-sided Jacobi SVD of
 * [1, W_cov], keeping left singular vectors with s > tol_s (matching
 * run_glmm_pair_eb's numpy SVD rank decision), then MGS
 * re-orthonormalization (matching the reference QR step).
 * Returns 0 on success (with *C0_out set), -99 on failure.
 * When C_cov == 0 (W_cov == NULL) the basis is the normalized intercept.
 * Qw must hold U * (C_cov + 1) doubles.
 */
static int qm_build_qw(int U, int C_cov, const double *W_cov,
                       double *Qw, int *C0_out)
{
    int C1 = C_cov + 1;
    int C1k = 0, j, u, i, sweep;
    int *keep = NULL, *order = NULL;
    double *norms = NULL, *dbuf = NULL;
    double *B, *svals, *svals_sorted, *v;
    int rc = QM_GLMM_EB_ERR_INTERNAL;

    if (U <= 0 || C1 <= 0)
        return QM_GLMM_EB_ERR_INTERNAL;
    keep = (int *)malloc((size_t)C1 * sizeof(int));
    order = (int *)malloc((size_t)C1 * sizeof(int));
    norms = (double *)malloc((size_t)C1 * sizeof(double));
    if (!keep || !order || !norms)
        goto cleanup;

    /* column norms of W_raw = [1, W_cov] */
    for (j = 0; j < C1; ++j) {
        double s = 0.0;
        for (u = 0; u < U; ++u) {
            double x = (j == 0) ? 1.0 : W_cov[u * C_cov + (j - 1)];
            s += x * x;
        }
        norms[j] = sqrt(s);
    }
    for (j = 0; j < C1; ++j) {
        keep[j] = norms[j] > 0.0;
        if (keep[j])
            ++C1k;
    }
    if (C1k == 0)
        goto cleanup;

    dbuf = (double *)malloc(((size_t)U * C1k + (size_t)3 * C1k + U + 16) *
                            sizeof(double));
    if (!dbuf)
        goto cleanup;
    B = dbuf;                     /* U*C1k column-major work matrix */
    svals = B + (size_t)U * C1k;  /* C1k */
    svals_sorted = svals + C1k;   /* C1k */
    v = svals_sorted + C1k;       /* U */

    /* W_eq into B (column-major), equilibrated */
    {
        int c = 0;
        for (j = 0; j < C1; ++j) {
            if (!keep[j])
                continue;
            for (u = 0; u < U; ++u) {
                double x = (j == 0) ? 1.0 : W_cov[u * C_cov + (j - 1)];
                B[u + (size_t)c * U] = x / norms[j];
            }
            ++c;
        }
    }

    /* one-sided Jacobi SVD: orthogonalize the columns of B */
    for (sweep = 0; sweep < 60; ++sweep) {
        int rotated = 0;
        for (i = 0; i < C1k - 1; ++i) {
            for (j = i + 1; j < C1k; ++j) {
                double alpha = 0.0, beta = 0.0, gamma = 0.0;
                double zeta, t, c, s;
                for (u = 0; u < U; ++u) {
                    double bi = B[u + (size_t)i * U];
                    double bj = B[u + (size_t)j * U];
                    alpha += bi * bi;
                    beta += bj * bj;
                    gamma += bi * bj;
                }
                if (gamma == 0.0)
                    continue;
                if (fabs(gamma) <= QM_EPS * sqrt(alpha * beta))
                    continue;
                zeta = (beta - alpha) / (2.0 * gamma);
                t = 1.0 / (fabs(zeta) + sqrt(1.0 + zeta * zeta));
                if (zeta < 0.0)
                    t = -t;
                c = 1.0 / sqrt(1.0 + t * t);
                s = c * t;
                for (u = 0; u < U; ++u) {
                    double bi = B[u + (size_t)i * U];
                    double bj = B[u + (size_t)j * U];
                    B[u + (size_t)i * U] = c * bi - s * bj;
                    B[u + (size_t)j * U] = s * bi + c * bj;
                }
                rotated = 1;
            }
        }
        if (!rotated)
            break;
    }

    /* singular values = column norms; sort descending */
    for (j = 0; j < C1k; ++j) {
        double s = 0.0;
        for (u = 0; u < U; ++u) {
            double b = B[u + (size_t)j * U];
            s += b * b;
        }
        svals[j] = sqrt(s);
        order[j] = j;
    }
    for (i = 1; i < C1k; ++i) {
        int key = order[i];
        double kv = svals[key];
        j = i - 1;
        while (j >= 0 && svals[order[j]] < kv) {
            order[j + 1] = order[j];
            --j;
        }
        order[j + 1] = key;
    }
    for (i = 0; i < C1k; ++i)
        svals_sorted[i] = svals[order[i]];

    {
        double s_max = svals_sorted[0];
        double tol_s = (double)(U > C1k ? U : C1k) * QM_EPS * 64.0 *
                       fmax(s_max, 1.0);
        int C0 = 0;
        for (i = 0; i < C1k; ++i) {
            if (svals_sorted[i] > tol_s)
                ++C0;
        }
        if (C0 == 0)
            goto cleanup;
        /* MGS re-orthonormalization of the kept columns (descending s) */
        for (j = 0; j < C0; ++j) {
            int src = order[j];
            double sj = svals[src];
            int pass;
            for (u = 0; u < U; ++u)
                v[u] = B[u + (size_t)src * U] / sj;
            for (pass = 0; pass < 2; ++pass) {
                for (i = 0; i < j; ++i) {
                    double d = 0.0;
                    for (u = 0; u < U; ++u)
                        d += v[u] * Qw[u + (size_t)i * U];
                    for (u = 0; u < U; ++u)
                        v[u] -= d * Qw[u + (size_t)i * U];
                }
            }
            {
                double nrm = 0.0;
                for (u = 0; u < U; ++u)
                    nrm += v[u] * v[u];
                nrm = sqrt(nrm);
                if (!(nrm > 0.0))
                    goto cleanup;
                for (u = 0; u < U; ++u)
                    Qw[u + (size_t)j * U] = v[u] / nrm;
            }
        }
        *C0_out = C0;
        rc = 0;
    }

cleanup:
    free(keep);
    free(order);
    free(norms);
    free(dbuf);
    return rc;
}

/*
 * Per-pair stage A: design construction + FWL-REML / Henderson-III
 * components for pair k.  ws->extra must hold 2*U + C0 doubles, partitioned
 * as x_orth (U), u_k (U), proj (C0).
 */
static void qm_pair_one_gene(int U, int P, int G, int C0, const double *Y,
                             const double *Xp, const int *cl_inv, int k,
                             const double *Qw, const double *Qw_bar,
                             const double *m_c, qm_ws *ws,
                             double *Q_bar_k, double *W_tot_k,
                             double *YtQt_k, double *Y_bar_k,
                             double *nu_w_out, double *nu_b_out,
                             double *m_B_out, double *msw_out,
                             double *msb_out, int *valid_x_out,
                             double *scale_out)
{
    const double *Yk = Y + (size_t)k * U;
    const double *Xk = Xp + (size_t)k * U;
    double *x_orth = ws->extra;             /* U */
    double *u_k = ws->extra + U;            /* U */
    double *proj = ws->extra + 2 * (size_t)U; /* C0 */
    double *u_bar = ws->wref;               /* G */
    double *Yqt = ws->Yqt;                  /* P */
    double *Bs = ws->Bs;                    /* P*P (B_sum) */
    double *eig = ws->eig, *Um = ws->U;
    double *projw = ws->proj;               /* P */
    int u, g, p, q, i;
    double x_norm = 0.0, xp_norm = 0.0;
    double yy_within = 0.0, ref = Yk[0]; /* Qw always includes 1 */
    double sst_res, ssw, ssb, rank_w = 0.0;
    double tol_w, tr_xzzx = 0.0;
    int valid_x;
    double den;

    /* proj_x_w = Xk @ Qw ; x_orth = Xk - proj @ Qw^T */
    for (p = 0; p < C0; ++p) {
        double s = 0.0;
        for (u = 0; u < U; ++u)
            s += Xk[u] * Qw[u + (size_t)p * U];
        proj[p] = s;
    }
    for (u = 0; u < U; ++u) {
        double xo = Xk[u];
        for (p = 0; p < C0; ++p)
            xo -= proj[p] * Qw[u + (size_t)p * U];
        x_orth[u] = xo;
        x_norm += xo * xo;
        xp_norm += Xk[u] * Xk[u];
    }
    x_norm = sqrt(x_norm);
    xp_norm = sqrt(xp_norm);
    valid_x = (xp_norm > 0.0) && (x_norm > 1e-10 * xp_norm);
    den = valid_x ? x_norm : 1.0;
    *scale_out = 1.0 / den;
    for (u = 0; u < U; ++u)
        u_k[u] = x_orth[u] / den;

    /* u_bar[g] = cluster mean of u_k */
    for (g = 0; g < G; ++g)
        u_bar[g] = 0.0;
    for (u = 0; u < U; ++u)
        u_bar[cl_inv[u]] += u_k[u];
    for (g = 0; g < G; ++g)
        u_bar[g] /= m_c[g];

    /* Q_bar_k (G x P row-major): cols < C0 from Qw_bar, col C0 = u_bar */
    for (g = 0; g < G; ++g) {
        for (p = 0; p < C0; ++p)
            Q_bar_k[g * P + p] = Qw_bar[g * C0 + p];
        Q_bar_k[g * P + C0] = u_bar[g];
    }

    /* B_sum = sum_g m_c[g] * outer(Q_bar_k[g]) ; W_tot = I - B_sum */
    for (p = 0; p < P * P; ++p)
        Bs[p] = 0.0;
    for (g = 0; g < G; ++g) {
        double m = m_c[g];
        for (p = 0; p < P; ++p) {
            double w = m * Q_bar_k[g * P + p];
            for (q = p; q < P; ++q)
                Bs[p * P + q] += w * Q_bar_k[g * P + q];
        }
    }
    for (p = 0; p < P; ++p)
        for (q = p + 1; q < P; ++q)
            Bs[q * P + p] = Bs[p * P + q];
    for (p = 0; p < P; ++p) {
        for (q = 0; q < P; ++q) {
            double b = (p == q) ? 1.0 : 0.0;
            W_tot_k[p * P + q] = b - Bs[p * P + q];
        }
    }
    for (p = 0; p < P; ++p)
        for (q = p + 1; q < P; ++q) {
            double v = 0.5 * (W_tot_k[p * P + q] + W_tot_k[q * P + p]);
            W_tot_k[p * P + q] = v;
            W_tot_k[q * P + p] = v;
        }

    /* Y_bar_k, Yq_tot, YtQt */
    for (g = 0; g < G; ++g)
        Y_bar_k[g] = 0.0;
    for (u = 0; u < U; ++u)
        Y_bar_k[cl_inv[u]] += Yk[u] - ref;
    for (g = 0; g < G; ++g)
        Y_bar_k[g] /= m_c[g];

    for (p = 0; p < C0; ++p) {
        double s = 0.0;
        for (u = 0; u < U; ++u)
            s += (Yk[u] - ref) * Qw[u + (size_t)p * U];
        Yqt[p] = s;
    }
    {
        double s = 0.0;
        for (u = 0; u < U; ++u)
            s += (Yk[u] - ref) * u_k[u];
        Yqt[C0] = s;
    }
    for (p = 0; p < P; ++p) {
        double s = 0.0;
        for (g = 0; g < G; ++g)
            s += m_c[g] * Y_bar_k[g] * Q_bar_k[g * P + p];
        YtQt_k[p] = Yqt[p] - s;
    }

    sst_res = 0;
    for (u = 0; u < U; ++u) {
        double y = Yk[u] - ref;
        double d = y - Y_bar_k[cl_inv[u]];
        double r = y - Yqt[C0] * u_k[u];
        for (p = 0; p < C0; ++p)
            r -= Yqt[p] * Qw[u + (size_t)p * U];
        sst_res += r * r;
        yy_within += d * d;
    }

    /* eigh(W_tot): tol_w is a plain scalar in the pair path */
    qm_eigh(P, W_tot_k, eig, Um, ws->ework, ws->eiwork);
    tol_w = (double)(U > P ? U : P) * QM_EPS * 64.0;
    {
        double explained_w = 0.0;
        for (i = 0; i < P; ++i) {
            double pr = 0.0;
            for (p = 0; p < P; ++p)
                pr += Um[p * P + i] * YtQt_k[p];
            projw[i] = pr;
            if (eig[i] > tol_w) {
                double iv = 1.0 / fmax(eig[i], 1e-300);
                explained_w += pr * pr * iv;
                rank_w += 1.0;
            }
        }
        ssw = yy_within - explained_w;
        if (ssw < 0.0)
            ssw = 0.0;
        ssb = sst_res - ssw;
        if (ssb < 0.0)
            ssb = 0.0;
    }
    *nu_w_out = (double)(U - G) - rank_w;
    *nu_b_out = (double)(G - P) + rank_w;

    /* Henderson m_B (G_tot = I): tr_xzzx = sum_g m_c^2 * ||Q_bar_k[g]||^2 */
    for (g = 0; g < G; ++g) {
        double inner = 0.0;
        for (p = 0; p < P; ++p) {
            double qb = Q_bar_k[g * P + p];
            inner += qb * qb;
        }
        tr_xzzx += (m_c[g] * m_c[g]) * inner;
    }
    if (*nu_b_out >= 1.0)
        *m_B_out = fmax(1e-12, ((double)U - tr_xzzx) /
                               fmax(*nu_b_out, 1.0));
    else
        *m_B_out = (double)U / (double)G;

    if (valid_x && *nu_w_out >= 1.0)
        *msw_out = ssw / fmax(*nu_w_out, 1.0);
    else
        *msw_out = NAN;
    if (valid_x && *nu_b_out >= 1.0)
        *msb_out = ssb / fmax(*nu_b_out, 1.0);
    else
        *msb_out = NAN;
    *valid_x_out = valid_x ? 1 : 0;
}

/* ------------------------------------------------------------------ */
/* Exported entry points                                               */
/* ------------------------------------------------------------------ */

int qm_glmm_eb_reml_batch_c(int F, int N, int P, int G, const double *Y,
                            const double *X, const double *contrast,
                            const int *cl_inv, double *c_q_out,
                            double *scale_out, double *Q_bar, double *W_tot,
                            double *YtQt, double *Y_bar, double *m_fc,
                            int *has_cl, double *N_obs, double *G_obs,
                            double *nu_w, double *nu_b, double *m_B,
                            double *msw, double *msb, int *full_rank)
{
    double *Q = NULL, *work = NULL;
    qm_ws **all = NULL;
    int nthreads = 1, t, f, rc, alloc_fail = 0;

    if (F <= 0 || N <= 0 || P <= 0 || P > QM_GLMM_EB_MAX_P || G <= 0)
        return QM_GLMM_EB_ERR_INTERNAL;
    if (P > N)
        return QM_GLMM_EB_ERR_RANK_DEFICIENT;
    for (int i = 0; i < N; ++i)
        if (!cl_inv || cl_inv[i] < 0 || cl_inv[i] >= G)
            return QM_GLMM_EB_ERR_CLUSTER_INDEX;
    Q = (double *)malloc((size_t)N * P * sizeof(double));
    work = (double *)malloc(((size_t)2 * N * P + (size_t)P * P +
                             (size_t)4 * P) * sizeof(double));
    if (!Q || !work) {
        free(Q);
        free(work);
        return QM_GLMM_EB_ERR_INTERNAL;
    }
    rc = qm_orthonormalize_design(N, P, X, contrast, Q, c_q_out, scale_out,
                                  work);
    free(work);
    if (rc != 0) {
        free(Q);
        return rc;
    }

    int centre = qm_centre_mode(N, P, Q, c_q_out);
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
#endif
    if (nthreads < 1)
        nthreads = 1;
    all = (qm_ws **)calloc((size_t)nthreads, sizeof(qm_ws *));
    if (!all) {
        free(Q);
        return QM_GLMM_EB_ERR_INTERNAL;
    }
    for (t = 0; t < nthreads; ++t) {
        all[t] = qm_ws_alloc(P, G, 0);
        if (!all[t])
            alloc_fail = 1;
    }
    if (alloc_fail) {
        for (t = 0; t < nthreads; ++t)
            qm_ws_free(all[t]);
        free(all);
        free(Q);
        return QM_GLMM_EB_ERR_INTERNAL;
    }

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
        qm_ws *ws = all[omp_get_thread_num()];
#else
        qm_ws *ws = all[0];
#endif
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (f = 0; f < F; ++f) {
            qm_reml_one_gene(N, P, G, Y, Q, cl_inv, f, centre, ws,
                             Q_bar + (size_t)f * G * P,
                             W_tot + (size_t)f * P * P,
                             YtQt + (size_t)f * P,
                             Y_bar + (size_t)f * G,
                             m_fc + (size_t)f * G,
                             has_cl + (size_t)f * G,
                             N_obs + f, G_obs + f, nu_w + f, nu_b + f,
                             m_B + f, msw + f, msb + f, full_rank + f);
        }
    }

    for (t = 0; t < nthreads; ++t)
        qm_ws_free(all[t]);
    free(all);
    free(Q);
    return 0;
}

/* Shared driver for the two-pass KR computation over F genes/pairs.
 * When m_fc_shared/has_cl_shared are non-NULL they are used for every row
 * (pair path); otherwise per-row slices of m_fc/has_cl are used. */
static int qm_kr_driver(int F, int P, int G, const double *Q_bar,
                        const double *W_tot, const double *YtQt,
                        const double *Y_bar, const double *m_fc,
                        const int *has_cl, const double *m_fc_shared,
                        const int *has_cl_shared, const double *N_obs,
                        const double *G_obs, const double *nu_w,
                        const double *nu_b, const double *m_B,
                        const int *valid, const double *c_q,
                        const double *scale, const double *sig2_clean,
                        const double *tau2_clean, const double *vb_eff,
                        const double *d0_w_vec, const double *d0_b_vec,
                        double d0_b_global, double *delta, double *se,
                        double *df_out, double *t_stat, double *p_bh,
                        int *status)
{
    double *vkr_store = NULL, *varv_store = NULL;
    double *delta_store = NULL, *se_store = NULL;
    int *spd_store = NULL, *unident_store = NULL;
    qm_ws **all = NULL;
    int nthreads = 1, t, f, alloc_fail = 0;
    int n_valid = 0, n_spd = 0, spd_dropped;

    vkr_store = (double *)malloc(((size_t)F + 8) * sizeof(double));
    varv_store = (double *)malloc(((size_t)F + 8) * sizeof(double));
    delta_store = (double *)malloc(((size_t)F + 8) * sizeof(double));
    se_store = (double *)malloc(((size_t)F + 8) * sizeof(double));
    spd_store = (int *)malloc(((size_t)F + 8) * sizeof(int));
    unident_store = (int *)malloc(((size_t)F + 8) * sizeof(int));
    if (!vkr_store || !varv_store || !delta_store || !se_store ||
        !spd_store || !unident_store) {
        free(vkr_store); free(varv_store); free(delta_store);
        free(se_store); free(spd_store); free(unident_store);
        return QM_GLMM_EB_ERR_INTERNAL;
    }

#ifdef _OPENMP
    nthreads = omp_get_max_threads();
#endif
    if (nthreads < 1)
        nthreads = 1;
    all = (qm_ws **)calloc((size_t)nthreads, sizeof(qm_ws *));
    if (!all) {
        free(vkr_store); free(varv_store); free(delta_store);
        free(se_store); free(spd_store); free(unident_store);
        return QM_GLMM_EB_ERR_INTERNAL;
    }
    for (t = 0; t < nthreads; ++t) {
        all[t] = qm_ws_alloc(P, G, 0);
        if (!all[t])
            alloc_fail = 1;
    }
    if (alloc_fail) {
        for (t = 0; t < nthreads; ++t)
            qm_ws_free(all[t]);
        free(all);
        free(vkr_store); free(varv_store); free(delta_store);
        free(se_store); free(spd_store); free(unident_store);
        return QM_GLMM_EB_ERR_INTERNAL;
    }

    /* pass 1 */
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
        qm_ws *ws = all[omp_get_thread_num()];
#else
        qm_ws *ws = all[0];
#endif
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (f = 0; f < F; ++f) {
            const double *m_fc_f =
                m_fc_shared ? m_fc_shared : m_fc + (size_t)f * G;
            const int *has_cl_f =
                has_cl_shared ? has_cl_shared : has_cl + (size_t)f * G;
            if (!valid[f]) {
                spd_store[f] = 0;
                continue;
            }
            spd_store[f] = qm_kr_pass1(
                ws, P, G, c_q, d0_b_global,
                Q_bar + (size_t)f * G * P, W_tot + (size_t)f * P * P,
                YtQt + (size_t)f * P, Y_bar + (size_t)f * G, m_fc_f,
                has_cl_f, N_obs[f], G_obs[f], nu_b[f], m_B[f],
                sig2_clean[f], tau2_clean[f], vb_eff[f], d0_w_vec[f],
                d0_b_vec[f], scale[f], delta_store + f, se_store + f,
                vkr_store + f, varv_store + f, unident_store + f);
        }
    }

    for (f = 0; f < F; ++f) {
        if (valid[f]) {
            ++n_valid;
            if (spd_store[f])
                ++n_spd;
        }
    }
    spd_dropped = (n_spd < n_valid);

    /* pass 2 */
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
        qm_ws *ws = all[omp_get_thread_num()];
#else
        qm_ws *ws = all[0];
#endif
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (f = 0; f < F; ++f) {
            const double *m_fc_f =
                m_fc_shared ? m_fc_shared : m_fc + (size_t)f * G;
            const int *has_cl_f =
                has_cl_shared ? has_cl_shared : has_cl + (size_t)f * G;
            int good = 0;
            if (!valid[f] || !spd_store[f])
                continue;
            qm_kr_pass2(ws, P, G, c_q, !spd_dropped,
                        Q_bar + (size_t)f * G * P,
                        W_tot + (size_t)f * P * P, m_fc_f, has_cl_f,
                        nu_w[f], nu_b[f], d0_w_vec[f], d0_b_vec[f],
                        vkr_store[f], varv_store[f], delta_store[f],
                        se_store[f], unident_store[f], df_out + f,
                        t_stat + f, p_bh + f, &good);
            if (good) {
                delta[f] = delta_store[f];
                se[f] = se_store[f];
                status[f] = 0;
            }
        }
    }

    for (t = 0; t < nthreads; ++t)
        qm_ws_free(all[t]);
    free(all);
    free(vkr_store);
    free(varv_store);
    free(delta_store);
    free(se_store);
    free(spd_store);
    free(unident_store);
    return 0;
}

int qm_glmm_eb_fit_batch_c(int F, int P, int G, const double *Q_bar,
                           const double *W_tot, const double *YtQt,
                           const double *Y_bar, const double *m_fc,
                           const int *has_cl, const double *N_obs,
                           const double *G_obs, const double *nu_w,
                           const double *nu_b, const double *m_B,
                           const double *msw, const double *msb,
                           const int *full_rank, const double *c_q,
                           const double *scale, int eb_moderate,
                           int eb_trend, int eb_robust, double d0_cap,
                           double d0_min, double win_lo, double win_hi,
                           double outlier_fdr, double *delta, double *se,
                           double *df_out, double *t_stat, double *p_bh,
                           double *q_bh, int *status, double *var_residual,
                           double *var_cluster_1, double *d0_w_vec,
                           double *d0_b_vec, double *s0_w, double *s0_b,
                           double *d0_w_global, double *d0_b_global)
{
    double *sig2_post = NULL, *vb_post = NULL, *trend = NULL;
    double *sig2_clean = NULL, *tau2_clean = NULL, *vb_eff = NULL;
    int *valid_var = NULL;
    double d0_w = 0.0, d0_b = 0.0;
    int f, rc = 0, has_trend = 0;

    if (F <= 0 || P <= 0 || P > QM_GLMM_EB_MAX_P || G <= 0)
        return QM_GLMM_EB_ERR_INTERNAL;
    /* Stage B has no raw cluster indices. Validate the compressed mask. */
    if (!has_cl || !G_obs || !m_fc)
        return QM_GLMM_EB_ERR_CLUSTER_INDEX;
    for (f = 0; f < F; ++f) {
        int count = 0;
        for (int g = 0; g < G; ++g) {
            size_t i = (size_t)f * G + g;
            if (!(m_fc[i] >= 0) || has_cl[i] != (m_fc[i] > 0))
                return QM_GLMM_EB_ERR_CLUSTER_INDEX;
            count += has_cl[i];
        }
        if (G_obs[f] != count)
            return QM_GLMM_EB_ERR_CLUSTER_INDEX;
    }

    sig2_post = (double *)malloc(((size_t)F + 8) * sizeof(double));
    vb_post = (double *)malloc(((size_t)F + 8) * sizeof(double));
    trend = (double *)malloc(((size_t)F + 8) * sizeof(double));
    sig2_clean = (double *)malloc(((size_t)F + 8) * sizeof(double));
    tau2_clean = (double *)malloc(((size_t)F + 8) * sizeof(double));
    vb_eff = (double *)malloc(((size_t)F + 8) * sizeof(double));
    valid_var = (int *)malloc(((size_t)F + 8) * sizeof(int));
    if (!sig2_post || !vb_post || !trend || !sig2_clean || !tau2_clean ||
        !vb_eff || !valid_var) {
        rc = QM_GLMM_EB_ERR_INTERNAL;
        goto cleanup;
    }

    for (f = 0; f < F; ++f) {
        delta[f] = NAN;
        se[f] = NAN;
        df_out[f] = NAN;
        t_stat[f] = NAN;
        p_bh[f] = 1.0;
        status[f] = 1;
    }

    /* EB moderation */
    if (eb_moderate) {
        rc = qm_eb_fit_robust(F, msw, nu_w, NULL, eb_robust, win_lo, win_hi,
                              d0_cap, d0_min, outlier_fdr, &d0_w, d0_w_vec,
                              sig2_post, s0_w);
        if (rc != 0)
            goto cleanup;
        if (eb_trend)
            has_trend = qm_fit_between_log_trend(F, msb, nu_b, sig2_post,
                                                 m_B, trend);
        rc = qm_eb_fit_robust(F, msb, nu_b, has_trend ? trend : NULL,
                              eb_robust, win_lo, win_hi, d0_cap, d0_min,
                              outlier_fdr, &d0_b, d0_b_vec, vb_post, s0_b);
        if (rc != 0)
            goto cleanup;
    } else {
        for (f = 0; f < F; ++f) {
            d0_w_vec[f] = 0.0;
            d0_b_vec[f] = 0.0;
            sig2_post[f] = (isfinite(msw[f]) && msw[f] > 0.0) ? msw[f] : NAN;
            vb_post[f] = (isfinite(msb[f]) && msb[f] > 0.0) ? msb[f]
                                                             : sig2_post[f];
            s0_w[f] = isfinite(sig2_post[f]) ? sig2_post[f] : NAN;
            s0_b[f] = isfinite(vb_post[f]) ? vb_post[f] : NAN;
        }
    }
    *d0_w_global = d0_w;
    *d0_b_global = d0_b;

    /* cleaned variance components */
    for (f = 0; f < F; ++f) {
        double vb_clean;
        valid_var[f] = full_rank[f] && isfinite(sig2_post[f]) &&
                       sig2_post[f] > 0.0;
        sig2_clean[f] = valid_var[f] ? sig2_post[f] : 1.0;
        vb_clean = (valid_var[f] && isfinite(vb_post[f]) &&
                    vb_post[f] > 0.0) ? vb_post[f] : sig2_clean[f];
        tau2_clean[f] = fmax(1e-12 * sig2_clean[f],
                             (vb_clean - sig2_clean[f]) / m_B[f]);
        vb_eff[f] = sig2_clean[f] + m_B[f] * tau2_clean[f];
    }

    rc = qm_kr_driver(F, P, G, Q_bar, W_tot, YtQt, Y_bar, m_fc, has_cl,
                      NULL, NULL, N_obs, G_obs, nu_w, nu_b, m_B, valid_var,
                      c_q, scale, sig2_clean, tau2_clean, vb_eff, d0_w_vec,
                      d0_b_vec, d0_b, delta, se, df_out, t_stat, p_bh,
                      status);
    if (rc != 0)
        goto cleanup;

    qm_bh_adjust(F, p_bh, q_bh);

    for (f = 0; f < F; ++f) {
        var_residual[f] = (status[f] == 0) ? sig2_clean[f] : NAN;
        var_cluster_1[f] = (status[f] == 0) ? tau2_clean[f] : NAN;
    }

cleanup:
    free(sig2_post);
    free(vb_post);
    free(trend);
    free(sig2_clean);
    free(tau2_clean);
    free(vb_eff);
    free(valid_var);
    return rc;
}

int qm_glmm_pair_eb_batch_c(int K, int U, int G, int C_cov,
                            const double *Y, const double *Xp,
                            const double *W_cov, const int *cl_inv,
                            int eb_moderate, int eb_trend, int eb_robust,
                            double d0_cap, double d0_min, double win_lo,
                            double win_hi, double outlier_fdr, double *beta,
                            double *se, double *df_out, double *t_stat,
                            double *p_bh, double *q_bh, int *status,
                            double *var_residual, double *var_cluster,
                            double *d0_within, double *d0_between,
                            double *s0_w, double *s0_b)
{
    double *Qw = NULL, *Qw_bar = NULL, *m_c = NULL, *c_q = NULL;
    double *scale_k = NULL, *Q_bar = NULL, *W_tot = NULL, *YtQt = NULL;
    double *Y_bar = NULL, *nu_w = NULL, *nu_b = NULL, *m_B = NULL;
    double *msw = NULL, *msb = NULL, *sig2_post = NULL, *vb_post = NULL;
    double *trend = NULL, *sig2_clean = NULL, *tau2_clean = NULL;
    double *vb_eff = NULL, *N_obs = NULL, *G_obs = NULL;
    double *d0w_vec = NULL, *d0b_vec = NULL;
    int *valid_x = NULL, *valid_var = NULL, *has_cl_shared = NULL;
    qm_ws **all = NULL;
    int C0 = 0, P = 0, k, g, p, t, rc = 0, has_trend = 0;
    int nthreads = 1, alloc_fail = 0;
    double d0_w = 0.0, d0_b = 0.0;
    int n_cl2 = 0;

    if (K < 0 || U <= 0 || G <= 0 || C_cov < 0)
        return QM_GLMM_EB_ERR_INTERNAL;

    for (g = 0; g < U; ++g)
        if (!cl_inv || cl_inv[g] < 0 || cl_inv[g] >= G)
            return QM_GLMM_EB_ERR_CLUSTER_INDEX;

    /* W covariate basis */
    Qw = (double *)malloc(((size_t)U * (C_cov + 1) + 8) * sizeof(double));
    if (!Qw)
        return QM_GLMM_EB_ERR_INTERNAL;
    rc = qm_build_qw(U, C_cov, W_cov, Qw, &C0);
    if (rc != 0)
        goto cleanup;
    P = C0 + 1;
    if (P >= U) {
        rc = QM_GLMM_EB_ERR_TOO_MANY_COVARIATES;
        goto cleanup;
    }
    if (U < P + 4) {
        rc = QM_GLMM_EB_RESIDUAL_FLOOR;
        goto cleanup;
    }

    /* cluster sizes + replication check */
    m_c = (double *)calloc((size_t)G + 8, sizeof(double));
    if (!m_c) {
        rc = QM_GLMM_EB_ERR_INTERNAL;
        goto cleanup;
    }
    for (g = 0; g < U; ++g)
        m_c[cl_inv[g]] += 1.0;
    for (g = 0; g < G; ++g) {
        if (!m_c[g]) {
            rc = QM_GLMM_EB_ERR_CLUSTER_INDEX;
            goto cleanup;
        }
        if (m_c[g] >= 2.0)
            ++n_cl2;
    }
    if (G < 2 || n_cl2 < 2) {
        rc = QM_GLMM_EB_ERR_CLUSTERS;
        goto cleanup;
    }

    if (K == 0) {
        *d0_within = 0.0;
        *d0_between = 0.0;
        rc = 0;
        goto cleanup;
    }

    /* shared quantities */
    Qw_bar = (double *)malloc(((size_t)G * C0 + 8) * sizeof(double));
    c_q = (double *)calloc((size_t)P + 8, sizeof(double));
    scale_k = (double *)malloc(((size_t)K + 8) * sizeof(double));
    Q_bar = (double *)malloc(((size_t)K * G * P + 8) * sizeof(double));
    W_tot = (double *)malloc(((size_t)K * P * P + 8) * sizeof(double));
    YtQt = (double *)malloc(((size_t)K * P + 8) * sizeof(double));
    Y_bar = (double *)malloc(((size_t)K * G + 8) * sizeof(double));
    nu_w = (double *)malloc(((size_t)K + 8) * sizeof(double));
    nu_b = (double *)malloc(((size_t)K + 8) * sizeof(double));
    m_B = (double *)malloc(((size_t)K + 8) * sizeof(double));
    msw = (double *)malloc(((size_t)K + 8) * sizeof(double));
    msb = (double *)malloc(((size_t)K + 8) * sizeof(double));
    valid_x = (int *)malloc(((size_t)K + 8) * sizeof(int));
    sig2_post = (double *)malloc(((size_t)K + 8) * sizeof(double));
    vb_post = (double *)malloc(((size_t)K + 8) * sizeof(double));
    trend = (double *)malloc(((size_t)K + 8) * sizeof(double));
    sig2_clean = (double *)malloc(((size_t)K + 8) * sizeof(double));
    tau2_clean = (double *)malloc(((size_t)K + 8) * sizeof(double));
    vb_eff = (double *)malloc(((size_t)K + 8) * sizeof(double));
    N_obs = (double *)malloc(((size_t)K + 8) * sizeof(double));
    G_obs = (double *)malloc(((size_t)K + 8) * sizeof(double));
    d0w_vec = (double *)malloc(((size_t)K + 8) * sizeof(double));
    d0b_vec = (double *)malloc(((size_t)K + 8) * sizeof(double));
    valid_var = (int *)malloc(((size_t)K + 8) * sizeof(int));
    has_cl_shared = (int *)malloc(((size_t)G + 8) * sizeof(int));
    if (!Qw_bar || !c_q || !scale_k || !Q_bar || !W_tot || !YtQt || !Y_bar ||
        !nu_w || !nu_b || !m_B || !msw || !msb || !valid_x || !sig2_post ||
        !vb_post || !trend || !sig2_clean || !tau2_clean || !vb_eff ||
        !N_obs || !G_obs || !d0w_vec || !d0b_vec || !valid_var ||
        !has_cl_shared) {
        rc = QM_GLMM_EB_ERR_INTERNAL;
        goto cleanup;
    }

    /* Qw_bar: cluster means of Qw columns */
    for (g = 0; g < G; ++g)
        for (p = 0; p < C0; ++p)
            Qw_bar[g * C0 + p] = 0.0;
    for (g = 0; g < U; ++g) {
        int cl = cl_inv[g];
        for (p = 0; p < C0; ++p)
            Qw_bar[cl * C0 + p] += Qw[g + (size_t)p * U];
    }
    for (g = 0; g < G; ++g)
        for (p = 0; p < C0; ++p)
            Qw_bar[g * C0 + p] /= m_c[g];

    c_q[P - 1] = 1.0;
    for (g = 0; g < G; ++g)
        has_cl_shared[g] = 1;
    for (k = 0; k < K; ++k) {
        N_obs[k] = (double)U;
        G_obs[k] = (double)G;
        beta[k] = NAN;
        se[k] = NAN;
        df_out[k] = NAN;
        t_stat[k] = NAN;
        p_bh[k] = 1.0;
        status[k] = 1;
    }

    /* per-pair stage A (parallel) */
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
#endif
    if (nthreads < 1)
        nthreads = 1;
    all = (qm_ws **)calloc((size_t)nthreads, sizeof(qm_ws *));
    if (!all) {
        rc = QM_GLMM_EB_ERR_INTERNAL;
        goto cleanup;
    }
    for (t = 0; t < nthreads; ++t) {
        all[t] = qm_ws_alloc(P, G, 2 * U + C0);
        if (!all[t])
            alloc_fail = 1;
    }
    if (alloc_fail) {
        rc = QM_GLMM_EB_ERR_INTERNAL;
        goto cleanup;
    }

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
        qm_ws *ws = all[omp_get_thread_num()];
#else
        qm_ws *ws = all[0];
#endif
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (k = 0; k < K; ++k) {
            qm_pair_one_gene(U, P, G, C0, Y, Xp, cl_inv, k, Qw, Qw_bar,
                             m_c, ws, Q_bar + (size_t)k * G * P,
                             W_tot + (size_t)k * P * P,
                             YtQt + (size_t)k * P,
                             Y_bar + (size_t)k * G, nu_w + k, nu_b + k,
                             m_B + k, msw + k, msb + k, valid_x + k,
                             scale_k + k);
        }
    }
    for (t = 0; t < nthreads; ++t)
        qm_ws_free(all[t]);
    free(all);
    all = NULL;

    /* EB moderation */
    if (eb_moderate) {
        rc = qm_eb_fit_robust(K, msw, nu_w, NULL, eb_robust, win_lo, win_hi,
                              d0_cap, d0_min, outlier_fdr, &d0_w, d0w_vec,
                              sig2_post, s0_w);
        if (rc != 0)
            goto cleanup;
        if (eb_trend)
            has_trend = qm_fit_between_log_trend(K, msb, nu_b, sig2_post,
                                                 m_B, trend);
        rc = qm_eb_fit_robust(K, msb, nu_b, has_trend ? trend : NULL,
                              eb_robust, win_lo, win_hi, d0_cap, d0_min,
                              outlier_fdr, &d0_b, d0b_vec, vb_post, s0_b);
        if (rc != 0)
            goto cleanup;
    } else {
        d0_w = 0.0;
        d0_b = 0.0;
        for (k = 0; k < K; ++k) {
            d0w_vec[k] = 0.0;
            d0b_vec[k] = 0.0;
            sig2_post[k] = (isfinite(msw[k]) && msw[k] > 0.0) ? msw[k] : NAN;
            vb_post[k] = (isfinite(msb[k]) && msb[k] > 0.0) ? msb[k]
                                                            : sig2_post[k];
            s0_w[k] = isfinite(sig2_post[k]) ? sig2_post[k] : NAN;
            s0_b[k] = isfinite(vb_post[k]) ? vb_post[k] : NAN;
        }
    }
    *d0_within = d0_w;
    *d0_between = d0_b;

    /* cleaned components; valid_var = valid_x & finite(sig2_post) & > 0 */
    for (k = 0; k < K; ++k) {
        double vb_clean;
        valid_var[k] = valid_x[k] && isfinite(sig2_post[k]) &&
                       sig2_post[k] > 0.0;
        sig2_clean[k] = valid_var[k] ? sig2_post[k] : 1.0;
        vb_clean = (valid_var[k] && isfinite(vb_post[k]) &&
                    vb_post[k] > 0.0) ? vb_post[k] : sig2_clean[k];
        tau2_clean[k] = fmax(1e-12 * sig2_clean[k],
                             (vb_clean - sig2_clean[k]) / m_B[k]);
        vb_eff[k] = sig2_clean[k] + m_B[k] * tau2_clean[k];
    }

    rc = qm_kr_driver(K, P, G, Q_bar, W_tot, YtQt, Y_bar, NULL, NULL,
                      m_c, has_cl_shared, N_obs, G_obs, nu_w, nu_b, m_B,
                      valid_var, c_q, scale_k, sig2_clean, tau2_clean,
                      vb_eff, d0w_vec, d0b_vec, d0_b, beta, se, df_out,
                      t_stat, p_bh, status);
    if (rc != 0)
        goto cleanup;

    qm_bh_adjust(K, p_bh, q_bh);

    for (k = 0; k < K; ++k) {
        var_residual[k] = (status[k] == 0) ? sig2_clean[k] : NAN;
        var_cluster[k] = (status[k] == 0) ? tau2_clean[k] : NAN;
    }
    rc = 0;

cleanup:
    if (all) {
        for (t = 0; t < nthreads; ++t)
            qm_ws_free(all[t]);
        free(all);
    }
    free(Qw);
    free(Qw_bar);
    free(m_c);
    free(c_q);
    free(scale_k);
    free(Q_bar);
    free(W_tot);
    free(YtQt);
    free(Y_bar);
    free(nu_w);
    free(nu_b);
    free(m_B);
    free(msw);
    free(msb);
    free(sig2_post);
    free(vb_post);
    free(trend);
    free(sig2_clean);
    free(tau2_clean);
    free(vb_eff);
    free(N_obs);
    free(G_obs);
    free(d0w_vec);
    free(d0b_vec);
    free(valid_x);
    free(valid_var);
    free(has_cl_shared);
    return rc;
}
