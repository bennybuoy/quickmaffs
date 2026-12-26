/* quickmaffs_robust_eb.c - Pure ISO C99 + OpenMP native port of QuickMAFFS v1.2
 * robust empirical-Bayes / TREAT / contrast-leverage mathematics.
 *
 * Ported faithfully from the pure-Python reference at commit a531196:
 *   - quickmaffs/huber_nb.py   : phipson_smyth_eb_parameters, smyth_eb_parameters,
 *                                _winsorized_log_f_moments, _f_log_sf_scalar,
 *                                _qbeta_scalar, _qgamma_scalar, _qf_scalar,
 *                                _tie_averaged_ranks, _max_design_leverage,
 *                                _contrast_effective_arm_leverage
 *   - quickmaffs/_special.py    : full DiDonato-Morris TOMS 708 stack
 *                                (_stirling_corr, _log1p_minus_x, _log_beta_inv,
 *                                _log_beta_term, _beta_basym_scalar, _bfrac_scalar,
 *                                _betainc_zw, _gammainc_p_q_scalar, _f_sf_scalar,
 *                                digamma, trigamma, chi2_sf, t_sf_two_sided)
 *   - quickmaffs/continuous.py : mccarthy_smyth_treat_p (gamma_scale == 0 path)
 *
 * Numerical-parity notes (vs the CPython/numpy reference):
 *   - All scalar special functions use the same libm calls as CPython's math
 *     module and transcribe the reference operation order exactly.
 *   - numpy reduction semantics are replicated bit-exactly: pairwise summation
 *     (block size 128, 8 accumulators), mean = pairwise_sum / n,
 *     var(ddof=1) = pairwise_sum((x - mean)^2) / (n - 1), median, linear
 *     quantile with numpy's _lerp branch, linspace, and arr_interp.
 *   - numpy elementwise exp/log on arrays can differ from libm by 1 ulp on a
 *     small fraction of inputs; accumulated parity vs the Python reference is
 *     typically < 1e-14 relative, well inside the 1e-12 gate.
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror -fPIC -shared -fopenmp \
 *          native/quickmaffs_robust_eb.c -lm -o native/libquickmaffs_robust_eb.so
 */
#include "qm_robust_eb.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define QM_INF INFINITY
#define QM_NAN NAN
#define QM_EPS DBL_EPSILON
#define QM_INV_SQRT_2 0x1.6a09e667f3bccp-1 /* = 1.0 / math.sqrt(2.0) */
#define QM_SQRT_PI 0x1.c5bf891b4ef6ap+0 /* = math.sqrt(math.pi) */
#define QM_HALF_LOG_PI 0x1.250d048e7a1bdp-1 /* = 0.5 * math.log(math.pi) */
#define QM_PI 3.14159265358979323846264338327950

/* ---------------------------------------------------------------------------
 * lgamma matching CPython 3.12's math.lgamma bit-for-bit.
 *
 * CPython (3.12+, gh-70309) does not delegate math.lgamma to the system libm;
 * it implements m_lgamma via the Lanczos approximation (N=13,
 * g=6.024680040776729583740234375, Boost parameters) with an MPFR-computed
 * rational lanczos_sum.  The pure-Python reference implementations we
 * parity-match call math.lgamma, and glibc's lgamma differs from CPython's by
 * 1-6 ulps, so this port reproduces CPython's m_lgamma exactly.  Coefficient
 * literals are copied verbatim from CPython Modules/mathmodule.c
 * (Copyright (c) 2001-2026 Python Software Foundation; PSF license).
 * ------------------------------------------------------------------------- */
static const double QM_LOGPI = 1.144729885849400174143427351353058711647;
#define QM_LANCZOS_N 13
static const double qm_lanczos_g = 6.024680040776729583740234375;
static const double qm_lanczos_num_coeffs[QM_LANCZOS_N] = {
    23531376880.410759688572007674451636754734846804940,
    42919803642.649098768957899047001988850926355848959,
    35711959237.355668049440185451547166705960488635843,
    17921034426.037209699919755754458931112671403265390,
    6039542586.3520280050642916443072979210699388420708,
    1439720407.3117216736632230727949123939715485786772,
    248874557.86205415651146038641322942321632125127801,
    31426415.585400194380614231628318205362874684987640,
    2876370.6289353724412254090516208496135991145378768,
    186056.26539522349504029498971604569928220784236328,
    8071.6720023658162106380029022722506138218516325024,
    210.82427775157934587250973392071336271166969580291,
    2.5066282746310002701649081771338373386264310793408
};
/* denominator is x*(x+1)*...*(x+LANCZOS_N-2) */
static const double qm_lanczos_den_coeffs[QM_LANCZOS_N] = {
    0.0, 39916800.0, 120543840.0, 150917976.0, 105258076.0, 45995730.0,
    13339535.0, 2637558.0, 357423.0, 32670.0, 1925.0, 66.0, 1.0};

static double qm_sinpi(double x)
{
    double y, r;
    int n;
    y = fmod(fabs(x), 2.0);
    n = (int)round(2.0 * y);
    switch (n) {
    case 0:
        r = sin(QM_PI * y);
        break;
    case 1:
        r = cos(QM_PI * (y - 0.5));
        break;
    case 2:
        r = sin(QM_PI * (1.0 - y));
        break;
    case 3:
        r = -cos(QM_PI * (y - 1.5));
        break;
    default:
        r = sin(QM_PI * (y - 2.0));
        break;
    }
    return copysign(1.0, x) * r;
}

/* Lanczos' sum L_g(x), for positive x (verbatim port of CPython lanczos_sum). */
static double qm_lanczos_sum(double x)
{
    double num = 0.0, den = 0.0;
    int i;
    if (x < 5.0) {
        for (i = QM_LANCZOS_N; --i >= 0; ) {
            num = num * x + qm_lanczos_num_coeffs[i];
            den = den * x + qm_lanczos_den_coeffs[i];
        }
    } else {
        for (i = 0; i < QM_LANCZOS_N; i++) {
            num = num / x + qm_lanczos_num_coeffs[i];
            den = den / x + qm_lanczos_den_coeffs[i];
        }
    }
    return num / den;
}

/* Verbatim port of CPython 3.12 m_lgamma (positive-argument path is what the
 * QuickMAFFS reference math exercises; the reflection branch is included for
 * completeness). */
static double qm_lgamma(double x)
{
    double r;
    double absx;

    if (!isfinite(x)) {
        if (isnan(x)) return x;
        return QM_INF;
    }
    if (x == floor(x) && x <= 2.0) {
        if (x <= 0.0) return QM_INF;
        return 0.0;
    }
    absx = fabs(x);
    if (absx < 1e-20) return -log(absx);
    r = log(qm_lanczos_sum(absx)) - qm_lanczos_g;
    r += (absx - 0.5) * (log(absx + qm_lanczos_g - 0.5) - 1);
    if (x < 0.0) {
        r = QM_LOGPI - log(fabs(qm_sinpi(absx))) - log(absx) - r;
    }
    return r;
}

/* Python scalar min/max semantics (order-dependent for NaN):
 * py_max(a, b) = b if b > a else a; py_min(a, b) = b if b < a else a. */
static double py_max(double a, double b) { return (b > a) ? b : a; }
static double py_min(double a, double b) { return (b < a) ? b : a; }

/* numpy minimum/maximum semantics (NaN propagating). */
static double np_min(double a, double b)
{
    if (isnan(a) || isnan(b)) return QM_NAN;
    return (a < b) ? a : b;
}
static double np_max(double a, double b)
{
    if (isnan(a) || isnan(b)) return QM_NAN;
    return (a > b) ? a : b;
}

static double qm_clip(double x, double lo, double hi)
{
    return np_min(np_max(x, lo), hi);
}

/* ---------------------------------------------------------------------------
 * numpy pairwise summation (block size 128, 8 accumulators) - bit-exact port.
 * ------------------------------------------------------------------------- */
static double qm_pairwise_sum(const double *a, int n)
{
    if (n < 8) {
        double res = 0.0;
        int i;
        for (i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        double res;
        int i, j;
        for (j = 0; j < 8; j++) r[j] = a[j];
        for (i = 8; i < n - (n % 8); i += 8) {
            for (j = 0; j < 8; j++) r[j] += a[i + j];
        }
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        int n2 = n / 2;
        n2 -= n2 % 8;
        return qm_pairwise_sum(a, n2) + qm_pairwise_sum(a + n2, n - n2);
    }
}

static double qm_mean(const double *a, int n)
{
    return qm_pairwise_sum(a, n) / (double)n;
}

/* numpy var(ddof=1): mean via pairwise sum, then pairwise sum of squared
 * deviations divided by (n - 1). */
static double qm_var_ddof1(const double *a, int n)
{
    double m = qm_mean(a, n);
    double *sq = (double *)malloc((size_t)n * sizeof(double));
    double v;
    int i;
    if (sq == NULL) return QM_NAN;
    for (i = 0; i < n; i++) {
        double t = a[i] - m;
        sq[i] = t * t;
    }
    v = qm_pairwise_sum(sq, n) / (double)(n - 1);
    free(sq);
    return v;
}

/* ---------------------------------------------------------------------------
 * Sorting: ascending with NaN last (numpy sort semantics).  Stable merge sort
 * on an index permutation (numpy mergesort argsort semantics).
 * ------------------------------------------------------------------------- */
static int qm_less(double a, double b)
{
    /* ascending, NaN last; returns 1 if a should come before b */
    if (isnan(a)) return 0;
    if (isnan(b)) return 1;
    return a < b;
}

static void qm_sort_ascending(double *a, int n)
{
    /* simple insertion sort is O(n^2); use merge sort for safety on large n */
    double *tmp;
    int i, width;
    if (n < 2) return;
    tmp = (double *)malloc((size_t)n * sizeof(double));
    if (tmp == NULL) {
        /* fall back to insertion sort */
        int j;
        for (i = 1; i < n; i++) {
            double key = a[i];
            j = i - 1;
            while (j >= 0 && qm_less(key, a[j])) {
                a[j + 1] = a[j];
                j--;
            }
            a[j + 1] = key;
        }
        return;
    }
    for (width = 1; width < n; width *= 2) {
        int lo;
        for (lo = 0; lo < n; lo += 2 * width) {
            int mid = lo + width < n ? lo + width : n;
            int hi = lo + 2 * width < n ? lo + 2 * width : n;
            int p = lo, q = mid, k = lo;
            while (p < mid && q < hi) {
                if (qm_less(a[q], a[p])) tmp[k++] = a[q++];
                else tmp[k++] = a[p++];
            }
            while (p < mid) tmp[k++] = a[p++];
            while (q < hi) tmp[k++] = a[q++];
        }
        for (i = 0; i < n; i++) a[i] = tmp[i];
    }
    free(tmp);
}

/* Stable argsort (mergesort) of keys[0..n-1] ascending, NaN last.
 * order[out] receives original indices. */
static void qm_stable_argsort(const double *keys, int n, int *order)
{
    int *tmp;
    int i, width;
    for (i = 0; i < n; i++) order[i] = i;
    if (n < 2) return;
    tmp = (int *)malloc((size_t)n * sizeof(int));
    if (tmp == NULL) return; /* leaves identity order; caller tolerates */
    for (width = 1; width < n; width *= 2) {
        int lo;
        for (lo = 0; lo < n; lo += 2 * width) {
            int mid = lo + width < n ? lo + width : n;
            int hi = lo + 2 * width < n ? lo + 2 * width : n;
            int p = lo, q = mid, k = lo;
            while (p < mid && q < hi) {
                /* stable: take from left run on ties */
                if (qm_less(keys[order[q]], keys[order[p]])) tmp[k++] = order[q++];
                else tmp[k++] = order[p++];
            }
            while (p < mid) tmp[k++] = order[p++];
            while (q < hi) tmp[k++] = order[q++];
        }
        for (i = 0; i < n; i++) order[i] = tmp[i];
    }
    free(tmp);
}

/* ---------------------------------------------------------------------------
 * numpy scalar helpers: median, linear quantile (_lerp), linspace, interp.
 * ------------------------------------------------------------------------- */
static double qm_median(const double *a, int n)
{
    double *s;
    double med;
    if (n <= 0) return QM_NAN;
    s = (double *)malloc((size_t)n * sizeof(double));
    if (s == NULL) return QM_NAN;
    memcpy(s, a, (size_t)n * sizeof(double));
    qm_sort_ascending(s, n);
    if (n % 2 == 1) med = s[n / 2];
    else med = (s[n / 2 - 1] + s[n / 2]) / 2.0;
    free(s);
    return med;
}

/* numpy _lerp(a, b, t): a + (b - a) * t for t < 0.5, else b - (b - a) * (1 - t). */
static double qm_lerp(double a, double b, double t)
{
    double diff = b - a;
    if (t >= 0.5) return b - diff * (1.0 - t);
    return a + diff * t;
}

/* numpy quantile with method='linear' on unsorted data (sorts a copy). */
static double qm_quantile_linear(const double *a, int n, double q)
{
    double *s = (double *)malloc((size_t)n * sizeof(double));
    double vidx, gam, lo, hi, res;
    int prev;
    if (s == NULL) return QM_NAN;
    memcpy(s, a, (size_t)n * sizeof(double));
    qm_sort_ascending(s, n);
    vidx = q * (double)(n - 1);
    prev = (int)floor(vidx);
    if (prev < 0) prev = 0;
    if (prev > n - 1) prev = n - 1;
    gam = vidx - (double)prev;
    lo = s[prev];
    hi = s[prev + 1 < n ? prev + 1 : n - 1];
    res = qm_lerp(lo, hi, gam);
    free(s);
    return res;
}

/* numpy linspace(start, stop, num) with endpoint=True. */
static void qm_linspace(double start, double stop, int num, double *out)
{
    double step = (stop - start) / (double)(num - 1);
    int i;
    for (i = 0; i < num; i++) out[i] = (double)i * step + start;
    if (num > 1) out[num - 1] = stop;
}

/* numpy arr_interp semantics (1-D, default left/right). */
static double qm_interp(double x, const double *xp, const double *fp, int len)
{
    int sl, sr;
    double slope;
    if (isnan(x)) return x;
    if (x < xp[0]) return fp[0];
    if (x >= xp[len - 1]) return fp[len - 1];
    sl = 0;
    sr = len - 1;
    while (sr - sl > 1) {
        int mid = (sl + sr) / 2;
        if (xp[mid] <= x) sl = mid;
        else sr = mid;
    }
    if (xp[sr] == xp[sl]) return fp[sl];
    slope = (fp[sr] - fp[sl]) / (xp[sr] - xp[sl]);
    return slope * (x - xp[sl]) + fp[sl];
}

/* ---------------------------------------------------------------------------
 * 64-point Gauss-Legendre nodes/weights on [0, 1], bit-exact copies of
 * numpy.polynomial.legendre.leggauss(64) mapped via u = 0.5 * (x + 1),
 * wu = 0.5 * w (hex_float constants generated from numpy 2.5.5).
 * ------------------------------------------------------------------------- */
static const double QM_GL64_U[64] = {
    0x1.6c5bb822b3400p-12, 0x1.dfb54d8b13400p-10, 0x1.26794dcde95c0p-8, 0x1.1104d1260a4c0p-7,
    0x1.b5036494aa880p-7, 0x1.3f6a794a70560p-6, 0x1.b6ff7e0d76e50p-6, 0x1.207c13652d288p-5,
    0x1.6e8056ef6bbb0p-5, 0x1.c55d2ab9f9298p-5, 0x1.126ee85494750p-4, 0x1.466425c4490e8p-4,
    0x1.7e6ec1249c920p-4, 0x1.ba6cb32af6878p-4, 0x1.fa398e744e5c8p-4, 0x1.1ed74ad21da78p-3,
    0x1.425169759a0fap-3, 0x1.67759872e97dcp-3, 0x1.8e2d4a630987ap-3, 0x1.b660fcdb56f02p-3,
    0x1.dff846b3fe198p-3, 0x1.056cf36d41e30p-2, 0x1.1b75e9d3b381ep-2, 0x1.3209a556c69b2p-2,
    0x1.491a707cef800p-2, 0x1.609a49dc9c49ap-2, 0x1.787aec9d48db2p-2, 0x1.90add92184df1p-2,
    0x1.a9245dd4a8ffcp-2, 0x1.c1cfa016e2ebbp-2, 0x1.daa0a5422d4a6p-2, 0x1.f3885bc2b9a1ep-2,
    0x1.063bd21ea32f1p-1, 0x1.12afad5ee95adp-1, 0x1.1f182ff48e8a2p-1, 0x1.2b6dd115ab802p-1,
    0x1.37a9136f3d907p-1, 0x1.43c289b15b927p-1, 0x1.4fb2db11b1db3p-1, 0x1.5b72c7c188400p-1,
    0x1.66fb2d549cb27p-1, 0x1.72450b16263f1p-1, 0x1.7d4986495f0e8p-1, 0x1.8801ee530079ap-1,
    0x1.9267c0c92a440p-1, 0x1.9c74ad673d9e2p-1, 0x1.a62299e345a09p-1, 0x1.af6ba5a2997c2p-1,
    0x1.b84a2d4b78962p-1, 0x1.c0b8ce3176347p-1, 0x1.c8b2699aa12f1p-1, 0x1.d03227db6c6dcp-1,
    0x1.d7337b4776de3p-1, 0x1.ddb222f56d716p-1, 0x1.e3aa2d54606d6p-1, 0x1.e917fa9109445p-1,
    0x1.edf83ec9ad2d8p-1, 0x1.f248040f9448ep-1, 0x1.f604ac35ac7d5p-1, 0x1.f92bf26dad55ep-1,
    0x1.fbbbecbb67d6dp-1, 0x1.fdb30d64642d4p-1, 0x1.ff1025593a766p-1, 0x1.ffd27488fba9ap-1,
};
static const double QM_GL64_WU[64] = {
    0x1.d379f1845dadfp-11, 0x1.0fc7ac3ac3b55p-9, 0x1.aa46b24145aa3p-9, 0x1.21e400109d33cp-8,
    0x1.6df524de84deap-8, 0x1.b9283b35df8d9p-8, 0x1.01a7c0a5c98d9p-7, 0x1.261ef40a7a2d6p-7,
    0x1.49e391bd2143cp-7, 0x1.6cdfe10bba36ep-7, 0x1.8efea34684612p-7, 0x1.b02b2071c0c76p-7,
    0x1.d05133c3af946p-7, 0x1.ef5d57d53b4b8p-7, 0x1.069e593b92368p-6, 0x1.14ee9010d92e3p-6,
    0x1.22969f7b5c8bdp-6, 0x1.2f8e3ca7574e3p-6, 0x1.3bcd87e50de1ep-6, 0x1.474d117092830p-6,
    0x1.5205ddf5a36e2p-6, 0x1.5bf16accdf431p-6, 0x1.6509b1efb8dfcp-6, 0x1.6d492da0c2510p-6,
    0x1.74aadbc614fb9p-6, 0x1.7b2a40f3ccde2p-6, 0x1.80c36b24bdd21p-6, 0x1.8572f41fbb53dp-6,
    0x1.89360387fe3b9p-6, 0x1.8c0a5097676c0p-6, 0x1.8dee238192cdcp-6, 0x1.8ee0567ee2e5dp-6,
    0x1.8ee0567ee2e5dp-6, 0x1.8dee238192cdcp-6, 0x1.8c0a5097676c0p-6, 0x1.89360387fe3b9p-6,
    0x1.8572f41fbb53dp-6, 0x1.80c36b24bdd21p-6, 0x1.7b2a40f3ccde2p-6, 0x1.74aadbc614fb9p-6,
    0x1.6d492da0c2510p-6, 0x1.6509b1efb8dfcp-6, 0x1.5bf16accdf431p-6, 0x1.5205ddf5a36e2p-6,
    0x1.474d117092830p-6, 0x1.3bcd87e50de1ep-6, 0x1.2f8e3ca7574e3p-6, 0x1.22969f7b5c8bdp-6,
    0x1.14ee9010d92e3p-6, 0x1.069e593b92368p-6, 0x1.ef5d57d53b4b8p-7, 0x1.d05133c3af946p-7,
    0x1.b02b2071c0c76p-7, 0x1.8efea34684612p-7, 0x1.6cdfe10bba36ep-7, 0x1.49e391bd2143cp-7,
    0x1.261ef40a7a2d6p-7, 0x1.01a7c0a5c98d9p-7, 0x1.b9283b35df8d9p-8, 0x1.6df524de84deap-8,
    0x1.21e400109d33cp-8, 0x1.aa46b24145aa3p-9, 0x1.0fc7ac3ac3b55p-9, 0x1.d379f1845dadfp-11,
};

/* ---------------------------------------------------------------------------
 * DiDonato-Morris TOMS 708 special-function stack (port of _special.py).
 * ------------------------------------------------------------------------- */

/* Binet/Stirling remainder log Gamma(u) - ((u - 0.5) log u - u + 0.5 log(2 pi))
 * for u >= 10. */
static double qm_stirling_corr(double u)
{
    double inv = 1.0 / u;
    double inv2 = inv * inv;
    return inv * (1.0 / 12.0 + inv2 * (-1.0 / 360.0 + inv2 * (1.0 / 1260.0 +
        inv2 * (-1.0 / 1680.0 + inv2 * (1.0 / 1188.0 - inv2 * (691.0 / 360360.0))))));
}

/* Cancellation-free log(1 + t) - t. */
static double qm_log1p_minus_x(double t)
{
    if (fabs(t) < 0.15) {
        double total = 0.0;
        double pow_t = -t * t;
        int k;
        for (k = 2; k < 28; k++) {
            double term = pow_t / (double)k;
            total += term;
            if (fabs(term) <= fabs(total) * 1e-16) break;
            pow_t *= -t;
        }
        return total;
    }
    return log1p(t) - t;
}

/* Cancellation-free log(1 / B(a, b)) = qm_lgamma(a + b) - qm_lgamma(a) - qm_lgamma(b). */
static double qm_log_beta_inv(double a, double b)
{
    if (a < 10.0 && b < 10.0) {
        return qm_lgamma(a + b) - qm_lgamma(a) - qm_lgamma(b);
    }
    if (a >= 10.0 && b >= 10.0) {
        double ab = a + b;
        double p = a / ab;
        double q = b / ab;
        double pref = 0.5 * log((a * b) / (2.0 * QM_PI * ab));
        double corr = qm_stirling_corr(ab) - qm_stirling_corr(a) - qm_stirling_corr(b);
        return pref + corr - a * log(p) - b * log(q);
    }
    if (a >= 10.0) {
        double r = b / a;
        double lg_diff = (b - 0.5) * log1p(r) + a * qm_log1p_minus_x(r) +
            qm_stirling_corr(a + b) - qm_stirling_corr(a);
        return lg_diff - qm_lgamma(b) + b * log(a);
    }
    {
        double r = a / b;
        double lg_diff = (a - 0.5) * log1p(r) + b * qm_log1p_minus_x(r) +
            qm_stirling_corr(a + b) - qm_stirling_corr(b);
        return lg_diff - qm_lgamma(a) + a * log(b);
    }
}

/* Cancellation-free log(z^a * w^b / B(a, b)) for z > 0, w = 1 - z > 0. */
static double qm_log_beta_term(double a, double b, double z, double w)
{
    double log_z = (z < 0.5) ? log(z) : log1p(-w);
    double log_w = (w < 0.5) ? log(w) : log1p(-z);

    if (a < 10.0 && b < 10.0) {
        return qm_lgamma(a + b) - qm_lgamma(a) - qm_lgamma(b) + a * log_z + b * log_w;
    }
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
        double corr = qm_stirling_corr(ab) - qm_stirling_corr(a) - qm_stirling_corr(b);
        return pref + corr + term_a + term_b;
    }
    if (a >= 10.0) {
        double r = b / a;
        double lg_diff = (b - 0.5) * log1p(r) + a * qm_log1p_minus_x(r) +
            qm_stirling_corr(a + b) - qm_stirling_corr(a);
        double aw = a * w;
        double log_aw = (aw > 0.0 && isfinite(aw)) ? log(aw) : (log(a) + log_w);
        return lg_diff - qm_lgamma(b) + a * log_z + b * log_aw;
    }
    {
        double r = a / b;
        double lg_diff = (a - 0.5) * log1p(r) + b * qm_log1p_minus_x(r) +
            qm_stirling_corr(a + b) - qm_stirling_corr(b);
        double bz = b * z;
        double log_bz = (bz > 0.0 && isfinite(bz)) ? log(bz) : (log(b) + log_z);
        return lg_diff - qm_lgamma(a) + b * log_w + a * log_bz;
    }
}

/* DiDonato & Morris (1992, TOMS 708) BASYM uniform asymptotic expansion. */
static double qm_beta_basym_scalar(double a, double b, double z, double w, double lam)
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
    double f = py_max(-(t_a + t_b), 0.0);
    double h, r0, r1, w0, z0, bcorr, j0, j1, total, s, h2, hn, w_pow, z_pow;
    double a_c[22], b_c[22], c_c[22], d_c[22];
    int n, i, m, j;

    if (f > 750.0) return 0.0;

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
        j0 = (0.5 / z0) * (1.0 - inv2 * (1.0 - 3.0 * inv2 * (1.0 - 5.0 * inv2 *
            (1.0 - 7.0 * inv2))));
    }
    j1 = 0.5;

    for (i = 0; i <= 21; i++) {
        a_c[i] = 0.0; b_c[i] = 0.0; c_c[i] = 0.0; d_c[i] = 0.0;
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
        a_c[n - 1] = 2.0 * r0 * (1.0 + h * hn) / (double)(n + 2);
        s += hn;
        a_c[n] = 2.0 * r1 * s / (double)(n + 3);

        for (i = n; i < n + 2; i++) {
            double r = -0.5 * (double)(i + 1);
            double bsum, dsum;
            b_c[0] = r * a_c[0];
            for (m = 2; m <= i; m++) {
                int mmj;
                bsum = 0.0;
                for (j = 1; j < m; j++) {
                    mmj = m - j;
                    bsum += ((double)j * r - (double)mmj) * a_c[j - 1] * b_c[mmj - 1];
                }
                b_c[m - 1] = r * a_c[m - 1] + bsum / (double)m;
            }
            c_c[i - 1] = b_c[i - 1] / (double)(i + 1);
            dsum = 0.0;
            for (j = 1; j < i; j++) dsum += d_c[i - j - 1] * c_c[j - 1];
            d_c[i - 1] = -(dsum + c_c[i - 1]);
        }

        j0 = 0.5 * (double)(n - 1) * j0 + 0.5 * z_pow;
        z_pow *= z0;
        j1 = 0.5 * (double)n * j1 + 0.5 * z_pow;
        z_pow *= z0;

        w_pow *= w0;
        t0 = d_c[n - 1] * w_pow * j0;
        w_pow *= w0;
        t1 = d_c[n] * w_pow * j1;
        total += t0 + t1;
        if (fabs(t0) + fabs(t1) <= 1e-16 * fabs(total)) break;
    }

    if (total <= 0.0) return 0.0;
    {
        double log_val = -f - bcorr + log(total) - QM_HALF_LOG_PI;
        if (log_val <= -745.0) return 0.0;
        return py_min(1.0, py_max(0.0, exp(log_val)));
    }
}

/* DiDonato & Morris (1992, TOMS 708) BFRAC continued fraction for
 * I_x(a, b) / (x^a y^b / B(a, b)). */
static double qm_bfrac_scalar(double a, double b, double x, double y, double lam)
{
    double c = 1.0 + lam;
    double c0 = b / a;
    double c1 = 1.0 + 1.0 / a;
    double yp1 = y + 1.0;
    double n = 0.0, p = 1.0, s = a + 1.0;
    double an = 0.0, bn = 1.0, anp1 = 1.0, bnp1 = c / c1;
    double r = c1 / c;
    int iter;

    for (iter = 0; iter < 2000; iter++) {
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
        an = anp1; anp1 = an_next;
        bn = bnp1; bnp1 = bn_next;

        if (fabs(bnp1) > 1e100 || (bnp1 != 0.0 && fabs(bnp1) < 1e-100)) {
            double scale = 1.0 / bnp1;
            an *= scale;
            bn *= scale;
            anp1 *= scale;
            bnp1 = 1.0;
        }

        if (bnp1 == 0.0) break;
        r0 = r;
        r = anp1 / bnp1;
        if (fabs(r - r0) <= 1e-15 * fabs(r)) break;
    }
    return r;
}

/* Regularized incomplete beta I_z(a, b) using exact complement w = 1 - z.
 * Pass has_lam = 0 to compute lam = a * w - b * z internally (lam_in=None). */
static double qm_betainc_zw(double a, double b, double z, double w,
                            int has_lam, double lam_in)
{
    double lam;
    int use_basym = 0;
    double log_bt, r, log_res;

    if (z <= 0.0) return 0.0;
    if (w <= 0.0) return 1.0;
    lam = (has_lam && isfinite(lam_in)) ? lam_in : (a * w - b * z);
    if (a >= 100.0 && b >= 100.0) {
        if (lam >= 0.0) use_basym = (lam <= 0.5 * a) && (lam <= 0.5 * b);
        else use_basym = (-lam <= 0.5 * b) && (-lam <= 0.5 * a);
    }
    if (use_basym) {
        if (lam >= 0.0) return qm_beta_basym_scalar(a, b, z, w, lam);
        return 1.0 - qm_beta_basym_scalar(b, a, w, z, -lam);
    }
    log_bt = qm_log_beta_term(a, b, z, w);
    if (lam >= 0.0) {
        r = qm_bfrac_scalar(a, b, z, w, lam);
        if (!(r > 0.0)) return 0.0;
        log_res = log_bt + log(r);
        if (log_res > -745.0) return py_min(1.0, py_max(0.0, exp(log_res)));
        return 0.0;
    }
    r = qm_bfrac_scalar(b, a, w, z, -lam);
    if (!(r > 0.0)) return 1.0;
    log_res = log_bt + log(r);
    if (log_res > -745.0) return py_min(1.0, py_max(0.0, 1.0 - exp(log_res)));
    return 1.0;
}

/* Regularized lower/upper incomplete gamma (P(a, x), Q(a, x)). */
static void qm_gammainc_p_q_scalar(double a, double x, double *p_out, double *q_out)
{
    double mu, log_pref;

    if (isnan(a) || isnan(x) || a <= 0.0) {
        *p_out = QM_NAN; *q_out = QM_NAN;
        return;
    }
    if (x <= 0.0) { *p_out = 0.0; *q_out = 1.0; return; }
    if (isinf(x)) { *p_out = 1.0; *q_out = 0.0; return; }

    mu = (x - a) / a;
    if (a >= 10.0 && 0.5 * a <= x && x <= 1.5 * a) {
        double f_kl = py_max(-a * qm_log1p_minus_x(mu), 0.0);
        log_pref = -f_kl + 0.5 * log(a / (2.0 * QM_PI)) - qm_stirling_corr(a);
    } else {
        log_pref = -x + a * log(x) - qm_lgamma(a);
    }

    if (a >= 100.0 && fabs(mu) <= 0.5) {
        double f = py_max(-a * qm_log1p_minus_x(mu), 0.0);
        double sgn, w0, z0, bcorr, j0, j1, total, w_pow, z_pow, val, log_val;
        double a_c[22], b_c[22], c_c[22], d_c[22];
        int n, i, m, j;
        if (f > 750.0) {
            if (mu < 0.0) { *p_out = 0.0; *q_out = 1.0; }
            else { *p_out = 1.0; *q_out = 0.0; }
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
            j0 = (0.5 / z0) * (1.0 - inv2 * (1.0 - 3.0 * inv2 * (1.0 - 5.0 * inv2 *
                (1.0 - 7.0 * inv2))));
        }
        j1 = 0.5;
        for (i = 0; i <= 21; i++) {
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
            a_c[n - 1] = 2.0 / (double)(n + 2);
            a_c[n] = 2.0 * sgn / (double)(n + 3);
            for (i = n; i < n + 2; i++) {
                double r = -0.5 * (double)(i + 1);
                double bsum, dsum;
                b_c[0] = r * a_c[0];
                for (m = 2; m <= i; m++) {
                    int mmj;
                    bsum = 0.0;
                    for (j = 1; j < m; j++) {
                        mmj = m - j;
                        bsum += ((double)j * r - (double)mmj) * a_c[j - 1] * b_c[mmj - 1];
                    }
                    b_c[m - 1] = r * a_c[m - 1] + bsum / (double)m;
                }
                c_c[i - 1] = b_c[i - 1] / (double)(i + 1);
                dsum = 0.0;
                for (j = 1; j < i; j++) dsum += d_c[i - j - 1] * c_c[j - 1];
                d_c[i - 1] = -(dsum + c_c[i - 1]);
            }
            j0 = 0.5 * (double)(n - 1) * j0 + 0.5 * z_pow;
            z_pow *= z0;
            j1 = 0.5 * (double)n * j1 + 0.5 * z_pow;
            z_pow *= z0;
            w_pow *= w0;
            t0 = d_c[n - 1] * w_pow * j0;
            w_pow *= w0;
            t1 = d_c[n] * w_pow * j1;
            total += t0 + t1;
            if (fabs(t0) + fabs(t1) <= 1e-16 * fabs(total)) break;
        }
        if (total <= 0.0) val = 0.0;
        else {
            log_val = -f - bcorr + log(total) - QM_HALF_LOG_PI;
            val = (log_val > -745.0) ? py_min(1.0, py_max(0.0, exp(log_val))) : 0.0;
        }
        if (mu <= 0.0) { *p_out = val; *q_out = 1.0 - val; }
        else { *p_out = 1.0 - val; *q_out = val; }
        return;
    }

    if (x < a + 1.0) {
        double ap = a;
        double term = 1.0 / a;
        double total = term;
        double log_p, p_val;
        int iter;
        for (iter = 0; iter < 1000; iter++) {
            ap += 1.0;
            term *= x / ap;
            total += term;
            if (fabs(term) <= fabs(total) * 1e-15) break;
        }
        log_p = log_pref + log(total);
        p_val = (log_p > -745.0) ? py_min(1.0, py_max(0.0, exp(log_p))) : 0.0;
        *p_out = p_val;
        *q_out = 1.0 - p_val;
        return;
    }

    {
        const double fpmin = 1e-300;
        double b_cf = x + 1.0 - a;
        double c_cf = 1.0 / fpmin;
        double d_cf = (fabs(b_cf) >= fpmin) ? 1.0 / b_cf : 1.0 / fpmin;
        double h_cf = d_cf;
        double log_q, q_val;
        int i;
        for (i = 1; i <= 1000; i++) {
            double an = -(double)i * ((double)i - a);
            double delta;
            b_cf += 2.0;
            d_cf = an * d_cf + b_cf;
            if (fabs(d_cf) < fpmin) d_cf = fpmin;
            c_cf = b_cf + an / c_cf;
            if (fabs(c_cf) < fpmin) c_cf = fpmin;
            d_cf = 1.0 / d_cf;
            delta = d_cf * c_cf;
            h_cf *= delta;
            if (fabs(delta - 1.0) < 1e-15) break;
        }
        log_q = log_pref + log(py_max(h_cf, fpmin));
        q_val = (log_q > -745.0) ? py_min(1.0, py_max(0.0, exp(log_q))) : 0.0;
        *p_out = 1.0 - q_val;
        *q_out = q_val;
    }
}

/* Exact scalar F(d1, d2) survival function P(F >= x) in pure stdlib math. */
static double qm_f_sf_scalar(double x, double d1, double d2)
{
    double a, b, log_r;

    if (isnan(x) || isnan(d1) || isnan(d2) || d1 <= 0.0 || d2 <= 0.0) return QM_NAN;
    if (x <= 0.0) return 1.0;
    if (isinf(x)) return 0.0;
    if (isinf(d2)) {
        double p, q;
        if (isinf(d1)) {
            if (x > 1.0) return 0.0;
            if (x < 1.0) return 1.0;
            return 0.5;
        }
        qm_gammainc_p_q_scalar(0.5 * d1, 0.5 * d1 * x, &p, &q);
        return q;
    }
    if (isinf(d1)) {
        double p, q;
        qm_gammainc_p_q_scalar(0.5 * d2, 0.5 * d2 / x, &p, &q);
        return p;
    }

    a = 0.5 * d2;
    b = 0.5 * d1;
    log_r = log(d1) - log(d2) + log(x);

    if (log_r > 690.0) {
        double log_p = qm_log_beta_inv(a, b) - a * log_r - log(a);
        if (log_p >= 0.0) return 1.0;
        if (log_p > -745.0) return py_min(1.0, py_max(0.0, exp(log_p)));
        return 0.0;
    }
    if (log_r < -690.0) {
        double log_q = qm_log_beta_inv(b, a) + b * log_r - log(b);
        if (log_q > -54.0) return py_min(1.0, py_max(0.0, 1.0 - exp(log_q)));
        return 1.0;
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
        lam_exact = (0.5 <= x && x <= 2.0) ? (z * b * (x - 1.0)) : (a * w - b * z);
        return qm_betainc_zw(a, b, z, w, 1, lam_exact);
    }
}

/* Exact chi-square survival function P(chi2_df >= x) = Q(df / 2, x / 2). */
static double qm_chi2_sf_scalar(double x, double df)
{
    double p, q;
    if (isnan(x) || isnan(df) || df <= 0.0) return QM_NAN;
    if (x <= 0.0) return 1.0;
    if (isinf(x)) return 0.0;
    if (isinf(df)) return 1.0;
    qm_gammainc_p_q_scalar(0.5 * df, 0.5 * x, &p, &q);
    return q;
}

/* Accurate log P(F(df1, df2) >= x), handling deep right tails and huge x. */
static double qm_f_log_sf_scalar(double x, double df1, double df2)
{
    double p, a, b;

    if (!isfinite(x)) return (x > 0.0) ? -QM_INF : 0.0;
    if (x <= 0.0) return 0.0;
    if (isinf(df2) || df2 > 1e12) {
        double log_y, y;
        p = (x < 1e300 / py_max(df1, 1.0)) ? qm_chi2_sf_scalar(x * df1, df1) : 0.0;
        if (p > 1e-290) return log(p);
        log_y = log(df1) + log(x);
        y = (log_y < 700.0) ? exp(log_y) : QM_INF;
        a = 0.5 * df1;
        return (a - 1.0) * (log_y - log(2.0)) - 0.5 * y - qm_lgamma(a);
    }
    p = (x < 1e290) ? qm_f_sf_scalar(x, df1, df2) : 0.0;
    if (p > 1e-290) return log(p);
    a = 0.5 * df1;
    b = 0.5 * df2;
    {
        double log_d2 = log(df2);
        double log_t = log(df1) + log(x);
        double log_denom, log_z, log_w, z, w;
        if (log_t >= log_d2) log_denom = log_t + log1p(exp(log_d2 - log_t));
        else log_denom = log_d2 + log1p(exp(log_t - log_d2));
        log_z = log_d2 - log_denom;
        log_w = log_t - log_denom;
        z = (log_z > -700.0) ? exp(log_z) : 0.0;
        w = (log_w > -700.0) ? exp(log_w) : 0.0;
        if (z > 1e-290 && w > 1e-290) {
            double lam = b * w - a * z;
            if (lam >= 0.0) {
                double r_cf = qm_bfrac_scalar(b, a, z, w, lam);
                if (r_cf > 0.0 && isfinite(r_cf)) {
                    return qm_log_beta_term(b, a, z, w) + log(r_cf);
                }
            }
        }
        {
            double log_b_inv = qm_lgamma(a + b) - qm_lgamma(a) - qm_lgamma(b);
            return log_b_inv + b * log_z + a * log_w - log(b);
        }
    }
}

/* Invert regularized incomplete beta I_z(a, b) = p for z in (0, 1) to ~1e-12. */
static double qm_qbeta_scalar(double p, double a, double b)
{
    double lo, hi, z, log_b_inv;
    int iter;
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return 1.0;
    lo = 0.0;
    hi = 1.0;
    z = a / (a + b);
    log_b_inv = qm_lgamma(a + b) - qm_lgamma(a) - qm_lgamma(b);
    for (iter = 0; iter < 60; iter++) {
        double cdf = qm_betainc_zw(a, b, z, 1.0 - z, 0, 0.0);
        double err = cdf - p;
        if (err < 0.0) lo = z;
        else hi = z;
        if (fabs(err) <= 1e-12 * py_max(py_max(p, 1.0 - p), 1e-12) ||
            (hi - lo) <= 1e-13 * py_max(z, 1e-12)) {
            break;
        }
        if (1e-15 < z && z < 1.0 - 1e-15) {
            double lp = log_b_inv + (a - 1.0) * log(z) + (b - 1.0) * log1p(-z);
            if (-600.0 < lp && lp < 600.0) {
                double zn = z - err / exp(lp);
                if (lo < zn && zn < hi) {
                    z = zn;
                    continue;
                }
            }
        }
        z = 0.5 * (lo + hi);
    }
    return z;
}

/* Invert regularized lower incomplete gamma P(a, y) = p for y > 0. */
static double qm_qgamma_scalar(double p, double a)
{
    double y, lo, hi, lg_a, z;
    int iter;
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return QM_INF;
    y = py_max(a, 0.5);
    lo = 0.0;
    hi = y;
    while (1) {
        double pp, qq;
        qm_gammainc_p_q_scalar(a, hi, &pp, &qq);
        if (!(pp < p)) break;
        lo = hi;
        hi *= 2.0;
        if (hi > 1e12) break;
    }
    if (lo == 0.0) {
        while (1) {
            double pp, qq;
            qm_gammainc_p_q_scalar(a, y, &pp, &qq);
            if (!(pp > p) || !(y > 1e-15)) break;
            hi = y;
            y *= 0.5;
        }
        lo = y;
    }
    lg_a = qm_lgamma(a);
    z = 0.5 * (lo + hi);
    for (iter = 0; iter < 60; iter++) {
        double pp, qq, err, lp;
        qm_gammainc_p_q_scalar(a, z, &pp, &qq);
        err = pp - p;
        if (err < 0.0) lo = z;
        else hi = z;
        if (fabs(err) <= 1e-12 * py_max(py_max(p, 1.0 - p), 1e-12) ||
            (hi - lo) <= 1e-13 * py_max(z, 1e-12)) {
            break;
        }
        if (z > 1e-30) {
            lp = (a - 1.0) * log(z) - z - lg_a;
            if (-600.0 < lp && lp < 600.0) {
                double zn = z - err / exp(lp);
                if (lo < zn && zn < hi) {
                    z = zn;
                    continue;
                }
            }
        }
        z = 0.5 * (lo + hi);
    }
    return z;
}

/* Exact quantile of F(df1, df2) at lower-tail probability p in (0, 1). */
static double qm_qf_scalar(double p, double df1, double df2)
{
    double z;
    if (isinf(df2) || df2 > 1e12) {
        return 2.0 * qm_qgamma_scalar(p, 0.5 * df1) / df1;
    }
    z = qm_qbeta_scalar(p, 0.5 * df1, 0.5 * df2);
    return (df2 / df1) * (z / py_max(1.0 - z, 1e-300));
}

/* ---------------------------------------------------------------------------
 * Scalar digamma / trigamma (per-element ports of the vectorized numpy
 * reference implementations in _special.py).
 * ------------------------------------------------------------------------- */
static const double QM_DIGAMMA_X0_HI = 1.4616321449683622;
static const double QM_DIGAMMA_X0_LO = 9.549995429965697e-17;

static double qm_digamma_scalar(double x)
{
    static const double coeffs[21] = {
        0.9676722454476212, -0.4427631689835921, 0.258499760955651,
        -0.16394270544240652, 0.10782405069126237, -0.07219956125645471,
        0.04880428816414311, -0.03316112647484736, 0.022597648232218104,
        -0.01542476590494896, 0.010538791616612175, -0.007204534386356869,
        0.004926781395729853, -0.003369801655439328, 0.002305126326734928,
        -0.0015769367714301972, 0.0010788252019162967, -0.0007380709389960052,
        0.000504953265834602, -0.0003454680251063077, 0.00023635601564027053
    };
    int bad = (!isfinite(x)) || (x <= 0.0);
    int near_root = (!bad) && (x >= 1.25) && (x <= 1.75);
    double xs = (bad || near_root) ? 12.0 : x;
    double acc = 0.0;
    double inv, inv2, res;
    int it, i;

    for (it = 0; it < 16; it++) {
        if (!(xs < 12.0)) break;
        acc -= 1.0 / xs;
        xs += 1.0;
    }
    inv = 1.0 / xs;
    inv2 = inv * inv;
    res = acc + log(xs) - 0.5 * inv -
        inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 -
        inv2 * (1.0 / 240.0 - inv2 / 132.0))));
    if (near_root) {
        double dx = (x - QM_DIGAMMA_X0_HI) - QM_DIGAMMA_X0_LO;
        double p_val = 0.0;
        for (i = 20; i >= 0; i--) p_val = p_val * dx + coeffs[i];
        res = p_val * dx;
    }
    if (bad) {
        if (isinf(x) && x > 0.0) res = QM_INF;
        else res = QM_NAN;
    }
    return res;
}

static double qm_trigamma_scalar(double x)
{
    int bad = (!isfinite(x)) || (x <= 0.0);
    double xs = bad ? 12.0 : x;
    double acc = 0.0;
    double inv, inv2, res;
    int it;

    for (it = 0; it < 16; it++) {
        double t;
        if (!(xs < 12.0)) break;
        t = xs * xs;
        acc += 1.0 / t;
        xs += 1.0;
    }
    inv = 1.0 / xs;
    inv2 = inv * inv;
    res = acc + inv * (1.0 + 0.5 * inv + inv2 * (1.0 / 6.0 + inv2 *
        (-1.0 / 30.0 + inv2 * (1.0 / 42.0 + inv2 * (-1.0 / 30.0 +
        inv2 * (5.0 / 66.0))))));
    if (bad) {
        if (isinf(x) && x > 0.0) res = 0.0;
        else res = QM_NAN;
    }
    return res;
}

/* ---------------------------------------------------------------------------
 * Scalar two-sided Student-t survival (port of _special.t_sf_two_sided scalar
 * path) and its vectorized-element mirror used by the TREAT batch kernel.
 * ------------------------------------------------------------------------- */
static double qm_t_sf_two_sided_scalar(double t, double df)
{
    double at;
    if (isnan(t) || isnan(df) || df <= 0.0) return QM_NAN;
    at = fabs(t);
    if (at == 0.0) return 1.0;
    if (isinf(at)) return 0.0;
    if (isinf(df)) return erfc(at * QM_INV_SQRT_2);
    if (at > 1e150) {
        double log_ratio = log(df) - 2.0 * log(at);
        if (log_ratio > 40.0) return 0.0;
        if (log_ratio < -40.0) {
            double a = 0.5 * df;
            double log_p = qm_log_beta_inv(a, 0.5) + a * log_ratio - log(a);
            if (log_p >= 0.0) return 1.0;
            if (log_p > -745.0) return py_min(1.0, py_max(0.0, exp(log_p)));
            return 0.0;
        }
        {
            double z, w;
            if (log_ratio >= 0.0) {
                double e_neg = exp(-log_ratio);
                z = 1.0 / (1.0 + e_neg);
                w = e_neg / (1.0 + e_neg);
            } else {
                double e_pos = exp(log_ratio);
                z = e_pos / (1.0 + e_pos);
                w = 1.0 / (1.0 + e_pos);
            }
            return qm_betainc_zw(0.5 * df, 0.5, z, w, 0, 0.0);
        }
    }
    return qm_f_sf_scalar(at * at, 1.0, df);
}

/* Elementwise mirror of the *vectorized* numpy t_sf_two_sided path (which
 * routes |t| > 1e150 elements through the scalar function and everything else
 * through _f_sf_scalar(t^2, 1, df)). */
static double qm_t_sf_two_sided_vec_element(double t, double df)
{
    double at = fabs(t);
    int huge = isfinite(at) && (at > 1e150) && isfinite(df) && (df > 0.0);
    double t2 = huge ? 0.0 : at * at;
    double out = qm_f_sf_scalar(t2, 1.0, df);
    if (huge) out = qm_t_sf_two_sided_scalar(t, df);
    return out;
}
/* ---------------------------------------------------------------------------
 * Phipson-Smyth (2016) robust EB machinery (port of huber_nb.py).
 * ------------------------------------------------------------------------- */

/* Exact mean and variance of Winsorized log(F(df1, df2)) with tail
 * probabilities (p_lo, p_hi), via log-coordinate 64-point Gauss-Legendre
 * quadrature (port of _winsorized_log_f_moments). */
static void qm_winsorized_log_f_moments(double df1, double df2,
                                         double p_lo, double p_hi,
                                         double *m_out, double *v_out)
{
    const double eps_p = 1e-12;
    double p_lo_eff = py_max(p_lo, eps_p);
    double p_hi_eff = py_max(p_hi, eps_p);
    double m, v;
    int i;

    if (isinf(df2) || df2 > 1e12) {
        double a = 0.5 * df1;
        double y_lo = py_max(qm_qgamma_scalar(p_lo_eff, a), 1e-300);
        double y_hi = py_min(py_max(qm_qgamma_scalar(1.0 - p_hi_eff, a),
                                    y_lo * (1.0 + 1e-12)), 1e12);
        double ly_lo = log(y_lo);
        double ly_hi = log(y_hi);
        double log_2_df1 = log(2.0 / df1);
        double lg_a = qm_lgamma(a);
        double ly_nodes[64], y_nodes[64], log_f[64], log_pdf[64], w[64], prod[64];
        double z_lo, z_hi, t_lo, t_hi;

        for (i = 0; i < 64; i++) {
            ly_nodes[i] = ly_lo + (ly_hi - ly_lo) * QM_GL64_U[i];
            y_nodes[i] = exp(ly_nodes[i]);
            log_f[i] = ly_nodes[i] + log_2_df1;
            log_pdf[i] = a * ly_nodes[i] - y_nodes[i] - lg_a;
            w[i] = (ly_hi - ly_lo) * QM_GL64_WU[i] *
                exp(qm_clip(log_pdf[i], -740.0, 700.0));
            prod[i] = w[i] * log_f[i];
        }
        z_lo = ly_lo + log_2_df1;
        z_hi = ly_hi + log_2_df1;
        m = qm_pairwise_sum(prod, 64);
        if (p_lo > 0.0) m += z_lo * p_lo;
        if (p_hi > 0.0) m += z_hi * p_hi;
        for (i = 0; i < 64; i++) {
            double t = log_f[i] - m;
            prod[i] = w[i] * (t * t);
        }
        v = qm_pairwise_sum(prod, 64);
        if (p_lo > 0.0) {
            t_lo = z_lo - m;
            v += (t_lo * t_lo) * p_lo;
        }
        if (p_hi > 0.0) {
            t_hi = z_hi - m;
            v += (t_hi * t_hi) * p_hi;
        }
        *m_out = m;
        *v_out = v;
        return;
    }

    {
        double a = 0.5 * df1;
        double b = 0.5 * df2;
        double z_lo = py_min(py_max(qm_qbeta_scalar(p_lo_eff, a, b), 1e-15),
                             1.0 - 1e-15);
        double z_hi = py_min(py_max(qm_qbeta_scalar(1.0 - p_hi_eff, a, b), z_lo),
                             1.0 - 1e-15);
        double t_lo = log(z_lo) - log1p(-z_lo);
        double t_hi = log(z_hi) - log1p(-z_hi);
        double log_b_inv = qm_lgamma(a + b) - qm_lgamma(a) - qm_lgamma(b);
        double log_ratio = log(df2 / df1);
        double tn[64], log_z[64], log_1mz[64], log_pdf[64], w[64], log_fn[64], prod[64];
        double lf_lo, lf_hi, tt_lo, tt_hi;

        for (i = 0; i < 64; i++) {
            double la, lb;
            tn[i] = t_lo + (t_hi - t_lo) * QM_GL64_U[i];
            /* log(sigmoid(t)) = -logaddexp(0, -t); log(1 - sigmoid(t)) =
             * -logaddexp(0, t); logaddexp(0, x) = max + log1p(exp(min - max)) */
            la = py_max(0.0, -tn[i]);
            lb = py_min(0.0, -tn[i]);
            log_z[i] = -(la + log1p(exp(lb - la)));
            la = py_max(0.0, tn[i]);
            lb = py_min(0.0, tn[i]);
            log_1mz[i] = -(la + log1p(exp(lb - la)));
            log_pdf[i] = log_b_inv + a * log_z[i] + b * log_1mz[i];
            w[i] = (t_hi - t_lo) * QM_GL64_WU[i] *
                exp(qm_clip(log_pdf[i], -740.0, 700.0));
            log_fn[i] = log_ratio + tn[i];
            prod[i] = w[i] * log_fn[i];
        }
        lf_lo = log_ratio + t_lo;
        lf_hi = log_ratio + t_hi;
        m = qm_pairwise_sum(prod, 64);
        if (p_lo > 0.0) m += lf_lo * p_lo;
        if (p_hi > 0.0) m += lf_hi * p_hi;
        for (i = 0; i < 64; i++) {
            double t = log_fn[i] - m;
            prod[i] = w[i] * (t * t);
        }
        v = qm_pairwise_sum(prod, 64);
        if (p_lo > 0.0) {
            tt_lo = lf_lo - m;
            v += (tt_lo * tt_lo) * p_lo;
        }
        if (p_hi > 0.0) {
            tt_hi = lf_hi - m;
            v += (tt_hi * tt_hi) * p_hi;
        }
        *m_out = m;
        *v_out = v;
    }
}

/* Smyth (2004) §6.2 empirical Bayes scaled-F parameters (port of
 * smyth_eb_parameters).  Returns d0, prior_ratio, and d0_is_inf. */
static void qm_smyth_eb_parameters(const double *r, const double *df, int n,
                                   double prior_lo, double prior_hi,
                                   double *d0_out, double *s0_out, int *is_inf_out)
{
    double *half_d, *e_g, *tg;
    double mean_e, var_e, exp_var, excess_var, d0, log_s0, prior_ratio;
    int i;

    if (n < 2) {
        *d0_out = 1e6;
        *s0_out = 1.0;
        *is_inf_out = 1;
        return;
    }
    half_d = (double *)malloc((size_t)n * sizeof(double));
    e_g = (double *)malloc((size_t)n * sizeof(double));
    tg = (double *)malloc((size_t)n * sizeof(double));
    if (half_d == NULL || e_g == NULL || tg == NULL) {
        free(half_d); free(e_g); free(tg);
        *d0_out = QM_NAN; *s0_out = QM_NAN; *is_inf_out = 0;
        return;
    }
    for (i = 0; i < n; i++) {
        half_d[i] = 0.5 * df[i];
        e_g[i] = log(r[i]) - qm_digamma_scalar(half_d[i]) + log(half_d[i]);
        tg[i] = qm_trigamma_scalar(half_d[i]);
    }
    mean_e = qm_mean(e_g, n);
    var_e = qm_var_ddof1(e_g, n);
    exp_var = qm_mean(tg, n);
    excess_var = var_e - exp_var;
    free(half_d); free(e_g); free(tg);

    if (excess_var <= 2e-6) {
        prior_ratio = qm_clip(exp(mean_e), prior_lo, prior_hi);
        *d0_out = 1e6;
        *s0_out = prior_ratio;
        *is_inf_out = 1;
        return;
    }

    {
        const double D0_MIN = 1e-3;
        const double D0_MAX = 1e6;
        if (qm_trigamma_scalar(0.5 * D0_MIN) <= excess_var) {
            d0 = D0_MIN;
        } else if (qm_trigamma_scalar(0.5 * D0_MAX) >= excess_var) {
            d0 = D0_MAX;
        } else {
            double lo_l = log(D0_MIN);
            double hi_l = log(D0_MAX);
            int iter;
            for (iter = 0; iter < 48; iter++) {
                double mid_l = 0.5 * (lo_l + hi_l);
                double mid_d = exp(mid_l);
                if (qm_trigamma_scalar(0.5 * mid_d) > excess_var) lo_l = mid_l;
                else hi_l = mid_l;
            }
            d0 = exp(0.5 * (lo_l + hi_l));
        }
    }

    {
        double half_d0 = 0.5 * d0;
        log_s0 = mean_e + qm_digamma_scalar(half_d0) - log(half_d0);
    }
    prior_ratio = qm_clip(exp(log_s0), prior_lo, prior_hi);
    *d0_out = d0;
    *s0_out = prior_ratio;
    *is_inf_out = 0;
}

/* 1-based tie-averaged ascending ranks and tie-group IDs (port of
 * _tie_averaged_ranks).  grp_id values are contiguous 0..n_groups-1. */
static int qm_tie_averaged_ranks(const double *vals, int n, double rtol,
                                 double *ranks, int *grp_id)
{
    int *order = (int *)malloc((size_t)n * sizeof(int));
    int i, gid = 0;
    if (order == NULL) return -1;
    qm_stable_argsort(vals, n, order);
    i = 0;
    while (i < n) {
        int j = i + 1;
        double base = vals[order[i]];
        double tol = rtol * py_max(fabs(base), 1.0);
        double avg_r;
        int k;
        while (j < n && fabs(vals[order[j]] - base) <= tol) j++;
        avg_r = 0.5 * ((double)(i + 1) + (double)j);
        for (k = i; k < j; k++) {
            ranks[order[k]] = avg_r;
            grp_id[order[k]] = gid;
        }
        gid++;
        i = j;
    }
    free(order);
    return gid;
}

/* Solve log P(F_{df1, d} >= max_f) = log(0.5) on [1e-6, min(d_hi, 1e6)] by bisection. */
static double qm_solve_outlier_df2(double max_f, double df1, double d_hi)
{
    double lo_d = 1e-6;
    double hi_d = isfinite(d_hi) ? py_min(d_hi, 1e6) : 1e6;
    double target, f_lo, f_hi, lo_l, hi_l;
    int iter;
    if (!isfinite(max_f) || max_f <= 0.0 || hi_d <= lo_d) {
        return lo_d;
    }
    target = log(0.5);
    f_lo = qm_f_log_sf_scalar(max_f, df1, lo_d);
    if (!isfinite(f_lo) || f_lo <= target) {
        return lo_d;
    }
    f_hi = qm_f_log_sf_scalar(max_f, df1, hi_d);
    if (isfinite(f_hi) && f_hi >= target) {
        return hi_d;
    }
    lo_l = log(lo_d);
    hi_l = log(hi_d);
    for (iter = 0; iter < 52; iter++) {
        double mid_l = 0.5 * (lo_l + hi_l);
        double fm = qm_f_log_sf_scalar(max_f, df1, exp(mid_l));
        if (isfinite(fm) && fm > target) lo_l = mid_l;
        else hi_l = mid_l;
    }
    return exp(0.5 * (lo_l + hi_l));
}

/* Tie-grouped Pool Adjacent Violators (Barlow et al. 1972), non-decreasing as fstat decreases.
 * Returns 0 on success, 1 on allocation failure. */
static int qm_pava_monotone_desc_f(double *df2_io, const int *grp_id, int n, int n_groups)
{
    double *g_sum = NULL, *blk_val = NULL, *g_out = NULL;
    int *g_cnt = NULL, *g_inf = NULL, *blk_wt = NULL, *blk_cnt = NULL;
    int i, g, top = 0, pos, rc = 1;
    if (n <= 0 || n_groups <= 0) return 0;
    g_sum = (double *)calloc((size_t)n_groups, sizeof(double));
    g_cnt = (int *)calloc((size_t)n_groups, sizeof(int));
    g_inf = (int *)calloc((size_t)n_groups, sizeof(int));
    blk_val = (double *)malloc((size_t)n_groups * sizeof(double));
    blk_wt = (int *)malloc((size_t)n_groups * sizeof(int));
    blk_cnt = (int *)malloc((size_t)n_groups * sizeof(int));
    g_out = (double *)malloc((size_t)n_groups * sizeof(double));
    if (!g_sum || !g_cnt || !g_inf || !blk_val || !blk_wt || !blk_cnt || !g_out) {
        goto done;
    }
    for (i = 0; i < n; i++) {
        g = grp_id[i];
        g_cnt[g] += 1;
        if (isinf(df2_io[i])) g_inf[g] = 1;
        else g_sum[g] += df2_io[i];
    }
    for (g = n_groups - 1; g >= 0; g--) {
        int w = g_cnt[g];
        double val = g_inf[g] ? QM_INF : (g_sum[g] / (double)w);
        blk_val[top] = val;
        blk_wt[top] = w;
        blk_cnt[top] = 1;
        top++;
        while (top >= 2 && blk_val[top - 2] > blk_val[top - 1]) {
            double v1 = blk_val[top - 2], v2 = blk_val[top - 1];
            int w1 = blk_wt[top - 2], w2 = blk_wt[top - 1];
            int c1 = blk_cnt[top - 2], c2 = blk_cnt[top - 1];
            int w_tot = w1 + w2;
            blk_val[top - 2] = (isinf(v1) || isinf(v2))
                ? QM_INF
                : ((v1 * (double)w1 + v2 * (double)w2) / (double)w_tot);
            blk_wt[top - 2] = w_tot;
            blk_cnt[top - 2] = c1 + c2;
            top--;
        }
    }
    pos = n_groups - 1;
    for (i = 0; i < top; i++) {
        int k;
        for (k = 0; k < blk_cnt[i]; k++) {
            g_out[pos--] = blk_val[i];
        }
    }
    for (i = 0; i < n; i++) {
        df2_io[i] = g_out[grp_id[i]];
    }
    rc = 0;
done:
    free(g_sum); free(g_cnt); free(g_inf);
    free(blk_val); free(blk_wt); free(blk_cnt); free(g_out);
    return rc;
}

/* Core robust-EB fit; assumes every x[i] is finite and >= 0 and every
 * df[i] is finite and > 1e-6 (caller guarantees via the ok filter).
 * Returns 0 on success, 1 on allocation failure. */
static int qm_fit_f_dist_robustly_core(const double *x_in, const double *df_in,
                                       int n, double p_lo, double p_hi,
                                       double prior_lo, double prior_hi,
                                       double *d0_out, double *s02_out,
                                       double *df2_out, double *pout_out)
{
    double *x_arr = NULL, *df_arr = NULL, *x_eq = NULL, *z = NULL;
    double *fstat = NULL, *tail_p = NULL, *log_tail_p = NULL;
    double *ranks = NULL, *prob_not_out = NULL, *df2_shrunk = NULL;
    double *zwins = NULL, *zresid = NULL, *tmpd = NULL;
    int *grp_id = NULL, *idx_n = NULL;
    double med, d0_nr, s0_nr, df1_max, df1_min, ztrend, zwmean, zwvar;
    double m_inf, v_inf, d0, s02, ztrend_corr;
    int nr_is_inf, i, rc = 1;

    if (n <= 0) {
        *d0_out = QM_INF;
        *s02_out = 1.0;
        return 0;
    }

    x_arr = (double *)calloc((size_t)n, sizeof(double));
    df_arr = (double *)malloc((size_t)n * sizeof(double));
    x_eq = (double *)malloc((size_t)n * sizeof(double));
    z = (double *)malloc((size_t)n * sizeof(double));
    fstat = (double *)malloc((size_t)n * sizeof(double));
    tail_p = (double *)malloc((size_t)n * sizeof(double));
    log_tail_p = (double *)malloc((size_t)n * sizeof(double));
    ranks = (double *)malloc((size_t)n * sizeof(double));
    prob_not_out = (double *)malloc((size_t)n * sizeof(double));
    df2_shrunk = (double *)malloc((size_t)n * sizeof(double));
    zwins = (double *)malloc((size_t)n * sizeof(double));
    zresid = (double *)malloc((size_t)n * sizeof(double));
    tmpd = (double *)malloc((size_t)n * sizeof(double));
    grp_id = (int *)malloc((size_t)n * sizeof(int));
    idx_n = (int *)malloc((size_t)n * sizeof(int));
    if (x_arr == NULL || df_arr == NULL || x_eq == NULL || z == NULL ||
        fstat == NULL || tail_p == NULL || log_tail_p == NULL || ranks == NULL ||
        prob_not_out == NULL || df2_shrunk == NULL || zwins == NULL ||
        zresid == NULL || tmpd == NULL || grp_id == NULL || idx_n == NULL) {
        goto cleanup;
    }

    for (i = 0; i < n; i++) {
        x_arr[i] = x_in[i];
        df_arr[i] = py_max(df_in[i], 1.0);
    }

    med = qm_median(x_arr, n);
    if (!isfinite(med) || med <= 0.0) {
        *d0_out = QM_INF;
        *s02_out = 1.0;
        for (i = 0; i < n; i++) { df2_out[i] = QM_INF; pout_out[i] = 0.0; }
        rc = 0;
        goto cleanup;
    }
    for (i = 0; i < n; i++) x_arr[i] = py_max(x_arr[i], med * 1e-12);

    if (n < 3) {
        double d0s, s02s;
        int is_inf;
        qm_smyth_eb_parameters(x_arr, df_arr, n, prior_lo, prior_hi,
                               &d0s, &s02s, &is_inf);
        *d0_out = is_inf ? QM_INF : d0s;
        *s02_out = s02s;
        for (i = 0; i < n; i++) { df2_out[i] = *d0_out; pout_out[i] = 0.0; }
        rc = 0;
        goto cleanup;
    }

    qm_smyth_eb_parameters(x_arr, df_arr, n, prior_lo, prior_hi,
                           &d0_nr, &s0_nr, &nr_is_inf);

    if (p_lo < 1.0 / (double)n && p_hi < 1.0 / (double)n) {
        *d0_out = nr_is_inf ? QM_INF : d0_nr;
        *s02_out = s0_nr;
        for (i = 0; i < n; i++) { df2_out[i] = *d0_out; pout_out[i] = 0.0; }
        rc = 0;
        goto cleanup;
    }

    df1_max = df_arr[0];
    df1_min = df_arr[0];
    for (i = 1; i < n; i++) {
        if (df_arr[i] > df1_max) df1_max = df_arr[i];
        if (df_arr[i] < df1_min) df1_min = df_arr[i];
    }
    memcpy(x_eq, x_arr, (size_t)n * sizeof(double));

    /* Heterogeneous-df1 mapping onto the max-df1 F reference (port of the
     * df1_max != df1_min branch). */
    if ((df1_max - df1_min) > 1e-6 * py_max(df1_max, 1.0)) {
        double d2_map = nr_is_inf ? QM_INF : d0_nr;
        double s0_denom = py_max(s0_nr, 1e-30);
        int n_need = 0;
        for (i = 0; i < n; i++) {
            if (df_arr[i] < (df1_max - 1e-9)) idx_n[n_need++] = i;
        }
        if (n_need > 0) {
            double *f_orig = (double *)malloc((size_t)n * sizeof(double));
            double *p_up = (double *)malloc((size_t)n_need * sizeof(double));
            double *f_mapped = (double *)malloc((size_t)n_need * sizeof(double));
            double *lf_grid = (double *)malloc(256 * sizeof(double));
            double *f_grid = (double *)malloc(256 * sizeof(double));
            double *sf_grid = (double *)malloc(256 * sizeof(double));
            double *sf_inc = (double *)malloc(256 * sizeof(double));
            double *lf_rev = (double *)malloc(256 * sizeof(double));
            double *log_sf_inc = (double *)malloc(256 * sizeof(double));
            double *cdf_grid = (double *)malloc(256 * sizeof(double));
            double *log_cdf_grid = (double *)malloc(256 * sizeof(double));
            if (f_orig == NULL || p_up == NULL || f_mapped == NULL ||
                lf_grid == NULL || f_grid == NULL || sf_grid == NULL ||
                sf_inc == NULL || lf_rev == NULL || log_sf_inc == NULL ||
                cdf_grid == NULL || log_cdf_grid == NULL) {
                free(f_orig); free(p_up); free(f_mapped); free(lf_grid);
                free(f_grid); free(sf_grid); free(sf_inc); free(lf_rev);
                free(log_sf_inc); free(cdf_grid); free(log_cdf_grid);
                goto cleanup;
            }
            for (i = 0; i < n; i++) f_orig[i] = x_arr[i] / s0_denom;
            for (i = 0; i < n_need; i++) {
                int g = idx_n[i];
                if (isinf(d2_map)) {
                    p_up[i] = qm_chi2_sf_scalar(f_orig[g] * df_arr[g], df_arr[g]);
                } else {
                    p_up[i] = qm_f_sf_scalar(f_orig[g], df_arr[g], d2_map);
                }
            }
            {
                double q_lo_g = qm_qf_scalar(1e-12, df1_max, d2_map);
                double q_hi_g = qm_qf_scalar(1.0 - 1e-12, df1_max, d2_map);
                qm_linspace(log(py_max(q_lo_g, 1e-30)),
                            log(py_max(q_hi_g, 1e-20)), 256, lf_grid);
            }
            for (i = 0; i < 256; i++) {
                f_grid[i] = exp(lf_grid[i]);
                if (isinf(d2_map)) sf_grid[i] = qm_chi2_sf_scalar(f_grid[i] * df1_max, df1_max);
                else sf_grid[i] = qm_f_sf_scalar(f_grid[i], df1_max, d2_map);
                cdf_grid[i] = qm_clip(1.0 - sf_grid[i], 1e-300, 1.0);
                log_cdf_grid[i] = log(cdf_grid[i]);
            }
            for (i = 0; i < 256; i++) {
                sf_inc[i] = sf_grid[255 - i];
                lf_rev[i] = lf_grid[255 - i];
                log_sf_inc[i] = log(py_max(sf_inc[i], 1e-300));
            }
            for (i = 0; i < n_need; i++) {
                int g = idx_n[i];
                if (p_up[i] <= 0.5) {
                    if (p_up[i] >= sf_inc[0]) {
                        f_mapped[i] = exp(qm_interp(log(p_up[i]), log_sf_inc, lf_rev, 256));
                    } else {
                        double lt_target = qm_f_log_sf_scalar(f_orig[g], df_arr[g], d2_map);
                        double lo_b = lf_grid[255];
                        double hi_b = lf_grid[255] + 2.0;
                        int iter;
                        while (qm_f_log_sf_scalar(exp(hi_b), df1_max, d2_map) > lt_target &&
                               hi_b < 500.0) {
                            lo_b = hi_b;
                            hi_b += 4.0;
                        }
                        for (iter = 0; iter < 40; iter++) {
                            double mid_b = 0.5 * (lo_b + hi_b);
                            if (qm_f_log_sf_scalar(exp(mid_b), df1_max, d2_map) > lt_target)
                                lo_b = mid_b;
                            else
                                hi_b = mid_b;
                        }
                        f_mapped[i] = exp(0.5 * (lo_b + hi_b));
                    }
                } else {
                    double cdf_sub = qm_clip(1.0 - p_up[i], cdf_grid[0], 0.5);
                    f_mapped[i] = exp(qm_interp(log(cdf_sub), log_cdf_grid, lf_grid, 256));
                }
                x_eq[g] = f_mapped[i] * s0_nr;
            }
            free(f_orig); free(p_up); free(f_mapped); free(lf_grid);
            free(f_grid); free(sf_grid); free(sf_inc); free(lf_rev);
            free(log_sf_inc); free(cdf_grid); free(log_cdf_grid);
        }
    }

    /* z = log(x_eq); trimmed trend; winsorised residual moments. */
    for (i = 0; i < n; i++) z[i] = log(x_eq[i]);
    memcpy(tmpd, z, (size_t)n * sizeof(double));
    qm_sort_ascending(tmpd, n);
    {
        int k_trim = (int)floor(p_hi * (double)n);
        if (2 * k_trim < n) ztrend = qm_mean(tmpd + k_trim, n - 2 * k_trim);
        else ztrend = qm_mean(tmpd, n);
    }
    for (i = 0; i < n; i++) zresid[i] = z[i] - ztrend;
    {
        double q_lo = qm_quantile_linear(zresid, n, p_lo);
        double q_hi = qm_quantile_linear(zresid, n, 1.0 - p_hi);
        for (i = 0; i < n; i++) zwins[i] = qm_clip(zresid[i], q_lo, q_hi);
    }
    zwmean = qm_mean(zwins, n);
    zwvar = qm_var_ddof1(zwins, n);

    qm_winsorized_log_f_moments(df1_max, QM_INF, p_lo, p_hi, &m_inf, &v_inf);

    if (zwvar <= v_inf) {
        /* d0 = inf (chi-squared) branch. */
        int n_groups, any_out = 0;
        d0 = QM_INF;
        ztrend_corr = ztrend + zwmean - m_inf;
        s02 = qm_clip(exp(ztrend_corr), prior_lo, prior_hi);
        for (i = 0; i < n; i++) {
            fstat[i] = exp(z[i] - ztrend_corr);
            tail_p[i] = qm_chi2_sf_scalar(fstat[i] * df1_max, df1_max);
        }
        n_groups = qm_tie_averaged_ranks(fstat, n, 1e-12, ranks, grp_id);
        if (n_groups < 0) goto cleanup;
        for (i = 0; i < n; i++) {
            double emp_tail = ((double)n - ranks[i] + 0.5) / (double)n;
            prob_not_out[i] = np_min(tail_p[i] / emp_tail, 1.0);
            pout_out[i] = 1.0 - prob_not_out[i];
            if (pout_out[i] > 0.0) any_out = 1;
        }
        for (i = 0; i < n; i++) df2_shrunk[i] = QM_INF;
        if (any_out) {
            double max_f = fstat[0];
            double df2_out_v;
            for (i = 1; i < n; i++) max_f = np_max(max_f, fstat[i]);
            df2_out_v = qm_solve_outlier_df2(max_f, df1_max, 1e6);
            for (i = 0; i < n; i++) {
                if (pout_out[i] > 0.0) df2_shrunk[i] = df2_out_v / pout_out[i];
            }
            if (qm_pava_monotone_desc_f(df2_shrunk, grp_id, n, n_groups) != 0) goto cleanup;
        }
        *d0_out = d0;
        *s02_out = s02;
        for (i = 0; i < n; i++) {
            df2_out[i] = df2_shrunk[i];
        }
        rc = 0;
        goto cleanup;
    }

    /* Finite-d0 branch: solve winsorised variance matching by bisection. */
    {
        double u_lo = nr_is_inf ? (1e-4 / (1.0 + 1e-4)) : (d0_nr / (1.0 + d0_nr));
        double v_lo, m_sol, v_sol;
        qm_winsorized_log_f_moments(df1_max, u_lo / (1.0 - u_lo), p_lo, p_hi,
                                    &m_sol, &v_lo);
        if (zwvar >= v_lo) {
            d0 = u_lo / (1.0 - u_lo);
        } else {
            double lo_u = u_lo, hi_u = 1.0 - 1e-10;
            int iter;
            for (iter = 0; iter < 42; iter++) {
                double mid_u = 0.5 * (lo_u + hi_u);
                double d_mid = mid_u / (1.0 - mid_u);
                double v_mid;
                qm_winsorized_log_f_moments(df1_max, d_mid, p_lo, p_hi,
                                            &m_sol, &v_mid);
                if (v_mid > zwvar) lo_u = mid_u;
                else hi_u = mid_u;
            }
            {
                double u_sol = 0.5 * (lo_u + hi_u);
                d0 = u_sol / (1.0 - u_sol);
            }
        }
        qm_winsorized_log_f_moments(df1_max, d0, p_lo, p_hi, &m_sol, &v_sol);
        ztrend_corr = ztrend + zwmean - m_sol;
    }
    s02 = qm_clip(exp(ztrend_corr), prior_lo, prior_hi);

    for (i = 0; i < n; i++) fstat[i] = exp(z[i] - ztrend_corr);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n > 2048)
#endif
    for (i = 0; i < n; i++) {
        tail_p[i] = qm_f_sf_scalar(fstat[i], df1_max, d0);
        if (tail_p[i] > 1e-290) log_tail_p[i] = log(tail_p[i]);
        else log_tail_p[i] = qm_f_log_sf_scalar(fstat[i], df1_max, d0);
    }

    {
        int n_groups = qm_tie_averaged_ranks(fstat, n, 1e-12, ranks, grp_id);
        int any_neg = 0;
        if (n_groups < 0) goto cleanup;
        /* log_prob_not_out lives in zresid (dead after winsorised moments);
         * log_tail_p keeps the ORIGINAL log tail probabilities. */
        for (i = 0; i < n; i++) {
            double log_emp_tail = log(((double)n - ranks[i] + 0.5) / (double)n);
            double lpn = np_min(log_tail_p[i] - log_emp_tail, 0.0);
            zresid[i] = lpn;
            prob_not_out[i] = exp(lpn);
            pout_out[i] = -expm1(lpn);
            if (lpn < 0.0) any_neg = 1;
        }
        if (any_neg) {
            double max_f = fstat[0];
            double df2_out_v;
            for (i = 1; i < n; i++) {
                max_f = np_max(max_f, fstat[i]);
            }
            df2_out_v = qm_solve_outlier_df2(max_f, df1_max, d0);
            for (i = 0; i < n; i++) {
                df2_shrunk[i] = prob_not_out[i] * d0 + pout_out[i] * df2_out_v;
            }
            if (qm_pava_monotone_desc_f(df2_shrunk, grp_id, n, n_groups) != 0) goto cleanup;
        } else {
            for (i = 0; i < n; i++) df2_shrunk[i] = d0;
        }
        *d0_out = d0;
        *s02_out = s02;
        for (i = 0; i < n; i++) {
            df2_out[i] = df2_shrunk[i];
            /* pout_out already holds prob_out = -expm1(log_prob_not_out) */
        }
        rc = 0;
    }

cleanup:
    free(x_arr); free(df_arr); free(x_eq); free(z);
    free(fstat); free(tail_p); free(log_tail_p); free(ranks);
    free(prob_not_out); free(df2_shrunk); free(zwins); free(zresid);
    free(tmpd); free(grp_id); free(idx_n);
    return rc;
}

/* Public ABI: Phipson-Smyth robust EB fit with Python-reference input
 * filtering and scatter-back semantics. */
int qm_fit_f_dist_robustly_c(
    const double *x, const double *df, int n,
    double winsor_lo, double winsor_hi,
    double prior_lo, double prior_hi,
    double *d0_out, double *s02_out,
    double *d0_eff_out, double *prob_out_out)
{
    int i, n_ok = 0, all_ok = 1;

    if (n < 0 || x == NULL || df == NULL || d0_out == NULL || s02_out == NULL ||
        d0_eff_out == NULL || prob_out_out == NULL) {
        return 1;
    }
    if (n == 0) {
        *d0_out = QM_INF;
        *s02_out = 1.0;
        return 0;
    }
    for (i = 0; i < n; i++) {
        int ok = isfinite(x[i]) && (x[i] >= 0.0) && isfinite(df[i]) && (df[i] > 1e-6);
        if (ok) n_ok++;
        else all_ok = 0;
    }
    if (all_ok) {
        return qm_fit_f_dist_robustly_core(x, df, n, winsor_lo, winsor_hi,
                                           prior_lo, prior_hi, d0_out, s02_out,
                                           d0_eff_out, prob_out_out);
    }
    if (n_ok < 2) {
        *d0_out = QM_INF;
        *s02_out = 1.0;
        for (i = 0; i < n; i++) { d0_eff_out[i] = QM_INF; prob_out_out[i] = 0.0; }
        return 0;
    }
    {
        double *xs = (double *)malloc((size_t)n_ok * sizeof(double));
        double *dfs = (double *)malloc((size_t)n_ok * sizeof(double));
        double *df2s = (double *)malloc((size_t)n_ok * sizeof(double));
        double *pouts = (double *)malloc((size_t)n_ok * sizeof(double));
        double d0_s, s0_s;
        int k = 0, rc;
        if (xs == NULL || dfs == NULL || df2s == NULL || pouts == NULL) {
            free(xs); free(dfs); free(df2s); free(pouts);
            return 1;
        }
        for (i = 0; i < n; i++) {
            if (isfinite(x[i]) && (x[i] >= 0.0) && isfinite(df[i]) && (df[i] > 1e-6)) {
                xs[k] = x[i];
                dfs[k] = df[i];
                k++;
            }
        }
        rc = qm_fit_f_dist_robustly_core(xs, dfs, n_ok, winsor_lo, winsor_hi,
                                         prior_lo, prior_hi, &d0_s, &s0_s,
                                         df2s, pouts);
        if (rc != 0) {
            free(xs); free(dfs); free(df2s); free(pouts);
            return rc;
        }
        *d0_out = d0_s;
        *s02_out = s0_s;
        k = 0;
        for (i = 0; i < n; i++) {
            if (isfinite(x[i]) && (x[i] >= 0.0) && isfinite(df[i]) && (df[i] > 1e-6)) {
                d0_eff_out[i] = df2s[k];
                prob_out_out[i] = pouts[k];
                k++;
            } else {
                d0_eff_out[i] = d0_s;
                prob_out_out[i] = 0.0;
            }
        }
        free(xs); free(dfs); free(df2s); free(pouts);
        return 0;
    }
}
/* ---------------------------------------------------------------------------
 * McCarthy-Smyth (2009) composite-null TREAT (gamma_scale == 0 Student-t
 * path), port of continuous.py:mccarthy_smyth_treat_p elementwise logic.
 * ------------------------------------------------------------------------- */

/* Elementwise TREAT p-value mirroring the vectorized Python reference
 * (which broadcasts to flat arrays and processes elementwise). */
static double qm_treat_one(double lfc, double se, double df,
                           double tau, double mu_sh)
{
    double theta = lfc + mu_sh;
    double a, res;

    if (!isfinite(theta) || !isfinite(se) || se < 0.0 ||
        !isfinite(df) || df <= 0.0) {
        return QM_NAN;
    }
    a = fabs(theta);
    if (se == 0.0) {
        return (a > tau) ? 0.0 : 1.0;
    }
    if (tau == 0.0) {
        double t_abs = a / se;
        res = qm_t_sf_two_sided_vec_element(t_abs, df);
    } else {
        double t_lo = (a + tau) / se;
        double t_hi_abs = fabs(a - tau) / se;
        double p2_lo = qm_t_sf_two_sided_vec_element(t_lo, df);
        double p2_hi = qm_t_sf_two_sided_vec_element(t_hi_abs, df);
        if (a >= tau) res = 0.5 * (p2_hi + p2_lo);
        else res = 1.0 - 0.5 * (p2_hi - p2_lo);
        if (a == 0.0) res = 1.0;
    }
    return qm_clip(res, 0.0, 1.0);
}

double qm_mccarthy_smyth_treat_p_c(
    double lfc_log2, double se_log2, double df,
    double lfc_threshold, double mu_scale_shift)
{
    return qm_treat_one(lfc_log2, se_log2, df, lfc_threshold, mu_scale_shift);
}

int qm_mccarthy_smyth_treat_p_batch_c(
    const double *lfc, const double *se, const double *df, int n,
    double lfc_threshold, double mu_scale_shift,
    double *p_out, int n_threads)
{
    int i;
    if (n < 0 || (n > 0 && (lfc == NULL || se == NULL || df == NULL || p_out == NULL))) {
        return 1;
    }
#ifdef _OPENMP
    if (n_threads > 0) {
#pragma omp parallel for num_threads(n_threads) schedule(static) if (n > 1024)
        for (i = 0; i < n; i++)
            p_out[i] = qm_treat_one(lfc[i], se[i], df[i],
                                    lfc_threshold, mu_scale_shift);
        return 0;
    }
#pragma omp parallel for schedule(static) if (n > 1024)
#else
    (void)n_threads;
#endif
    for (i = 0; i < n; i++) {
        p_out[i] = qm_treat_one(lfc[i], se[i], df[i],
                                lfc_threshold, mu_scale_shift);
    }
    return 0;
}

/* ---------------------------------------------------------------------------
 * One-sided Jacobi SVD (pure C99) for the leverage kernels.  For A (m x n)
 * with m >= n, computes A = U diag(s) V^T with U (m x n) having orthonormal
 * columns, s (n) descending, V (n x n) orthogonal.  High relative accuracy
 * for small singular values; matches LAPACK dgesdd to ~1e-15 on the
 * leverage functionals (which are invariant to sign/degnerate-subspace
 * choices).  Returns 0 on success, 1 on allocation failure.
 * ------------------------------------------------------------------------- */
static int qm_jacobi_svd(const double *A, int m, int n,
                         double *U, double *s, double *V)
{
    int i, j, p, q, sweep;

    memcpy(U, A, (size_t)m * (size_t)n * sizeof(double));
    for (i = 0; i < n * n; i++) V[i] = 0.0;
    for (i = 0; i < n; i++) V[i * n + i] = 1.0;

    for (sweep = 0; sweep < 100; sweep++) {
        int off = 0;
        for (p = 0; p < n - 1; p++) {
            for (q = p + 1; q < n; q++) {
                double alpha = 0.0, beta = 0.0, gamma = 0.0;
                for (i = 0; i < m; i++) {
                    double up = U[i * n + p];
                    double uq = U[i * n + q];
                    alpha += up * up;
                    beta += uq * uq;
                    gamma += up * uq;
                }
                if (gamma != 0.0 &&
                    fabs(gamma) > QM_EPS * sqrt(alpha * beta)) {
                    double zeta = (beta - alpha) / (2.0 * gamma);
                    double t = ((zeta >= 0.0) ? 1.0 : -1.0) /
                        (fabs(zeta) + sqrt(1.0 + zeta * zeta));
                    double c = 1.0 / sqrt(1.0 + t * t);
                    double sn = c * t;
                    off = 1;
                    for (i = 0; i < m; i++) {
                        double up = U[i * n + p];
                        double uq = U[i * n + q];
                        U[i * n + p] = c * up - sn * uq;
                        U[i * n + q] = sn * up + c * uq;
                    }
                    for (i = 0; i < n; i++) {
                        double vp = V[i * n + p];
                        double vq = V[i * n + q];
                        V[i * n + p] = c * vp - sn * vq;
                        V[i * n + q] = sn * vp + c * vq;
                    }
                }
            }
        }
        if (!off) break;
    }

    for (j = 0; j < n; j++) {
        double nrm = 0.0;
        for (i = 0; i < m; i++) {
            double u = U[i * n + j];
            nrm += u * u;
        }
        s[j] = sqrt(nrm);
        if (s[j] > 0.0) {
            for (i = 0; i < m; i++) U[i * n + j] /= s[j];
        }
    }
    /* sort descending by s, swapping U and V columns */
    for (p = 0; p < n - 1; p++) {
        int best = p;
        for (q = p + 1; q < n; q++) {
            if (s[q] > s[best]) best = q;
        }
        if (best != p) {
            double ts = s[p];
            s[p] = s[best];
            s[best] = ts;
            for (i = 0; i < m; i++) {
                double t = U[i * n + p];
                U[i * n + p] = U[i * n + best];
                U[i * n + best] = t;
            }
            for (i = 0; i < n; i++) {
                double t = V[i * n + p];
                V[i * n + p] = V[i * n + best];
                V[i * n + best] = t;
            }
        }
    }
    return 0;
}

/* Economy-size SVD (numpy full_matrices=False semantics) of row-major A
 * (m x n): A = U diag(s) Vt with U (m x k), s (k) descending, Vt (k x n),
 * k = min(m, n).  Returns 0 on success, 1 on allocation failure. */
static int qm_economy_svd(const double *A, int m, int n,
                          double *U, double *s, double *Vt)
{
    int k = (m < n) ? m : n;
    int i, j;

    if (m >= n) {
        double *V = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
        int rc;
        if (V == NULL) return 1;
        rc = qm_jacobi_svd(A, m, n, U, s, V);
        if (rc != 0) { free(V); return rc; }
        for (i = 0; i < k; i++) {
            for (j = 0; j < n; j++) Vt[i * n + j] = V[j * n + i];
        }
        free(V);
        return 0;
    } else {
        /* SVD of A^T (n x m, n > m): A^T = U' diag(s) V'^T with U' (n x m),
         * V' (m x m).  Then A = V' diag(s) U'^T, so U = V' (m x m) and
         * Vt = U'^T (m x n). */
        double *At = (double *)calloc((size_t)n * (size_t)m, sizeof(double));
        double *Up = (double *)calloc((size_t)n * (size_t)m, sizeof(double));
        double *Vp = (double *)calloc((size_t)m * (size_t)m, sizeof(double));
        int rc;
        if (At == NULL || Up == NULL || Vp == NULL) {
            free(At); free(Up); free(Vp);
            return 1;
        }
        for (i = 0; i < m; i++) {
            for (j = 0; j < n; j++) At[j * m + i] = A[i * n + j];
        }
        rc = qm_jacobi_svd(At, n, m, Up, s, Vp);
        free(At);
        if (rc != 0) { free(Up); free(Vp); return rc; }
        memcpy(U, Vp, (size_t)m * (size_t)m * sizeof(double));
        for (i = 0; i < m; i++) {
            for (j = 0; j < n; j++) Vt[i * n + j] = Up[j * m + i];
        }
        free(Up);
        free(Vp);
        return 0;
    }
}

/* Column equilibration shared by both leverage kernels: returns the number
 * p of nonzero columns and fills X_eq (m x p) / col_s/nz mapping. */
static int qm_equilibrate_columns(const double *X, int m, int n,
                                  double *col_s, int *nz_idx)
{
    int i, j, p = 0;
    for (j = 0; j < n; j++) {
        double mx = 0.0;
        for (i = 0; i < m; i++) {
            double a = fabs(X[i * n + j]);
            if (a > mx) mx = a;
        }
        col_s[j] = mx;
        if (mx > 0.0) nz_idx[p++] = j;
    }
    return p;
}

double qm_max_design_leverage_c(const double *X, int n_rows, int n_cols)
{
    int m = n_rows, n = n_cols;
    int i, j, p, k, rank;
    double *col_s = NULL, *X_eq = NULL, *U = NULL, *s = NULL, *Vt = NULL;
    double *sq = NULL;
    int *nz_idx = NULL;
    double smax, tol, best = 0.0;
    double result = QM_NAN;

    if (X == NULL || m <= 0 || n <= 0) return 1.0;

    col_s = (double *)malloc((size_t)n * sizeof(double));
    nz_idx = (int *)malloc((size_t)n * sizeof(int));
    if (col_s == NULL || nz_idx == NULL) goto cleanup;
    p = qm_equilibrate_columns(X, m, n, col_s, nz_idx);
    if (p == 0) { result = 0.0; goto cleanup; }

    X_eq = (double *)malloc((size_t)m * (size_t)p * sizeof(double));
    if (X_eq == NULL) goto cleanup;
    for (i = 0; i < m; i++) {
        for (j = 0; j < p; j++) {
            int c = nz_idx[j];
            X_eq[i * p + j] = X[i * n + c] / col_s[c];
        }
    }
    k = (m < p) ? m : p;
    U = (double *)malloc((size_t)m * (size_t)k * sizeof(double));
    s = (double *)malloc((size_t)k * sizeof(double));
    Vt = (double *)malloc((size_t)k * (size_t)p * sizeof(double));
    sq = (double *)malloc((size_t)k * sizeof(double));
    if (U == NULL || s == NULL || Vt == NULL || sq == NULL) goto cleanup;
    if (qm_economy_svd(X_eq, m, p, U, s, Vt) != 0) goto cleanup;

    smax = 0.0;
    for (j = 0; j < k; j++) smax = py_max(smax, s[j]);
    tol = smax * QM_EPS * (double)(m > p ? m : p);
    rank = 0;
    for (j = 0; j < k; j++) {
        if (s[j] > tol) rank++;
    }
    if (rank == 0) { result = 0.0; goto cleanup; }

    for (i = 0; i < m; i++) {
        double lev;
        for (j = 0; j < rank; j++) {
            double u = U[i * k + j];
            sq[j] = u * u;
        }
        lev = qm_pairwise_sum(sq, rank);
        best = (i == 0) ? lev : np_max(best, lev);
    }
    result = best;

cleanup:
    free(col_s); free(nz_idx); free(X_eq); free(U); free(s); free(Vt); free(sq);
    return result;
}

double qm_contrast_arm_leverage_c(
    const double *X, int n_rows, int n_cols,
    const double *C, int n_contrasts)
{
    int m = n_rows, n = n_cols, nc = n_contrasts;
    int i, j, l, p, k, rank, r;
    double *col_s = NULL, *X_eq = NULL, *C_eq = NULL;
    double *U = NULL, *s = NULL, *Vt = NULL;
    double *cq = NULL, *v = NULL, *d = NULL, *sq = NULL, *dp = NULL, *dn = NULL;
    double *dp2 = NULL, *dn2 = NULL, *d2 = NULL, *d4 = NULL;
    int *nz_idx = NULL;
    double smax, tol, max_hc = 0.0;
    int found = 0;
    double result = QM_NAN;

    if (X == NULL || m <= 0 || n <= 0) return 0.0;
    if (nc <= 0 || C == NULL) return qm_max_design_leverage_c(X, m, n);

    col_s = (double *)malloc((size_t)n * sizeof(double));
    nz_idx = (int *)malloc((size_t)n * sizeof(int));
    if (col_s == NULL || nz_idx == NULL) goto cleanup;
    p = qm_equilibrate_columns(X, m, n, col_s, nz_idx);
    if (p == 0) { result = 0.0; goto cleanup; }

    X_eq = (double *)malloc((size_t)m * (size_t)p * sizeof(double));
    C_eq = (double *)malloc((size_t)nc * (size_t)p * sizeof(double));
    if (X_eq == NULL || C_eq == NULL) goto cleanup;
    for (i = 0; i < m; i++) {
        for (j = 0; j < p; j++) {
            int c = nz_idx[j];
            X_eq[i * p + j] = X[i * n + c] / col_s[c];
        }
    }
    for (r = 0; r < nc; r++) {
        for (j = 0; j < p; j++) {
            int c = nz_idx[j];
            C_eq[r * p + j] = C[r * n + c] / col_s[c];
        }
    }
    k = (m < p) ? m : p;
    U = (double *)malloc((size_t)m * (size_t)k * sizeof(double));
    s = (double *)malloc((size_t)k * sizeof(double));
    Vt = (double *)malloc((size_t)k * (size_t)p * sizeof(double));
    cq = (double *)malloc((size_t)k * sizeof(double));
    v = (double *)malloc((size_t)k * sizeof(double));
    sq = (double *)malloc((size_t)k * sizeof(double));
    d = (double *)malloc((size_t)m * sizeof(double));
    dp = (double *)malloc((size_t)m * sizeof(double));
    dn = (double *)malloc((size_t)m * sizeof(double));
    dp2 = (double *)malloc((size_t)m * sizeof(double));
    dn2 = (double *)malloc((size_t)m * sizeof(double));
    d2 = (double *)malloc((size_t)m * sizeof(double));
    d4 = (double *)malloc((size_t)m * sizeof(double));
    if (U == NULL || s == NULL || Vt == NULL || cq == NULL || v == NULL ||
        sq == NULL || d == NULL || dp == NULL || dn == NULL || dp2 == NULL ||
        dn2 == NULL || d2 == NULL || d4 == NULL) {
        goto cleanup;
    }
    if (qm_economy_svd(X_eq, m, p, U, s, Vt) != 0) goto cleanup;

    smax = 0.0;
    for (j = 0; j < k; j++) smax = py_max(smax, s[j]);
    tol = smax * QM_EPS * (double)(m > p ? m : p);
    rank = 0;
    for (j = 0; j < k; j++) {
        if (s[j] > tol) rank++;
    }
    if (rank == 0) { result = 0.0; goto cleanup; }

    for (r = 0; r < nc; r++) {
        const double *cr = C_eq + (size_t)r * (size_t)p;
        double cmax = 0.0;
        int all_fin = 1;
        double norm_cq, d_max, dtol, hc;
        int np_, nn, n2;

        for (j = 0; j < p; j++) {
            double a;
            if (!isfinite(cr[j])) all_fin = 0;
            a = fabs(cr[j]);
            if (a > cmax) cmax = a;
        }
        if (!all_fin || cmax == 0.0) continue;

        for (j = 0; j < n; j++)
            if (!col_s[j] && C[r * n + j] != 0.0) all_fin = 0;
        if (!all_fin) continue;

        /* Test estimability before dividing by singular values. Compute
         * the discarded norm directly: subtraction loses a 1e-20 tail. */
        double norm2 = 0, kept2 = 0, lost2 = 0;
        for (j = 0; j < rank; j++) {
            double acc = 0.0;
            for (l = 0; l < p; l++) acc += Vt[j * p + l] * (cr[l] / cmax);
            v[j] = acc;
            kept2 += acc * acc;
            cq[j] = acc / s[j];
        }
        for (l = 0; l < p; l++) {
            double e = cr[l] / cmax;
            norm2 += e * e;
            for (j = 0; j < rank; j++) e -= Vt[j * p + l] * v[j];
            lost2 += e * e;
        }
        if (kept2 <= 1e-20 * norm2 || lost2 > 1e-20 * norm2) continue;
        for (j = 0; j < rank; j++) sq[j] = cq[j] * cq[j];
        norm_cq = sqrt(qm_pairwise_sum(sq, rank));
        if (!isfinite(norm_cq) || !(norm_cq > 0.0)) continue;

        /* d = Q @ (cq / norm_cq) */
        for (j = 0; j < rank; j++) v[j] = cq[j] / norm_cq;
        for (i = 0; i < m; i++) {
            double acc = 0.0;
            for (j = 0; j < rank; j++) acc += U[i * k + j] * v[j];
            d[i] = acc;
        }
        d_max = fabs(d[0]);
        for (i = 1; i < m; i++) d_max = np_max(d_max, fabs(d[i]));
        if (d_max <= 0.0) continue;
        dtol = 1e-9 * d_max;

        np_ = 0;
        nn = 0;
        for (i = 0; i < m; i++) {
            if (d[i] > dtol) dp[np_++] = d[i];
            if (d[i] < -dtol) dn[nn++] = -d[i];
        }
        if (np_ > 0 && nn > 0) {
            double sp1, sp2, sn1, sn2, n_eff_p, n_eff_n;
            for (i = 0; i < np_; i++) dp2[i] = dp[i] * dp[i];
            for (i = 0; i < nn; i++) dn2[i] = dn[i] * dn[i];
            qm_sort_ascending(dp, np_);
            qm_sort_ascending(dp2, np_);
            qm_sort_ascending(dn, nn);
            qm_sort_ascending(dn2, nn);
            sp1 = qm_pairwise_sum(dp, np_);
            sp2 = qm_pairwise_sum(dp2, np_);
            sn1 = qm_pairwise_sum(dn, nn);
            sn2 = qm_pairwise_sum(dn2, nn);
            n_eff_p = (sp1 * sp1) / py_max(sp2, 1e-300);
            n_eff_n = (sn1 * sn1) / py_max(sn2, 1e-300);
            hc = 1.0 / py_max(py_min(n_eff_p, n_eff_n), 1.0);
        } else {
            double s2, s4;
            n2 = m;
            for (i = 0; i < n2; i++) {
                d2[i] = d[i] * d[i];
                d4[i] = d2[i] * d2[i];
            }
            qm_sort_ascending(d2, n2);
            qm_sort_ascending(d4, n2);
            s2 = qm_pairwise_sum(d2, n2);
            s4 = qm_pairwise_sum(d4, n2);
            hc = s4 / py_max(s2 * s2, 1e-300);
        }
        found = 1;
        if (hc > max_hc) max_hc = hc;
    }

    if (found) result = max_hc;
    else result = qm_max_design_leverage_c(X, m, n);

cleanup:
    free(col_s); free(nz_idx); free(X_eq); free(C_eq);
    free(U); free(s); free(Vt); free(cq); free(v); free(sq); free(d);
    free(dp); free(dn); free(dp2); free(dn2); free(d2); free(d4);
    return result;
}
