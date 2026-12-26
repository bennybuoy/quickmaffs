// Zero-dependency C++17 OpenMP + Runtime FMV (AVX-512F+FMA / AVX2+FMA / Scalar)
// Bare-Metal Survival & EL-SPA-CR2 Engine for QuickMAFFS v4.0.0.
//
// Build (portable x86-64 baseline with runtime AVX-512 / AVX2 dispatch):
//   g++ -O3 -march=x86-64 -mtune=generic -Wall -Wextra -Werror -std=c++17 -fPIC -shared -fopenmp native/quickmaffs_survival.cpp -o native/libquickmaffs_survival.so
//
// Exports (pure extern "C" ABI):
//   - quickmaffs_survival_isa_level
//   - quickmaffs_survival_mundlak_winsorize_f64
//   - quickmaffs_survival_fubini_batch_f64
//   - quickmaffs_survival_stage_a_polish_f64
//   - quickmaffs_survival_stage_b_polish_f64
//   - quickmaffs_el_spa_cr2_f64
//   - quickmaffs_finegray_eval_single_f64
//   - quickmaffs_finegray_frailty_batch_f64

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(QUICKMAFFS_DISABLE_RUNTIME_ISA)
#include <immintrin.h>
#define QUICKMAFFS_SURV_HAS_RUNTIME_ISA 1
#define QUICKMAFFS_SURV_TARGET_AVX512 __attribute__((target("avx512f,fma")))
#define QUICKMAFFS_SURV_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define QUICKMAFFS_SURV_NOINLINE __attribute__((noinline))
#else
#define QUICKMAFFS_SURV_HAS_RUNTIME_ISA 0
#define QUICKMAFFS_SURV_TARGET_AVX512
#define QUICKMAFFS_SURV_TARGET_AVX2
#define QUICKMAFFS_SURV_NOINLINE
#endif

namespace {

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double SQRT_2 = 1.414213562373095048801688724209698079;
constexpr double MAD_CONST = 1.482602218505602;
constexpr double IQR_CONST = 1.3489795001190734;

static inline int detect_runtime_isa() {
#if QUICKMAFFS_SURV_HAS_RUNTIME_ISA
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) {
        return 2;
    }
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return 1;
    }
#endif
    return 0;
}

static inline int resolve_threads(size_t n_threads) {
#ifdef _OPENMP
    int max_t = std::max(omp_get_max_threads(), 1);
    if (n_threads > 0) {
        return static_cast<int>(std::min<size_t>(n_threads, static_cast<size_t>(max_t)));
    }
    return max_t;
#else
    (void)n_threads;
    return 1;
#endif
}

static inline double clamp_d(double x, double lo, double hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline double lgamma_exact(double x) {
#if defined(__GLIBC__)
    int sgn = 0;
    return lgamma_r(x, &sgn);
#else
    return std::lgamma(x);
#endif
}

// ===========================================================================
// 1. Exact TOMS 708 F-SF / Two-Sided Student-t SF (matches quickmaffs._special)
// ===========================================================================

static inline double f_stirling_corr(double u) {
    const double inv = 1.0 / u;
    const double inv2 = inv * inv;
    return inv * (
        1.0 / 12.0 + inv2 * (
        -1.0 / 360.0 + inv2 * (
        1.0 / 1260.0 + inv2 * (
        -1.0 / 1680.0 + inv2 * (
        1.0 / 1188.0 - inv2 * (691.0 / 360360.0))))));
}

static inline double f_log1p_minus_x(double t) {
    if (std::abs(t) < 0.15) {
        double total = 0.0;
        double pow_t = -t * t;
        for (int k = 2; k < 28; ++k) {
            const double term = pow_t / static_cast<double>(k);
            total += term;
            if (std::abs(term) <= std::abs(total) * 1e-16) break;
            pow_t *= -t;
        }
        return total;
    }
    return std::log1p(t) - t;
}

static inline double f_log_beta_inv(double a, double b) {
    if (a < 10.0 && b < 10.0) {
        return lgamma_exact(a + b) - lgamma_exact(a) - lgamma_exact(b);
    }
    if (a >= 10.0 && b >= 10.0) {
        const double ab = a + b;
        const double p = a / ab;
        const double q = b / ab;
        const double pref = 0.5 * std::log((a * b) / (2.0 * PI * ab));
        const double corr = f_stirling_corr(ab) - f_stirling_corr(a) - f_stirling_corr(b);
        return pref + corr - a * std::log(p) - b * std::log(q);
    }
    if (a >= 10.0) {
        const double r = b / a;
        const double lg_diff =
            (b - 0.5) * std::log1p(r) + a * f_log1p_minus_x(r) + f_stirling_corr(a + b) - f_stirling_corr(a);
        return lg_diff - lgamma_exact(b) + b * std::log(a);
    }
    const double r = a / b;
    const double lg_diff =
        (a - 0.5) * std::log1p(r) + b * f_log1p_minus_x(r) + f_stirling_corr(a + b) - f_stirling_corr(b);
    return lg_diff - lgamma_exact(a) + a * std::log(b);
}

static inline double f_log_beta_term(double a, double b, double z, double w) {
    const double log_z = (z < 0.5) ? std::log(z) : std::log1p(-w);
    const double log_w = (w < 0.5) ? std::log(w) : std::log1p(-z);

    if (a < 10.0 && b < 10.0) {
        return lgamma_exact(a + b) - lgamma_exact(a) - lgamma_exact(b) + a * log_z + b * log_w;
    }
    if (a >= 10.0 && b >= 10.0) {
        const double ab = a + b;
        const double p = a / ab;
        const double q = b / ab;
        const double delta = (z < 0.5) ? (z - p) : (q - w);
        const double tp = delta / p;
        const double tq = -delta / q;
        const double term_a = (std::abs(tp) < 0.15) ? (a * f_log1p_minus_x(tp)) : (a * (log_z - std::log(p) - tp));
        const double term_b = (std::abs(tq) < 0.15) ? (b * f_log1p_minus_x(tq)) : (b * (log_w - std::log(q) - tq));
        const double pref = 0.5 * std::log((a * b) / (2.0 * PI * ab));
        const double corr = f_stirling_corr(ab) - f_stirling_corr(a) - f_stirling_corr(b);
        return pref + corr + term_a + term_b;
    }
    if (a >= 10.0) {
        const double r = b / a;
        const double lg_diff =
            (b - 0.5) * std::log1p(r) + a * f_log1p_minus_x(r) + f_stirling_corr(a + b) - f_stirling_corr(a);
        const double aw = a * w;
        const double log_aw = (aw > 0.0 && std::isfinite(aw)) ? std::log(aw) : (std::log(a) + log_w);
        return lg_diff - lgamma_exact(b) + a * log_z + b * log_aw;
    }
    const double r = a / b;
    const double lg_diff =
        (a - 0.5) * std::log1p(r) + b * f_log1p_minus_x(r) + f_stirling_corr(a + b) - f_stirling_corr(b);
    const double bz = b * z;
    const double log_bz = (bz > 0.0 && std::isfinite(bz)) ? std::log(bz) : (std::log(b) + log_z);
    return lg_diff - lgamma_exact(a) + b * log_w + a * log_bz;
}

static inline double f_beta_basym(double a, double b, double z, double w, double lam) {
    const double ab = a + b;
    const double p = a / ab;
    const double q = b / ab;
    const double r0_kl = -lam / a;
    const double r1_kl = lam / b;
    const double log_z = (z < 0.5) ? std::log(z) : std::log1p(-w);
    const double log_w = (w < 0.5) ? std::log(w) : std::log1p(-z);
    const double t_a = (std::abs(r0_kl) < 0.15) ? (a * f_log1p_minus_x(r0_kl)) : (a * (log_z - std::log(p) - r0_kl));
    const double t_b = (std::abs(r1_kl) < 0.15) ? (b * f_log1p_minus_x(r1_kl)) : (b * (log_w - std::log(q) - r1_kl));
    const double f = std::max(-(t_a + t_b), 0.0);
    if (f > 750.0) return 0.0;

    double h, r0, r1, w0;
    if (a <= b) {
        h = a / b;
        r0 = 1.0 / (1.0 + h);
        r1 = (b - a) / b;
        w0 = std::sqrt(2.0 / (a * (1.0 + h)));
    } else {
        h = b / a;
        r0 = 1.0 / (1.0 + h);
        r1 = (b - a) / a;
        w0 = std::sqrt(2.0 / (b * (1.0 + h)));
    }

    const double z0 = std::sqrt(f);
    const double bcorr = f_stirling_corr(a) + f_stirling_corr(b) - f_stirling_corr(ab);

    double j0;
    if (z0 < 26.0) {
        j0 = 0.5 * std::sqrt(PI) * std::erfc(z0) * std::exp(f);
    } else {
        const double inv2 = 0.5 / f;
        j0 = (0.5 / z0) * (1.0 - inv2 * (1.0 - 3.0 * inv2 * (1.0 - 5.0 * inv2 * (1.0 - 7.0 * inv2))));
    }
    double j1 = 0.5;

    constexpr int NUM = 21;
    double a_c[NUM + 1] = {};
    double b_c[NUM + 1] = {};
    double c_c[NUM + 1] = {};
    double d_c[NUM + 1] = {};

    a_c[0] = (2.0 / 3.0) * r1;
    c_c[0] = -0.5 * a_c[0];
    d_c[0] = -c_c[0];

    double total = j0 + d_c[0] * w0 * j1;
    double s = 1.0;
    const double h2 = h * h;
    double hn = 1.0;
    double w_pow = w0;
    double z_pow = z0;

    for (int n = 2; n < NUM; n += 2) {
        hn *= h2;
        a_c[n - 1] = 2.0 * r0 * (1.0 + h * hn) / static_cast<double>(n + 2);
        s += hn;
        a_c[n] = 2.0 * r1 * s / static_cast<double>(n + 3);

        for (int i = n; i < n + 2; ++i) {
            const double r = -0.5 * static_cast<double>(i + 1);
            b_c[0] = r * a_c[0];
            for (int m = 2; m <= i; ++m) {
                double bsum = 0.0;
                for (int j = 1; j < m; ++j) {
                    const int mmj = m - j;
                    bsum += (static_cast<double>(j) * r - static_cast<double>(mmj)) * a_c[j - 1] * b_c[mmj - 1];
                }
                b_c[m - 1] = r * a_c[m - 1] + bsum / static_cast<double>(m);
            }
            c_c[i - 1] = b_c[i - 1] / static_cast<double>(i + 1);
            double dsum = 0.0;
            for (int j = 1; j < i; ++j) {
                dsum += d_c[i - j - 1] * c_c[j - 1];
            }
            d_c[i - 1] = -(dsum + c_c[i - 1]);
        }

        j0 = 0.5 * static_cast<double>(n - 1) * j0 + 0.5 * z_pow;
        z_pow *= z0;
        j1 = 0.5 * static_cast<double>(n) * j1 + 0.5 * z_pow;
        z_pow *= z0;

        w_pow *= w0;
        const double t0 = d_c[n - 1] * w_pow * j0;
        w_pow *= w0;
        const double t1 = d_c[n] * w_pow * j1;
        total += t0 + t1;
        if (std::abs(t0) + std::abs(t1) <= 1e-16 * std::abs(total)) break;
    }

    if (!(total > 0.0)) return 0.0;
    const double log_val = -f - bcorr + std::log(total) - 0.5 * std::log(PI);
    const double val = (log_val > -745.0) ? std::exp(log_val) : 0.0;
    return clamp_d(val, 0.0, 1.0);
}

static inline double f_bfrac(double a, double b, double x, double y, double lam) {
    const double c = 1.0 + lam;
    const double c0 = b / a;
    const double c1 = 1.0 + 1.0 / a;
    const double yp1 = y + 1.0;

    double n = 0.0;
    double p = 1.0;
    double s = a + 1.0;
    double an = 0.0;
    double bn = 1.0;
    double anp1 = 1.0;
    double bnp1 = c / c1;
    double r = c1 / c;

    for (int it = 0; it < 2000; ++it) {
        n += 1.0;
        const double t = n / a;
        const double w = n * (b - n) * x;
        const double e1 = a / s;
        const double alpha = (p * (p + c0) * e1 * e1) * (w * x);
        const double e2 = (1.0 + t) / (c1 + t + t);
        const double beta = n + w / s + e2 * (c + n * yp1);
        p = 1.0 + t;
        s += 2.0;

        const double an_next = beta * anp1 + alpha * an;
        const double bn_next = beta * bnp1 + alpha * bn;
        an = anp1;
        anp1 = an_next;
        bn = bnp1;
        bnp1 = bn_next;

        if (std::abs(bnp1) > 1e100 || (bnp1 != 0.0 && std::abs(bnp1) < 1e-100)) {
            const double scale = 1.0 / bnp1;
            an *= scale;
            bn *= scale;
            anp1 *= scale;
            bnp1 = 1.0;
        }
        if (bnp1 == 0.0) break;
        const double r0 = r;
        r = anp1 / bnp1;
        if (std::abs(r - r0) <= 1e-15 * std::abs(r)) break;
    }
    return r;
}

static inline double f_betainc_zw(double a, double b, double z, double w, double lam_in) {
    if (z <= 0.0) return 0.0;
    if (w <= 0.0) return 1.0;
    const double lam = std::isfinite(lam_in) ? lam_in : (a * w - b * z);
    bool use_basym = false;
    if (a >= 100.0 && b >= 100.0) {
        if (lam >= 0.0) {
            use_basym = (lam <= 0.5 * a) && (lam <= 0.5 * b);
        } else {
            use_basym = (-lam <= 0.5 * b) && (-lam <= 0.5 * a);
        }
    }
    if (use_basym) {
        if (lam >= 0.0) return f_beta_basym(a, b, z, w, lam);
        return 1.0 - f_beta_basym(b, a, w, z, -lam);
    }
    const double log_bt = f_log_beta_term(a, b, z, w);
    if (lam >= 0.0) {
        const double r = f_bfrac(a, b, z, w, lam);
        if (!(r > 0.0)) return 0.0;
        const double log_res = log_bt + std::log(r);
        if (log_res <= -745.0) return 0.0;
        return clamp_d(std::exp(log_res), 0.0, 1.0);
    }
    const double r = f_bfrac(b, a, w, z, -lam);
    if (!(r > 0.0)) return 1.0;
    const double log_comp = log_bt + std::log(r);
    if (log_comp <= -745.0) return 1.0;
    return clamp_d(1.0 - std::exp(log_comp), 0.0, 1.0);
}

static inline double t_sf_two_sided_exact(double t_abs, double df) {
    if (std::isnan(t_abs) || std::isnan(df) || df <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    t_abs = std::abs(t_abs);
    if (t_abs <= 0.0) return 1.0;
    if (std::isinf(t_abs)) return 0.0;
    if (std::isinf(df)) {
        return clamp_d(std::erfc(t_abs / SQRT_2), 0.0, 1.0);
    }
    const double a = 0.5 * df;
    const double b = 0.5;
    const double log_r = 2.0 * std::log(t_abs) - std::log(df);
    if (log_r > 690.0) {
        const double log_p = f_log_beta_inv(a, b) - a * log_r - std::log(a);
        if (log_p >= 0.0) return 1.0;
        return (log_p > -745.0) ? clamp_d(std::exp(log_p), 0.0, 1.0) : 0.0;
    }
    if (log_r < -690.0) {
        const double log_q = f_log_beta_inv(b, a) + b * log_r - std::log(b);
        return (log_q > -54.0) ? clamp_d(1.0 - std::exp(log_q), 0.0, 1.0) : 1.0;
    }
    double z, w;
    if (t_abs < 1e75 && df < 1e150) {
        const double t2 = t_abs * t_abs;
        const double denom = df + t2;
        z = df / denom;
        w = t2 / denom;
    } else if (log_r >= 0.0) {
        const double inv_r = std::exp(-log_r);
        z = inv_r / (1.0 + inv_r);
        w = 1.0 / (1.0 + inv_r);
    } else {
        const double r = std::exp(log_r);
        w = r / (1.0 + r);
        z = 1.0 / (1.0 + r);
    }
    const double x_f = (t_abs < 1e75) ? (t_abs * t_abs) : std::exp(std::min(log_r + std::log(df), 700.0));
    const double lam_exact = (x_f >= 0.5 && x_f <= 2.0) ? (z * b * (x_f - 1.0)) : (a * w - b * z);
    return f_betainc_zw(a, b, z, w, lam_exact);
}

// ===========================================================================
// 2. Runtime FMV Hot Inner Kernels (AVX-512F+FMA, AVX2+FMA, Scalar)
// ===========================================================================

#if QUICKMAFFS_SURV_HAS_RUNTIME_ISA

// Full 53-bit IEEE-754 float64 vectorized exp on x in [-30, 30] using Cody-Waite
// range reduction and degree-12 Horner polynomial (pure AVX-512F + FMA, no AVX-512DQ).
__attribute__((target("avx512f,fma"), always_inline))
static inline __m512d exp_pd_avx512_clamped(__m512d x) {
    const __m512d inv_ln2 = _mm512_set1_pd(1.44269504088896340736);
    const __m512d ln2_hi  = _mm512_set1_pd(0.693147180369123816490);
    const __m512d ln2_lo  = _mm512_set1_pd(1.90821492927058770002e-10);

    const __m512d kf = _mm512_roundscale_pd(_mm512_mul_pd(x, inv_ln2),
                                            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d r = _mm512_fnmadd_pd(kf, ln2_hi, x);
    r = _mm512_fnmadd_pd(kf, ln2_lo, r);

    // Degree-12 Taylor polynomial on |r| <= 0.3466 (truncation err < 1.6e-16)
    __m512d p = _mm512_set1_pd(1.0 / 479001600.0);
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 39916800.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 3628800.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 362880.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 40320.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 5040.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 720.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 120.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 24.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 6.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(0.5));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0));

    const __m256i ki32 = _mm512_cvtpd_epi32(kf);
    const __m512i ki64 = _mm512_cvtepi32_epi64(ki32);
    const __m512i exp_bits = _mm512_slli_epi64(_mm512_add_epi64(ki64, _mm512_set1_epi64(1023)), 52);
    return _mm512_mul_pd(p, _mm512_castsi512_pd(exp_bits));
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256d exp_pd_avx2_clamped(__m256d x) {
    const __m256d inv_ln2 = _mm256_set1_pd(1.44269504088896340736);
    const __m256d ln2_hi  = _mm256_set1_pd(0.693147180369123816490);
    const __m256d ln2_lo  = _mm256_set1_pd(1.90821492927058770002e-10);

    const __m256d kf = _mm256_round_pd(_mm256_mul_pd(x, inv_ln2),
                                       _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_fnmadd_pd(kf, ln2_hi, x);
    r = _mm256_fnmadd_pd(kf, ln2_lo, r);

    __m256d p = _mm256_set1_pd(1.0 / 479001600.0);
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 39916800.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 3628800.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 362880.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 40320.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 5040.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 720.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 120.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 24.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 6.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.5));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));

    const __m128i ki32 = _mm256_cvtpd_epi32(kf);
    const __m256i ki64 = _mm256_cvtepi32_epi64(ki32);
    const __m256i exp_bits = _mm256_slli_epi64(_mm256_add_epi64(ki64, _mm256_set1_epi64x(1023)), 52);
    return _mm256_mul_pd(p, _mm256_castsi256_pd(exp_bits));
}

QUICKMAFFS_SURV_NOINLINE QUICKMAFFS_SURV_TARGET_AVX512
static void stage_b_eval_row_avx512(
    const double* eta0,
    const double* xw,
    double c_m,
    size_t len,
    double* w_row,
    double& out_s0,
    double& out_s1_x,
    double& out_max_abs_eta
) {
    const __m512d vc = _mm512_set1_pd(c_m);
    const __m512d vlo = _mm512_set1_pd(-30.0);
    const __m512d vhi = _mm512_set1_pd(30.0);
    const __m512i vabs_mask = _mm512_set1_epi64(0x7fffffffffffffffLL);
    __m512d vs0 = _mm512_setzero_pd();
    __m512d vs1 = _mm512_setzero_pd();
    __m512d vmax = _mm512_setzero_pd();

    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        const __m512d ve0 = _mm512_loadu_pd(eta0 + i);
        const __m512d vx = _mm512_loadu_pd(xw + i);
        const __m512d veta = _mm512_fmadd_pd(vc, vx, ve0);
        const __m512d vab = _mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(veta), vabs_mask));
        vmax = _mm512_max_pd(vmax, vab);
        const __m512d vclip = _mm512_min_pd(_mm512_max_pd(veta, vlo), vhi);
        const __m512d vw = exp_pd_avx512_clamped(vclip);
        _mm512_storeu_pd(w_row + i, vw);
        vs0 = _mm512_add_pd(vs0, vw);
        vs1 = _mm512_fmadd_pd(vw, vx, vs1);
    }
    alignas(64) double b0[8], b1[8], bm[8];
    _mm512_store_pd(b0, vs0);
    _mm512_store_pd(b1, vs1);
    _mm512_store_pd(bm, vmax);
    double s0 = (b0[0] + b0[1]) + (b0[2] + b0[3]) + (b0[4] + b0[5]) + (b0[6] + b0[7]);
    double s1 = (b1[0] + b1[1]) + (b1[2] + b1[3]) + (b1[4] + b1[5]) + (b1[6] + b1[7]);
    double mx = 0.0;
    for (int k = 0; k < 8; ++k) {
        if (bm[k] > mx) mx = bm[k];
    }
    for (; i < len; ++i) {
        const double eta = eta0[i] + c_m * xw[i];
        const double ae = std::abs(eta);
        if (ae > mx) mx = ae;
        const double wv = std::exp(clamp_d(eta, -30.0, 30.0));
        w_row[i] = wv;
        s0 += wv;
        s1 += wv * xw[i];
    }
    out_s0 = s0;
    out_s1_x = s1;
    out_max_abs_eta = mx;
}

QUICKMAFFS_SURV_NOINLINE QUICKMAFFS_SURV_TARGET_AVX2
static void stage_b_eval_row_avx2(
    const double* eta0,
    const double* xw,
    double c_m,
    size_t len,
    double* w_row,
    double& out_s0,
    double& out_s1_x,
    double& out_max_abs_eta
) {
    const __m256d vc = _mm256_set1_pd(c_m);
    const __m256d vlo = _mm256_set1_pd(-30.0);
    const __m256d vhi = _mm256_set1_pd(30.0);
    const __m256d vabs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
    __m256d vs0 = _mm256_setzero_pd();
    __m256d vs1 = _mm256_setzero_pd();
    __m256d vmax = _mm256_setzero_pd();

    size_t i = 0;
    for (; i + 4 <= len; i += 4) {
        const __m256d ve0 = _mm256_loadu_pd(eta0 + i);
        const __m256d vx = _mm256_loadu_pd(xw + i);
        const __m256d veta = _mm256_fmadd_pd(vc, vx, ve0);
        const __m256d vab = _mm256_and_pd(veta, vabs_mask);
        vmax = _mm256_max_pd(vmax, vab);
        const __m256d vclip = _mm256_min_pd(_mm256_max_pd(veta, vlo), vhi);
        const __m256d vw = exp_pd_avx2_clamped(vclip);
        _mm256_storeu_pd(w_row + i, vw);
        vs0 = _mm256_add_pd(vs0, vw);
        vs1 = _mm256_fmadd_pd(vw, vx, vs1);
    }
    alignas(32) double b0[4], b1[4], bm[4];
    _mm256_store_pd(b0, vs0);
    _mm256_store_pd(b1, vs1);
    _mm256_store_pd(bm, vmax);
    double s0 = (b0[0] + b0[1]) + (b0[2] + b0[3]);
    double s1 = (b1[0] + b1[1]) + (b1[2] + b1[3]);
    double mx = std::max(std::max(bm[0], bm[1]), std::max(bm[2], bm[3]));
    for (; i < len; ++i) {
        const double eta = eta0[i] + c_m * xw[i];
        const double ae = std::abs(eta);
        if (ae > mx) mx = ae;
        const double wv = std::exp(clamp_d(eta, -30.0, 30.0));
        w_row[i] = wv;
        s0 += wv;
        s1 += wv * xw[i];
    }
    out_s0 = s0;
    out_s1_x = s1;
    out_max_abs_eta = mx;
}

QUICKMAFFS_SURV_NOINLINE QUICKMAFFS_SURV_TARGET_AVX512
static void stage_b_accum_lam_q2_avx512(
    const double* w_row,
    size_t len,
    double a0,
    double a1,
    double a2,
    double* lam0,
    double* lam1,
    double* lam2
) {
    const __m512d va0 = _mm512_set1_pd(a0);
    const __m512d va1 = _mm512_set1_pd(a1);
    const __m512d va2 = _mm512_set1_pd(a2);
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        const __m512d vw = _mm512_loadu_pd(w_row + i);
        _mm512_storeu_pd(lam0 + i, _mm512_fmadd_pd(va0, vw, _mm512_loadu_pd(lam0 + i)));
        _mm512_storeu_pd(lam1 + i, _mm512_fmadd_pd(va1, vw, _mm512_loadu_pd(lam1 + i)));
        _mm512_storeu_pd(lam2 + i, _mm512_fmadd_pd(va2, vw, _mm512_loadu_pd(lam2 + i)));
    }
    for (; i < len; ++i) {
        const double wv = w_row[i];
        lam0[i] += a0 * wv;
        lam1[i] += a1 * wv;
        lam2[i] += a2 * wv;
    }
}

QUICKMAFFS_SURV_NOINLINE QUICKMAFFS_SURV_TARGET_AVX2
static void stage_b_accum_lam_q2_avx2(
    const double* w_row,
    size_t len,
    double a0,
    double a1,
    double a2,
    double* lam0,
    double* lam1,
    double* lam2
) {
    const __m256d va0 = _mm256_set1_pd(a0);
    const __m256d va1 = _mm256_set1_pd(a1);
    const __m256d va2 = _mm256_set1_pd(a2);
    size_t i = 0;
    for (; i + 4 <= len; i += 4) {
        const __m256d vw = _mm256_loadu_pd(w_row + i);
        _mm256_storeu_pd(lam0 + i, _mm256_fmadd_pd(va0, vw, _mm256_loadu_pd(lam0 + i)));
        _mm256_storeu_pd(lam1 + i, _mm256_fmadd_pd(va1, vw, _mm256_loadu_pd(lam1 + i)));
        _mm256_storeu_pd(lam2 + i, _mm256_fmadd_pd(va2, vw, _mm256_loadu_pd(lam2 + i)));
    }
    for (; i < len; ++i) {
        const double wv = w_row[i];
        lam0[i] += a0 * wv;
        lam1[i] += a1 * wv;
        lam2[i] += a2 * wv;
    }
}

QUICKMAFFS_SURV_NOINLINE QUICKMAFFS_SURV_TARGET_AVX512
static void stage_b_accum_lw_q2_avx512(
    const double* w_row,
    const double* xw,
    size_t len,
    double xbar_m,
    double dH0,
    double dH0_g1,
    double dH0_g2,
    double* acc_u0,
    double* acc_u1,
    double* acc_h00,
    double* acc_h01,
    double* acc_h11
) {
    const __m512d vxb = _mm512_set1_pd(xbar_m);
    const __m512d vd0 = _mm512_set1_pd(dH0);
    const __m512d vd1 = _mm512_set1_pd(dH0_g1);
    const __m512d vd2 = _mm512_set1_pd(dH0_g2);
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        const __m512d vw = _mm512_loadu_pd(w_row + i);
        const __m512d vdx = _mm512_sub_pd(_mm512_loadu_pd(xw + i), vxb);
        const __m512d vdx2 = _mm512_mul_pd(vdx, vdx);
        const __m512d ve0 = _mm512_mul_pd(vd0, vw);
        const __m512d ve1 = _mm512_mul_pd(vd1, vw);
        const __m512d ve2 = _mm512_mul_pd(vd2, vw);
        _mm512_storeu_pd(acc_u0 + i, _mm512_fmadd_pd(ve0, vdx, _mm512_loadu_pd(acc_u0 + i)));
        _mm512_storeu_pd(acc_u1 + i, _mm512_fmadd_pd(ve1, vdx, _mm512_loadu_pd(acc_u1 + i)));
        _mm512_storeu_pd(acc_h00 + i, _mm512_fmadd_pd(ve0, vdx2, _mm512_loadu_pd(acc_h00 + i)));
        _mm512_storeu_pd(acc_h01 + i, _mm512_fmadd_pd(ve1, vdx2, _mm512_loadu_pd(acc_h01 + i)));
        _mm512_storeu_pd(acc_h11 + i, _mm512_fmadd_pd(ve2, vdx2, _mm512_loadu_pd(acc_h11 + i)));
    }
    for (; i < len; ++i) {
        const double wv = w_row[i];
        const double dx = xw[i] - xbar_m;
        const double dx2 = dx * dx;
        const double e0 = dH0 * wv;
        const double e1 = dH0_g1 * wv;
        const double e2 = dH0_g2 * wv;
        acc_u0[i] += e0 * dx;
        acc_u1[i] += e1 * dx;
        acc_h00[i] += e0 * dx2;
        acc_h01[i] += e1 * dx2;
        acc_h11[i] += e2 * dx2;
    }
}

QUICKMAFFS_SURV_NOINLINE QUICKMAFFS_SURV_TARGET_AVX2
static void stage_b_accum_lw_q2_avx2(
    const double* w_row,
    const double* xw,
    size_t len,
    double xbar_m,
    double dH0,
    double dH0_g1,
    double dH0_g2,
    double* acc_u0,
    double* acc_u1,
    double* acc_h00,
    double* acc_h01,
    double* acc_h11
) {
    const __m256d vxb = _mm256_set1_pd(xbar_m);
    const __m256d vd0 = _mm256_set1_pd(dH0);
    const __m256d vd1 = _mm256_set1_pd(dH0_g1);
    const __m256d vd2 = _mm256_set1_pd(dH0_g2);
    size_t i = 0;
    for (; i + 4 <= len; i += 4) {
        const __m256d vw = _mm256_loadu_pd(w_row + i);
        const __m256d vdx = _mm256_sub_pd(_mm256_loadu_pd(xw + i), vxb);
        const __m256d vdx2 = _mm256_mul_pd(vdx, vdx);
        const __m256d ve0 = _mm256_mul_pd(vd0, vw);
        const __m256d ve1 = _mm256_mul_pd(vd1, vw);
        const __m256d ve2 = _mm256_mul_pd(vd2, vw);
        _mm256_storeu_pd(acc_u0 + i, _mm256_fmadd_pd(ve0, vdx, _mm256_loadu_pd(acc_u0 + i)));
        _mm256_storeu_pd(acc_u1 + i, _mm256_fmadd_pd(ve1, vdx, _mm256_loadu_pd(acc_u1 + i)));
        _mm256_storeu_pd(acc_h00 + i, _mm256_fmadd_pd(ve0, vdx2, _mm256_loadu_pd(acc_h00 + i)));
        _mm256_storeu_pd(acc_h01 + i, _mm256_fmadd_pd(ve1, vdx2, _mm256_loadu_pd(acc_h01 + i)));
        _mm256_storeu_pd(acc_h11 + i, _mm256_fmadd_pd(ve2, vdx2, _mm256_loadu_pd(acc_h11 + i)));
    }
    for (; i < len; ++i) {
        const double wv = w_row[i];
        const double dx = xw[i] - xbar_m;
        const double dx2 = dx * dx;
        const double e0 = dH0 * wv;
        const double e1 = dH0_g1 * wv;
        const double e2 = dH0_g2 * wv;
        acc_u0[i] += e0 * dx;
        acc_u1[i] += e1 * dx;
        acc_h00[i] += e0 * dx2;
        acc_h01[i] += e1 * dx2;
        acc_h11[i] += e2 * dx2;
    }
}

QUICKMAFFS_SURV_NOINLINE QUICKMAFFS_SURV_TARGET_AVX512
static void sym_rank1_sub_avx512(double* A, size_t dim, const double* v, double scale) {
    for (size_t i = 0; i < dim; ++i) {
        const double c = -scale * v[i];
        if (c == 0.0) continue;
        const __m512d vc = _mm512_set1_pd(c);
        double* row = A + i * dim;
        size_t j = i;
        for (; j + 8 <= dim; j += 8) {
            const __m512d vj = _mm512_loadu_pd(v + j);
            const __m512d vr = _mm512_loadu_pd(row + j);
            _mm512_storeu_pd(row + j, _mm512_fmadd_pd(vc, vj, vr));
        }
        for (; j < dim; ++j) {
            row[j] += c * v[j];
        }
    }
}

QUICKMAFFS_SURV_NOINLINE QUICKMAFFS_SURV_TARGET_AVX2
static void sym_rank1_sub_avx2(double* A, size_t dim, const double* v, double scale) {
    for (size_t i = 0; i < dim; ++i) {
        const double c = -scale * v[i];
        if (c == 0.0) continue;
        const __m256d vc = _mm256_set1_pd(c);
        double* row = A + i * dim;
        size_t j = i;
        for (; j + 4 <= dim; j += 4) {
            const __m256d vj = _mm256_loadu_pd(v + j);
            const __m256d vr = _mm256_loadu_pd(row + j);
            _mm256_storeu_pd(row + j, _mm256_fmadd_pd(vc, vj, vr));
        }
        for (; j < dim; ++j) {
            row[j] += c * v[j];
        }
    }
}

#endif  // QUICKMAFFS_SURV_HAS_RUNTIME_ISA

static void stage_b_eval_row_scalar(
    const double* eta0,
    const double* xw,
    double c_m,
    size_t len,
    double* w_row,
    double& out_s0,
    double& out_s1_x,
    double& out_max_abs_eta
) {
    double s0 = 0.0, s1 = 0.0, mx = 0.0;
    for (size_t i = 0; i < len; ++i) {
        const double eta = eta0[i] + c_m * xw[i];
        const double ae = std::abs(eta);
        if (ae > mx) mx = ae;
        const double wv = std::exp(clamp_d(eta, -30.0, 30.0));
        w_row[i] = wv;
        s0 += wv;
        s1 += wv * xw[i];
    }
    out_s0 = s0;
    out_s1_x = s1;
    out_max_abs_eta = mx;
}

static void stage_b_accum_lam_q2_scalar(
    const double* w_row,
    size_t len,
    double a0,
    double a1,
    double a2,
    double* lam0,
    double* lam1,
    double* lam2
) {
    for (size_t i = 0; i < len; ++i) {
        const double wv = w_row[i];
        lam0[i] += a0 * wv;
        lam1[i] += a1 * wv;
        lam2[i] += a2 * wv;
    }
}

static void stage_b_accum_lw_q2_scalar(
    const double* w_row,
    const double* xw,
    size_t len,
    double xbar_m,
    double dH0,
    double dH0_g1,
    double dH0_g2,
    double* acc_u0,
    double* acc_u1,
    double* acc_h00,
    double* acc_h01,
    double* acc_h11
) {
    for (size_t i = 0; i < len; ++i) {
        const double wv = w_row[i];
        const double dx = xw[i] - xbar_m;
        const double dx2 = dx * dx;
        const double e0 = dH0 * wv;
        const double e1 = dH0_g1 * wv;
        const double e2 = dH0_g2 * wv;
        acc_u0[i] += e0 * dx;
        acc_u1[i] += e1 * dx;
        acc_h00[i] += e0 * dx2;
        acc_h01[i] += e1 * dx2;
        acc_h11[i] += e2 * dx2;
    }
}

static void sym_rank1_sub_scalar(double* A, size_t dim, const double* v, double scale) {
    for (size_t i = 0; i < dim; ++i) {
        const double c = -scale * v[i];
        if (c == 0.0) continue;
        double* row = A + i * dim;
        for (size_t j = i; j < dim; ++j) {
            row[j] += c * v[j];
        }
    }
}

static inline void dispatch_eval_row(
    int isa,
    const double* eta0,
    const double* xw,
    double c_m,
    size_t len,
    double* w_row,
    double& s0,
    double& s1_x,
    double& max_abs_eta
) {
#if QUICKMAFFS_SURV_HAS_RUNTIME_ISA
    if (isa == 2) {
        stage_b_eval_row_avx512(eta0, xw, c_m, len, w_row, s0, s1_x, max_abs_eta);
        return;
    }
    if (isa == 1) {
        stage_b_eval_row_avx2(eta0, xw, c_m, len, w_row, s0, s1_x, max_abs_eta);
        return;
    }
#else
    (void)isa;
#endif
    stage_b_eval_row_scalar(eta0, xw, c_m, len, w_row, s0, s1_x, max_abs_eta);
}

static inline void dispatch_accum_lam_q2(
    int isa,
    const double* w_row,
    size_t len,
    double a0,
    double a1,
    double a2,
    double* lam0,
    double* lam1,
    double* lam2
) {
#if QUICKMAFFS_SURV_HAS_RUNTIME_ISA
    if (isa == 2) {
        stage_b_accum_lam_q2_avx512(w_row, len, a0, a1, a2, lam0, lam1, lam2);
        return;
    }
    if (isa == 1) {
        stage_b_accum_lam_q2_avx2(w_row, len, a0, a1, a2, lam0, lam1, lam2);
        return;
    }
#else
    (void)isa;
#endif
    stage_b_accum_lam_q2_scalar(w_row, len, a0, a1, a2, lam0, lam1, lam2);
}

static inline void dispatch_accum_lw_q2(
    int isa,
    const double* w_row,
    const double* xw,
    size_t len,
    double xbar_m,
    double dH0,
    double dH0_g1,
    double dH0_g2,
    double* acc_u0,
    double* acc_u1,
    double* acc_h00,
    double* acc_h01,
    double* acc_h11
) {
#if QUICKMAFFS_SURV_HAS_RUNTIME_ISA
    if (isa == 2) {
        stage_b_accum_lw_q2_avx512(w_row, xw, len, xbar_m, dH0, dH0_g1, dH0_g2, acc_u0, acc_u1, acc_h00, acc_h01, acc_h11);
        return;
    }
    if (isa == 1) {
        stage_b_accum_lw_q2_avx2(w_row, xw, len, xbar_m, dH0, dH0_g1, dH0_g2, acc_u0, acc_u1, acc_h00, acc_h01, acc_h11);
        return;
    }
#else
    (void)isa;
#endif
    stage_b_accum_lw_q2_scalar(w_row, xw, len, xbar_m, dH0, dH0_g1, dH0_g2, acc_u0, acc_u1, acc_h00, acc_h01, acc_h11);
}

static inline void dispatch_sym_rank1_sub(int isa, double* A, size_t dim, const double* v, double scale) {
#if QUICKMAFFS_SURV_HAS_RUNTIME_ISA
    if (isa == 2) {
        sym_rank1_sub_avx512(A, dim, v, scale);
        return;
    }
    if (isa == 1) {
        sym_rank1_sub_avx2(A, dim, v, scale);
        return;
    }
#else
    (void)isa;
#endif
    sym_rank1_sub_scalar(A, dim, v, scale);
}

// ===========================================================================
// 3. Small Symmetric Linear Algebra (Cholesky, Householder+QL Eigh, 2x2 CR2)
// ===========================================================================

// Solve (A + ridge * I) x = b for symmetric positive definite A (size n x n).
// Returns true on success via Cholesky; falls back to Gaussian elimination with partial pivoting.
static bool solve_sym_spd_or_lu(
    const double* A,
    const double* b,
    size_t n,
    double ridge,
    double* x,
    std::vector<double>& work
) {
    if (n == 0) return true;
    work.resize(n * n);
    double* L = work.data();
    std::memcpy(L, A, n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i) L[i * n + i] += ridge;

    // Attempt Cholesky L * L^T = A + ridge * I
    bool chol_ok = true;
    for (size_t i = 0; i < n; ++i) {
        double* row_i = L + i * n;
        for (size_t j = 0; j < i; ++j) {
            const double* row_j = L + j * n;
            double sum = row_i[j];
            for (size_t k = 0; k < j; ++k) sum -= row_i[k] * row_j[k];
            row_i[j] = sum / row_j[j];
        }
        double diag = row_i[i];
        for (size_t k = 0; k < i; ++k) diag -= row_i[k] * row_i[k];
        if (!(diag > 1e-30) || !std::isfinite(diag)) {
            chol_ok = false;
            break;
        }
        row_i[i] = std::sqrt(diag);
    }

    if (chol_ok) {
        for (size_t i = 0; i < n; ++i) {
            double sum = b[i];
            const double* row_i = L + i * n;
            for (size_t k = 0; k < i; ++k) sum -= row_i[k] * x[k];
            x[i] = sum / row_i[i];
        }
        for (size_t ii = n; ii-- > 0;) {
            double sum = x[ii];
            for (size_t k = ii + 1; k < n; ++k) sum -= L[k * n + ii] * x[k];
            x[ii] = sum / L[ii * n + ii];
        }
        return true;
    }

    // Fallback: Gaussian elimination with partial pivoting
    std::memcpy(L, A, n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i) {
        L[i * n + i] += ridge;
        x[i] = b[i];
    }
    for (size_t k = 0; k < n; ++k) {
        size_t piv = k;
        double max_v = std::abs(L[k * n + k]);
        for (size_t i = k + 1; i < n; ++i) {
            const double av = std::abs(L[i * n + k]);
            if (av > max_v) {
                max_v = av;
                piv = i;
            }
        }
        if (!(max_v > 1e-30) || !std::isfinite(max_v)) return false;
        if (piv != k) {
            for (size_t j = k; j < n; ++j) std::swap(L[k * n + j], L[piv * n + j]);
            std::swap(x[k], x[piv]);
        }
        const double inv_p = 1.0 / L[k * n + k];
        for (size_t i = k + 1; i < n; ++i) {
            const double f = L[i * n + k] * inv_p;
            L[i * n + k] = 0.0;
            for (size_t j = k + 1; j < n; ++j) L[i * n + j] -= f * L[k * n + j];
            x[i] -= f * x[k];
        }
    }
    for (size_t ii = n; ii-- > 0;) {
        double sum = x[ii];
        for (size_t j = ii + 1; j < n; ++j) sum -= L[ii * n + j] * x[j];
        x[ii] = sum / L[ii * n + ii];
    }
    return true;
}

// Householder tridiagonalization + implicit QL shift eigensolver (TRED2 + TQL2)
// Computes symmetric eigendecomposition A = Z * diag(d) * Z^T (Z stored row-major, columns are eigenvectors).
static bool sym_eigh_householder(
    const double* A,
    size_t n,
    double* d,
    double* Z,
    std::vector<double>& e_buf
) {
    if (n == 0) return true;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            Z[i * n + j] = 0.5 * (A[i * n + j] + A[j * n + i]);
        }
    }
    if (n == 1) {
        d[0] = Z[0];
        Z[0] = 1.0;
        return true;
    }
    e_buf.assign(n, 0.0);
    double* e = e_buf.data();

    // TRED2: Householder reduction to tridiagonal form
    for (size_t i = n - 1; i >= 1; --i) {
        const size_t l = i - 1;
        double h = 0.0;
        double scale = 0.0;
        if (l > 0) {
            for (size_t k = 0; k <= l; ++k) scale += std::abs(Z[i * n + k]);
            if (scale == 0.0) {
                e[i] = Z[i * n + l];
            } else {
                const double inv_scale = 1.0 / scale;
                for (size_t k = 0; k <= l; ++k) {
                    Z[i * n + k] *= inv_scale;
                    h += Z[i * n + k] * Z[i * n + k];
                }
                double f = Z[i * n + l];
                double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                Z[i * n + l] = f - g;
                f = 0.0;
                for (size_t j = 0; j <= l; ++j) {
                    Z[j * n + i] = Z[i * n + j] / h;
                    g = 0.0;
                    for (size_t k = 0; k <= j; ++k) g += Z[j * n + k] * Z[i * n + k];
                    for (size_t k = j + 1; k <= l; ++k) g += Z[k * n + j] * Z[i * n + k];
                    e[j] = g / h;
                    f += e[j] * Z[i * n + j];
                }
                const double hh = f / (h + h);
                for (size_t j = 0; j <= l; ++j) {
                    f = Z[i * n + j];
                    g = e[j] - hh * f;
                    e[j] = g;
                    for (size_t k = 0; k <= j; ++k) {
                        Z[j * n + k] -= (f * e[k] + g * Z[i * n + k]);
                    }
                }
            }
        } else {
            e[i] = Z[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (d[i] != 0.0) {
            for (size_t j = 0; j < i; ++j) {
                double g = 0.0;
                for (size_t k = 0; k < i; ++k) g += Z[i * n + k] * Z[k * n + j];
                for (size_t k = 0; k < i; ++k) Z[k * n + j] -= g * Z[k * n + i];
            }
        }
        d[i] = Z[i * n + i];
        Z[i * n + i] = 1.0;
        for (size_t j = 0; j < i; ++j) {
            Z[j * n + i] = 0.0;
            Z[i * n + j] = 0.0;
        }
    }

    // TQL2: Implicit QL with Wilkinson shift
    for (size_t i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (size_t l = 0; l < n; ++l) {
        int iter = 0;
        size_t m = l;
        do {
            for (m = l; m + 1 < n; ++m) {
                const double dd = std::abs(d[m]) + std::abs(d[m + 1]);
                if (std::abs(e[m]) <= 1e-15 * dd) break;
            }
            if (m != l) {
                if (++iter > 60) return false;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = std::hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? std::abs(r) : -std::abs(r)));
                double s = 1.0, c = 1.0, p = 0.0;
                for (size_t i = m; i-- > l;) {
                    double f = s * e[i];
                    const double b = c * e[i];
                    r = std::hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    for (size_t k = 0; k < n; ++k) {
                        const double t = Z[k * n + (i + 1)];
                        Z[k * n + (i + 1)] = s * Z[k * n + i] + c * t;
                        Z[k * n + i] = c * Z[k * n + i] - s * t;
                    }
                }
                if (r == 0.0 && m > l) continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }
    return true;
}

// Compute symmetric pseudoinverse A^+ (rcond=1e-12) in-place into A_pinv.
static bool sym_pinv_rcond(
    const double* A,
    size_t n,
    double rcond,
    double* A_pinv,
    std::vector<double>& d_buf,
    std::vector<double>& Z_buf,
    std::vector<double>& e_buf
) {
    if (n == 0) return true;
    d_buf.resize(n);
    Z_buf.resize(n * n);
    if (!sym_eigh_householder(A, n, d_buf.data(), Z_buf.data(), e_buf)) {
        return false;
    }
    double max_abs = 0.0;
    for (size_t k = 0; k < n; ++k) {
        if (std::abs(d_buf[k]) > max_abs) max_abs = std::abs(d_buf[k]);
    }
    const double tol = rcond * std::max(max_abs, 1e-300);
    for (size_t k = 0; k < n; ++k) {
        d_buf[k] = (d_buf[k] > tol) ? (1.0 / d_buf[k]) : 0.0;
    }
    const double* Z = Z_buf.data();
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i; j < n; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < n; ++k) {
                s += Z[i * n + k] * d_buf[k] * Z[j * n + k];
            }
            A_pinv[i * n + j] = s;
            A_pinv[j * n + i] = s;
        }
    }
    return true;
}

// Exact 2x2 symmetric eigendecomposition matching Python _sym2_eigh
static inline void sym2_eigh(
    double a, double b, double d,
    double& lam1, double& lam2,
    double& c, double& s
) {
    const double tr = 0.5 * (a + d);
    const double diff = 0.5 * (a - d);
    const double rad = std::hypot(diff, b);
    lam1 = tr + rad;
    lam2 = tr - rad;
    const double vx = (diff >= 0.0) ? (diff + rad) : b;
    const double vy = (diff >= 0.0) ? b : (rad - diff);
    const double nrm = std::hypot(vx, vy);
    if (nrm <= 0.0) {
        c = 1.0;
        s = 0.0;
    } else {
        c = vx / nrm;
        s = vy / nrm;
    }
}

static inline void spd_powers_q(
    int q,
    const double* M,
    double floor_rel,
    double* M_sq,
    double* M_ih,
    double* M_inv,
    double* evals
) {
    if (q == 1) {
        const double a = M[0];
        const double a_safe = std::max(a, 1e-300);
        const double sq = std::sqrt(a_safe);
        M_sq[0] = sq;
        M_ih[0] = 1.0 / sq;
        M_inv[0] = 1.0 / a_safe;
        evals[0] = a;
        return;
    }
    double l1, l2, c, s;
    sym2_eigh(M[0], 0.5 * (M[1] + M[2]), M[3], l1, l2, c, s);
    evals[0] = l1;
    evals[1] = l2;
    const double emax = std::max(std::max(l1, l2), 1e-100);
    const double fl = floor_rel * emax;
    const double e1 = std::max(l1, fl);
    const double e2 = std::max(l2, fl);
    const double sq1 = std::sqrt(e1), sq2 = std::sqrt(e2);
    const double ih1 = 1.0 / sq1, ih2 = 1.0 / sq2;
    const double iv1 = 1.0 / e1, iv2 = 1.0 / e2;
    const double c2 = c * c, s2 = s * s, cs = c * s;

    M_sq[0] = sq1 * c2 + sq2 * s2;
    M_sq[1] = M_sq[2] = (sq1 - sq2) * cs;
    M_sq[3] = sq1 * s2 + sq2 * c2;

    M_ih[0] = ih1 * c2 + ih2 * s2;
    M_ih[1] = M_ih[2] = (ih1 - ih2) * cs;
    M_ih[3] = ih1 * s2 + ih2 * c2;

    M_inv[0] = iv1 * c2 + iv2 * s2;
    M_inv[1] = M_inv[2] = (iv1 - iv2) * cs;
    M_inv[3] = iv1 * s2 + iv2 * c2;
}

// Exact single-gene CR2 + cancellation-free O(H) HTZ eta + 1-df Bell-McCaffrey df_BM
// Matches Python `_cr2_q_and_marginal_from_blocks` to < 1e-14.
struct Cr2Scratch {
    std::vector<double> S_act;
    std::vector<double> M_h;
    std::vector<double> v_M;
    std::vector<double> det_M;
    std::vector<double> d_hk;
    std::vector<double> w_hk;
};

static bool cr2_q_and_marginal_single(
    int q,
    size_t H,
    const double* U_h_prof,  // [H * q]
    const double* H_h_ww,    // [H * q * q]
    const double* I_ww,      // [q * q]
    const double* I_prof,    // [q * q]
    const double* beta_w,    // [q]
    bool ok_base,
    bool is_already_fit,
    double* out_V_cr2,       // [q * q]
    double* out_V_model,     // [q * q]
    double& out_eta_raw,
    double* out_df_marg,     // [q]
    double* out_e_h,         // [H * q] (may be null)
    double* out_orth_h,      // [H * q] (may be null)
    double* out_prec_h,      // [H * q] (may be null)
    Cr2Scratch& sc
) {
    double I_ww_sq[4] = {}, I_ww_ih[4] = {}, I_ww_inv[4] = {}, eig_ww[2] = {};
    double I_pr_sq[4] = {}, I_pr_ih[4] = {}, V_mod[4] = {}, eig_pr[2] = {};
    spd_powers_q(q, I_ww, 1e-12, I_ww_sq, I_ww_ih, I_ww_inv, eig_ww);
    spd_powers_q(q, I_prof, 1e-12, I_pr_sq, I_pr_ih, V_mod, eig_pr);

    bool full_rank;
    if (q == 2) {
        const double tr_prof = I_prof[0] + I_prof[3];
        full_rank = (tr_prof > 1e-8) && (std::min(eig_pr[0], eig_pr[1]) > 1e-10 * tr_prof);
    } else {
        full_rank = (I_prof[0] > 1e-8);
    }

    bool fin_bw = true;
    for (int k = 0; k < q; ++k) {
        if (!std::isfinite(beta_w[k])) fin_bw = false;
    }

    const size_t qs = static_cast<size_t>(q);
    const size_t qq = qs * qs;
    sc.S_act.resize(H * qq);
    sc.M_h.resize(H * qq);
    const size_t vm_dim = (q == 1) ? 1 : 3;
    sc.v_M.resize(H * vm_dim);
    if (q == 2) sc.det_M.resize(H);

    double max_lam_S = -1e300;
    size_t n_act_h = 0;

    double b_whit[2] = {0.0, 0.0};
    if (q == 1) {
        b_whit[0] = I_pr_sq[0] * beta_w[0];
    } else {
        b_whit[0] = I_pr_sq[0] * beta_w[0] + I_pr_sq[1] * beta_w[1];
        b_whit[1] = I_pr_sq[2] * beta_w[0] + I_pr_sq[3] * beta_w[1];
    }

    double Vc[4] = {0.0, 0.0, 0.0, 0.0};
    double T_mat[4] = {0.0, 0.0, 0.0, 0.0};
    double diag_eta = 0.0;
    size_t h_dom = 0;
    double best_vm2 = -1.0;

    for (size_t h = 0; h < H; ++h) {
        double S[4], A_h[4], Sa[4], Mh[4];
        if (q == 1) {
            const double sh = I_ww_ih[0] * H_h_ww[h] * I_ww_ih[0];
            S[0] = sh;
            if (sh > max_lam_S) max_lam_S = sh;
            const double sp = std::max(sh, 0.0);
            if (sp > 1e-6) ++n_act_h;
            const bool ok_e = (sh < 1.0 - 1e-8);
            const double inv_sq = ok_e ? (1.0 / std::sqrt(std::max(1.0 - sh, 1e-8))) : 0.0;
            A_h[0] = inv_sq;
            Sa[0] = ok_e ? sp : 0.0;
            Mh[0] = ok_e ? (sp * inv_sq) : 0.0;
            sc.S_act[h] = Sa[0];
            sc.M_h[h] = Mh[0];
            sc.v_M[h] = Mh[0];
            const double vm2 = Mh[0] * Mh[0];
            if (vm2 > best_vm2) {
                best_vm2 = vm2;
                h_dom = h;
            }
            T_mat[0] += Sa[0];
            diag_eta += 2.0 * Sa[0] * Sa[0];

            const double s_bw = S[0] * b_whit[0];
            double g_fit0, g_null0;
            if (is_already_fit) {
                g_fit0 = U_h_prof[h] * I_pr_ih[0];
                g_null0 = g_fit0 + s_bw;
            } else {
                g_null0 = U_h_prof[h] * I_pr_ih[0];
                g_fit0 = g_null0 - s_bw;
            }
            const double z0 = A_h[0] * g_fit0;
            const double e0 = z0 * I_pr_ih[0];
            Vc[0] += e0 * e0;
            if (out_e_h) out_e_h[h] = e0;
            if (out_orth_h) out_orth_h[h] = g_null0 * I_pr_ih[0];
        } else {
            const double* Hh = H_h_ww + h * 4;
            // S = I_ww_ih @ Hh @ I_ww_ih
            const double t00 = I_ww_ih[0] * Hh[0] + I_ww_ih[1] * Hh[2];
            const double t01 = I_ww_ih[0] * Hh[1] + I_ww_ih[1] * Hh[3];
            const double t10 = I_ww_ih[2] * Hh[0] + I_ww_ih[3] * Hh[2];
            const double t11 = I_ww_ih[2] * Hh[1] + I_ww_ih[3] * Hh[3];
            S[0] = t00 * I_ww_ih[0] + t01 * I_ww_ih[2];
            const double s01 = t00 * I_ww_ih[1] + t01 * I_ww_ih[3];
            const double s10 = t10 * I_ww_ih[0] + t11 * I_ww_ih[2];
            S[1] = S[2] = 0.5 * (s01 + s10);
            S[3] = t10 * I_ww_ih[1] + t11 * I_ww_ih[3];

            double l1, l2, c, s;
            sym2_eigh(S[0], S[1], S[3], l1, l2, c, s);
            if (l1 > max_lam_S) max_lam_S = l1;
            if (l2 > max_lam_S) max_lam_S = l2;
            const double lp1 = std::max(l1, 0.0);
            const double lp2 = std::max(l2, 0.0);
            if (lp1 + lp2 > 1e-6) ++n_act_h;

            const bool ok1 = (l1 < 1.0 - 1e-8);
            const bool ok2 = (l2 < 1.0 - 1e-8);
            const double is1 = ok1 ? (1.0 / std::sqrt(std::max(1.0 - l1, 1e-8))) : 0.0;
            const double is2 = ok2 ? (1.0 / std::sqrt(std::max(1.0 - l2, 1e-8))) : 0.0;
            const double sa1 = ok1 ? lp1 : 0.0;
            const double sa2 = ok2 ? lp2 : 0.0;
            const double mh1 = ok1 ? (lp1 * is1) : 0.0;
            const double mh2 = ok2 ? (lp2 * is2) : 0.0;

            const double c2 = c * c, s2 = s * s, cs = c * s;
            A_h[0] = is1 * c2 + is2 * s2;
            A_h[1] = A_h[2] = (is1 - is2) * cs;
            A_h[3] = is1 * s2 + is2 * c2;

            Sa[0] = sa1 * c2 + sa2 * s2;
            Sa[1] = Sa[2] = (sa1 - sa2) * cs;
            Sa[3] = sa1 * s2 + sa2 * c2;

            Mh[0] = mh1 * c2 + mh2 * s2;
            Mh[1] = Mh[2] = (mh1 - mh2) * cs;
            Mh[3] = mh1 * s2 + mh2 * c2;

            std::memcpy(sc.S_act.data() + h * 4, Sa, 4 * sizeof(double));
            std::memcpy(sc.M_h.data() + h * 4, Mh, 4 * sizeof(double));
            const double vm0 = Mh[0];
            const double vm1 = SQRT_2 * Mh[1];
            const double vm2 = Mh[3];
            sc.v_M[h * 3 + 0] = vm0;
            sc.v_M[h * 3 + 1] = vm1;
            sc.v_M[h * 3 + 2] = vm2;
            const double vnorm2 = vm0 * vm0 + vm1 * vm1 + vm2 * vm2;
            if (vnorm2 > best_vm2) {
                best_vm2 = vnorm2;
                h_dom = h;
            }
            sc.det_M[h] = std::max(Mh[0] * Mh[3] - Mh[1] * Mh[1], 0.0);

            T_mat[0] += Sa[0];
            T_mat[1] += Sa[1];
            T_mat[2] += Sa[2];
            T_mat[3] += Sa[3];
            const double tr_c = Sa[0] + Sa[3];
            const double tr_c2 = Sa[0] * Sa[0] + 2.0 * Sa[1] * Sa[1] + Sa[3] * Sa[3];
            diag_eta += tr_c * tr_c + tr_c2;

            const double s_bw0 = S[0] * b_whit[0] + S[1] * b_whit[1];
            const double s_bw1 = S[2] * b_whit[0] + S[3] * b_whit[1];
            const double u0 = U_h_prof[h * 2 + 0];
            const double u1 = U_h_prof[h * 2 + 1];
            // u_ih = U_h_prof[h] @ I_pr_ih
            const double u_ih0 = u0 * I_pr_ih[0] + u1 * I_pr_ih[2];
            const double u_ih1 = u0 * I_pr_ih[1] + u1 * I_pr_ih[3];
            double gf0, gf1, gn0, gn1;
            if (is_already_fit) {
                gf0 = u_ih0; gf1 = u_ih1;
                gn0 = gf0 + s_bw0; gn1 = gf1 + s_bw1;
            } else {
                gn0 = u_ih0; gn1 = u_ih1;
                gf0 = gn0 - s_bw0; gf1 = gn1 - s_bw1;
            }
            const double z0 = A_h[0] * gf0 + A_h[1] * gf1;
            const double z1 = A_h[2] * gf0 + A_h[3] * gf1;
            const double e0 = z0 * I_pr_ih[0] + z1 * I_pr_ih[2];
            const double e1 = z0 * I_pr_ih[1] + z1 * I_pr_ih[3];
            Vc[0] += e0 * e0;
            Vc[1] += e0 * e1;
            Vc[3] += e1 * e1;
            if (out_e_h) {
                out_e_h[h * 2 + 0] = e0;
                out_e_h[h * 2 + 1] = e1;
            }
            if (out_orth_h) {
                out_orth_h[h * 2 + 0] = gn0 * I_pr_ih[0] + gn1 * I_pr_ih[2];
                out_orth_h[h * 2 + 1] = gn0 * I_pr_ih[1] + gn1 * I_pr_ih[3];
            }
        }
    }
    if (q == 2) Vc[2] = Vc[1];

    bool ok_b = ok_base && full_rank && (max_lam_S < 0.995) && (n_act_h >= 2) && fin_bw;

    // Cancellation-free O(H) Pustejovsky-Tipton HTZ eta
    const double tr_T = (q == 1) ? T_mat[0] : (T_mat[0] + T_mat[3]);
    const double tr_T2 = (q == 1) ? (T_mat[0] * T_mat[0]) : (T_mat[0] * T_mat[0] + 2.0 * T_mat[1] * T_mat[1] + T_mat[3] * T_mat[3]);
    const double num_eta = tr_T * tr_T + tr_T2;

    double t1_dom = 0.0;
    double G_vr[9] = {};
    double sum_nrm4 = 0.0;
    const double* v_dom = sc.v_M.data() + h_dom * vm_dim;
    for (size_t h = 0; h < H; ++h) {
        if (h == h_dom) continue;
        const double* vh = sc.v_M.data() + h * vm_dim;
        double dot = 0.0, nrm2 = 0.0;
        for (size_t a = 0; a < vm_dim; ++a) {
            dot += vh[a] * v_dom[a];
            nrm2 += vh[a] * vh[a];
            for (size_t b = 0; b < vm_dim; ++b) G_vr[a * vm_dim + b] += vh[a] * vh[b];
        }
        t1_dom += 2.0 * dot * dot;
        sum_nrm4 += nrm2 * nrm2;
    }
    double sum_G2 = 0.0;
    for (size_t idx = 0; idx < vm_dim * vm_dim; ++idx) sum_G2 += G_vr[idx] * G_vr[idx];
    const double off_tr_sq = t1_dom + std::max(sum_G2 - sum_nrm4, 0.0);

    double off_eta;
    if (q == 1) {
        off_eta = 2.0 * off_tr_sq;
    } else {
        const double det_dom = sc.det_M[h_dom];
        double sum_dr = 0.0, sum_dr2 = 0.0;
        for (size_t h = 0; h < H; ++h) {
            if (h == h_dom) continue;
            const double dh = sc.det_M[h];
            sum_dr += dh;
            sum_dr2 += dh * dh;
        }
        const double off_det = 2.0 * det_dom * sum_dr + std::max(sum_dr * sum_dr - sum_dr2, 0.0);
        off_eta = std::max(2.0 * off_tr_sq - 2.0 * off_det, 0.0);
    }

    const double den_eta = std::max(diag_eta + off_eta, 1e-30);
    out_eta_raw = (ok_b && (num_eta > 1e-12)) ? (num_eta / den_eta) : 1.0;

    // Marginal 1-df Bell-McCaffrey df_BM and per-hospital precision share
    sc.d_hk.resize(H);
    sc.w_hk.resize(H * static_cast<size_t>(q));
    for (int k = 0; k < q; ++k) {
        double u_k[2] = {0.0, 0.0};
        if (q == 1) {
            u_k[0] = (I_pr_ih[0] >= 0.0) ? 1.0 : -1.0;
        } else {
            const double cw0 = I_pr_ih[0 * 2 + k];
            const double cw1 = I_pr_ih[1 * 2 + k];
            const double cn = std::sqrt(std::max(cw0 * cw0 + cw1 * cw1, 1e-300));
            u_k[0] = cw0 / cn;
            u_k[1] = cw1 / cn;
        }
        double d_tot = 0.0, sum_d2 = 0.0;
        size_t h_dk = 0;
        double best_wn2 = -1.0;
        for (size_t h = 0; h < H; ++h) {
            double dh, wh0, wh1 = 0.0, wn2;
            if (q == 1) {
                dh = sc.S_act[h];
                wh0 = sc.M_h[h] * u_k[0];
                wn2 = wh0 * wh0;
                sc.w_hk[h] = wh0;
            } else {
                const double* Sa = sc.S_act.data() + h * 4;
                const double* Mh = sc.M_h.data() + h * 4;
                dh = u_k[0] * (Sa[0] * u_k[0] + Sa[1] * u_k[1]) + u_k[1] * (Sa[2] * u_k[0] + Sa[3] * u_k[1]);
                wh0 = Mh[0] * u_k[0] + Mh[1] * u_k[1];
                wh1 = Mh[2] * u_k[0] + Mh[3] * u_k[1];
                wn2 = wh0 * wh0 + wh1 * wh1;
                sc.w_hk[h * 2 + 0] = wh0;
                sc.w_hk[h * 2 + 1] = wh1;
            }
            sc.d_hk[h] = dh;
            d_tot += dh;
            sum_d2 += dh * dh;
            if (wn2 > best_wn2) {
                best_wn2 = wn2;
                h_dk = h;
            }
        }
        double off_dom = 0.0;
        double G_wk[4] = {};
        double sum_wn4 = 0.0;
        const double* w_dom = sc.w_hk.data() + h_dk * static_cast<size_t>(q);
        for (size_t h = 0; h < H; ++h) {
            if (h == h_dk) continue;
            const double* wh = sc.w_hk.data() + h * static_cast<size_t>(q);
            double dot = 0.0, wn2 = 0.0;
            for (int a = 0; a < q; ++a) {
                dot += wh[a] * w_dom[a];
                wn2 += wh[a] * wh[a];
                for (int b = 0; b < q; ++b) G_wk[a * q + b] += wh[a] * wh[b];
            }
            off_dom += 2.0 * dot * dot;
            sum_wn4 += wn2 * wn2;
        }
        double sum_Gw2 = 0.0;
        for (int idx = 0; idx < q * q; ++idx) sum_Gw2 += G_wk[idx] * G_wk[idx];
        const double off_rest = std::max(sum_Gw2 - sum_wn4, 0.0);
        const double den_k = std::max(sum_d2 + off_dom + off_rest, 1e-30);
        out_df_marg[k] = (ok_b && (d_tot > 1e-12)) ? ((d_tot * d_tot) / den_k) : 1.0;

        if (out_prec_h) {
            const double vm_kk = std::max(V_mod[k * q + k], 1e-300);
            const double inv_den = 1.0 / (std::max(d_tot, 1e-300) * vm_kk);
            for (size_t h = 0; h < H; ++h) {
                out_prec_h[h * static_cast<size_t>(q) + static_cast<size_t>(k)] = ok_b ? (sc.d_hk[h] * inv_den) : 0.0;
            }
        }
    }

    if (q == 2) {
        ok_b = ok_b && (out_eta_raw > 1.0);
    } else {
        ok_b = ok_b && (out_df_marg[0] > 0.5);
    }

    std::memcpy(out_V_cr2, Vc, qq * sizeof(double));
    std::memcpy(out_V_model, V_mod, qq * sizeof(double));
    return ok_b;
}

// ===========================================================================
// 4. Median / Percentile Helpers for Mundlak Centering & Winsorization
// ===========================================================================

static double fast_median_inplace(double* arr, size_t n) {
    if (n == 0) return 0.0;
    const size_t mid = n / 2;
    std::nth_element(arr, arr + mid, arr + n);
    if ((n & 1u) != 0u) return arr[mid];
    const double hi = arr[mid];
    double lo = arr[0];
    for (size_t i = 1; i < mid; ++i) {
        if (arr[i] > lo) lo = arr[i];
    }
    return 0.5 * (lo + hi);
}

static double sorted_percentile_linear(const double* sorted_arr, size_t n, double p) {
    if (n == 0) return 0.0;
    if (n == 1) return sorted_arr[0];
    const double pos = (p / 100.0) * static_cast<double>(n - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return (1.0 - frac) * sorted_arr[lo] + frac * sorted_arr[hi];
}

// ===========================================================================
// 5. Stage A Restricted-Null & Stage B Full Joint Breslow Polish Helpers
// ===========================================================================

struct StageBWork {
    std::vector<double> eta0, x_b_i, w_row, w_1d;
    std::vector<double> xbar, xbar_pad, dH0, S0;
    std::vector<double> Lam0, Lam1, Lam2, M0_i, M1_i;
    std::vector<double> Pi, Zbar, M_hosp, Lam_hosp;
    std::vector<double> I_uu, I_zz, I_uz, I_wu0, I_wu1, I_wz0, I_wz1;
    std::vector<double> K_sc, g_sc, step, dlp0;
    std::vector<double> solve_w, eigh_d, eigh_Z, eigh_e;
    std::vector<double> K_nn_sc, K_nn_pinv, I_wn, U_h_w, H_h_ww, U_h_u_cox, U_h_nuis, U_h_fit, tmp_mat;
    std::vector<double> acc_u0, acc_u1, acc_h00, acc_h01, acc_h11;
    std::vector<double> H0_0_pad, A0_pad, B0_pad, A_z_pad, A_pi_pad;
    std::vector<double> bw_c, gam_c, u_c, dbw, dgm, duv;
    Cr2Scratch cr2_sc;
};

static bool polish_stage_a_single(
    int isa,
    size_t N, size_t M, size_t H, size_t r, int q,
    const double* x_w,
    const double* m_b_h,
    const double* Q_z,
    const int64_t* h_s,
    const double* d_s,
    const double* d_m,
    const double* g_m,
    const int64_t* first_ev_idx,
    const int64_t* m_of_i,
    double tau2_hat,
    double beta_b_init,
    const double* gamma_init,
    const double* u_init,
    int max_iter,
    double* out_U_prof,
    double* out_I_prof,
    double* out_beta_w,
    double& out_beta_b,
    double* out_gamma,
    double* out_u,
    double* out_V_cr2,
    double* out_V_model,
    double& out_eta_raw,
    double* out_df_marg,
    double* out_e_h,
    double* out_orth_h,
    double* out_prec_h,
    StageBWork& wk
) {
    const bool use_u = (tau2_hat > 0.0);
    const double tau = use_u ? std::sqrt(tau2_hat) : 0.0;
    const size_t dim = 1 + r + (use_u ? H : 0);

    wk.x_b_i.resize(N);
    for (size_t i = 0; i < N; ++i) wk.x_b_i[i] = m_b_h[h_s[i]];

    double beta_b = beta_b_init;
    wk.gam_c.assign(gamma_init, gamma_init + r);
    wk.u_c.assign(H, 0.0);
    if (use_u) std::memcpy(wk.u_c.data(), u_init, H * sizeof(double));

    wk.w_1d.resize(N);
    wk.S0.resize(M);
    wk.dH0.resize(M);
    wk.Pi.resize(M * H);
    wk.Zbar.resize(M * r);
    wk.H0_0_pad.resize(M + 1);
    wk.Lam0.resize(N);
    wk.M0_i.resize(N);
    wk.M_hosp.resize(H);
    wk.Lam_hosp.resize(H);
    wk.I_uu.resize(H * H);
    wk.I_zz.resize(r * r);
    wk.I_uz.resize(H * r);
    wk.A_z_pad.resize((M + 1) * r);
    wk.K_sc.resize(dim * dim);
    wk.g_sc.resize(dim);
    wk.step.resize(dim);
    wk.dlp0.resize(N);

    std::vector<double> cur_s0_h(H), cur_s1_z(r), I_bu(H), I_bz(r);
    double g_b = 0.0;
    std::vector<double> g_z(r), g_u(use_u ? H : 0);

    auto eval_a = [&](double bb, const double* gm, const double* uv,
                      double& out_ll, bool& out_clipped, double& out_g_raw) {
        out_clipped = false;
        double ll_ev = 0.0;
        for (size_t i = 0; i < N; ++i) {
            double lp = bb * wk.x_b_i[i];
            if (r > 0) {
                const double* qrow = Q_z + i * r;
                for (size_t j = 0; j < r; ++j) lp += qrow[j] * gm[j];
            }
            if (use_u) lp += uv[h_s[i]];
            if (std::abs(lp) >= 29.5) out_clipped = true;
            const double eta = clamp_d(lp, -30.0, 30.0);
            wk.w_1d[i] = std::exp(eta);
            if (d_s[i] > 0.5) ll_ev += d_s[i] * eta;
        }

        // Single backward sweep from N-1 down to 0 for S0, Pi, Zbar
        std::fill(cur_s0_h.begin(), cur_s0_h.end(), 0.0);
        std::fill(cur_s1_z.begin(), cur_s1_z.end(), 0.0);
        double cur_s0 = 0.0;
        size_t i_cur = N;
        for (size_t mm = M; mm-- > 0;) {
            const size_t fidx = static_cast<size_t>(first_ev_idx[mm]);
            while (i_cur > fidx) {
                --i_cur;
                const double wv = wk.w_1d[i_cur];
                cur_s0 += wv;
                cur_s0_h[h_s[i_cur]] += wv;
                if (r > 0) {
                    const double* qrow = Q_z + i_cur * r;
                    for (size_t j = 0; j < r; ++j) cur_s1_z[j] += wv * qrow[j];
                }
            }
            const double s0_s = std::max(cur_s0, 1e-300);
            wk.S0[mm] = s0_s;
            const double inv_s0 = 1.0 / s0_s;
            double* pi_row = wk.Pi.data() + mm * H;
            for (size_t h = 0; h < H; ++h) pi_row[h] = cur_s0_h[h] * inv_s0;
            if (r > 0) {
                double* zb_row = wk.Zbar.data() + mm * r;
                for (size_t j = 0; j < r; ++j) zb_row[j] = cur_s1_z[j] * inv_s0;
            }
        }

        double ll = ll_ev;
        wk.H0_0_pad[0] = 0.0;
        if (r > 0) std::fill(wk.A_z_pad.data(), wk.A_z_pad.data() + r, 0.0);
        for (size_t m = 0; m < M; ++m) {
            ll -= d_m[m] * std::log(wk.S0[m]);
            const double dh = d_m[m] / wk.S0[m];
            wk.dH0[m] = dh;
            wk.H0_0_pad[m + 1] = wk.H0_0_pad[m] + dh;
            if (r > 0) {
                const double* zb_m = wk.Zbar.data() + m * r;
                const double* az_prev = wk.A_z_pad.data() + m * r;
                double* az_next = wk.A_z_pad.data() + (m + 1) * r;
                for (size_t j = 0; j < r; ++j) az_next[j] = az_prev[j] + dh * zb_m[j];
            }
        }
        if (use_u) {
            double u2 = 0.0;
            for (size_t h = 0; h < H; ++h) u2 += uv[h] * uv[h];
            ll -= (0.5 / tau2_hat) * u2;
        }
        out_ll = ll;

        std::fill(wk.M_hosp.begin(), wk.M_hosp.end(), 0.0);
        std::fill(wk.Lam_hosp.begin(), wk.Lam_hosp.end(), 0.0);
        if (r > 0) {
            std::fill(g_z.begin(), g_z.end(), 0.0);
            std::fill(wk.I_zz.begin(), wk.I_zz.end(), 0.0);
            std::fill(wk.I_uz.begin(), wk.I_uz.end(), 0.0);
        }
        for (size_t i = 0; i < N; ++i) {
            const size_t mi = static_cast<size_t>(m_of_i[i]);
            const double wv = wk.w_1d[i];
            const double l0 = wv * wk.H0_0_pad[mi];
            const double m0 = d_s[i] - l0;
            wk.Lam0[i] = l0;
            wk.M0_i[i] = m0;
            const size_t h = static_cast<size_t>(h_s[i]);
            wk.M_hosp[h] += m0;
            wk.Lam_hosp[h] += l0;
            if (r > 0) {
                const double* qrow = Q_z + i * r;
                const double* az_i = wk.A_z_pad.data() + mi * r;
                double* iuz_h = wk.I_uz.data() + h * r;
                for (size_t j = 0; j < r; ++j) {
                    g_z[j] += m0 * qrow[j];
                    iuz_h[j] += l0 * qrow[j] - wv * az_i[j];
                    for (size_t k = j; k < r; ++k) {
                        wk.I_zz[j * r + k] += l0 * qrow[j] * qrow[k];
                    }
                }
            }
        }

        std::fill(wk.I_uu.begin(), wk.I_uu.end(), 0.0);
        for (size_t h = 0; h < H; ++h) wk.I_uu[h * H + h] = wk.Lam_hosp[h];
        for (size_t m = 0; m < M; ++m) {
            dispatch_sym_rank1_sub(isa, wk.I_uu.data(), H, wk.Pi.data() + m * H, d_m[m]);
            if (r > 0) {
                const double* zb_m = wk.Zbar.data() + m * r;
                for (size_t j = 0; j < r; ++j) {
                    for (size_t k = j; k < r; ++k) {
                        wk.I_zz[j * r + k] -= d_m[m] * zb_m[j] * zb_m[k];
                    }
                }
            }
        }
        for (size_t h = 0; h < H; ++h) {
            for (size_t hp = h + 1; hp < H; ++hp) {
                wk.I_uu[hp * H + h] = wk.I_uu[h * H + hp];
            }
        }
        for (size_t j = 0; j < r; ++j) {
            for (size_t k = j + 1; k < r; ++k) {
                wk.I_zz[k * r + j] = wk.I_zz[j * r + k];
            }
        }

        g_b = 0.0;
        double I_bb = 0.0;
        for (size_t h = 0; h < H; ++h) {
            g_b += m_b_h[h] * wk.M_hosp[h];
            double s_bu = 0.0;
            const double* row_u = wk.I_uu.data() + h * H;
            for (size_t hp = 0; hp < H; ++hp) s_bu += row_u[hp] * m_b_h[hp];
            I_bu[h] = s_bu;
            I_bb += m_b_h[h] * s_bu;
        }
        for (size_t j = 0; j < r; ++j) {
            double s_bz = 0.0;
            for (size_t h = 0; h < H; ++h) s_bz += wk.I_uz[h * r + j] * m_b_h[h];
            I_bz[j] = s_bz;
        }
        if (use_u) {
            for (size_t h = 0; h < H; ++h) g_u[h] = wk.M_hosp[h] - uv[h] / tau2_hat;
        }

        std::fill(wk.K_sc.begin(), wk.K_sc.end(), 0.0);
        wk.K_sc[0] = I_bb;
        wk.g_sc[0] = g_b;
        for (size_t j = 0; j < r; ++j) {
            wk.K_sc[1 + j] = I_bz[j];
            wk.K_sc[(1 + j) * dim] = I_bz[j];
            wk.g_sc[1 + j] = g_z[j];
            for (size_t k = 0; k < r; ++k) {
                wk.K_sc[(1 + j) * dim + (1 + k)] = wk.I_zz[j * r + k];
            }
        }
        if (use_u) {
            const size_t off = 1 + r;
            for (size_t h = 0; h < H; ++h) {
                wk.K_sc[off + h] = tau * I_bu[h];
                wk.K_sc[(off + h) * dim] = tau * I_bu[h];
                wk.g_sc[off + h] = tau * g_u[h];
                for (size_t j = 0; j < r; ++j) {
                    const double v = tau * wk.I_uz[h * r + j];
                    wk.K_sc[(1 + j) * dim + (off + h)] = v;
                    wk.K_sc[(off + h) * dim + (1 + j)] = v;
                }
                for (size_t hp = 0; hp < H; ++hp) {
                    wk.K_sc[(off + h) * dim + (off + hp)] = tau2_hat * wk.I_uu[h * H + hp] + ((h == hp) ? 1.0 : 0.0);
                }
            }
        }
        double gr = std::abs(g_b);
        for (size_t j = 0; j < r; ++j) gr = std::max(gr, std::abs(g_z[j]));
        if (use_u) {
            for (size_t h = 0; h < H; ++h) gr = std::max(gr, std::abs(g_u[h]));
        }
        out_g_raw = gr;
    };

    double ll = 0.0, g_raw = 0.0;
    bool clipped = false;
    eval_a(beta_b, wk.gam_c.data(), wk.u_c.data(), ll, clipped, g_raw);

    std::vector<double> cg(r), cu(H);
    for (int it = 0; it < max_iter; ++it) {
        if (g_raw < 1e-9 && !clipped) break;
        double k_diag_max = 1.0;
        for (size_t j = 0; j < dim; ++j) k_diag_max = std::max(k_diag_max, wk.K_sc[j * dim + j]);
        const double ridge = std::max(1e-10 * k_diag_max, 1e-12);
        if (!solve_sym_spd_or_lu(wk.K_sc.data(), wk.g_sc.data(), dim, ridge, wk.step.data(), wk.solve_w)) {
            return false;
        }
        double db = wk.step[0];
        wk.dgm.resize(r);
        for (size_t j = 0; j < r; ++j) wk.dgm[j] = wk.step[1 + j];
        wk.duv.assign(H, 0.0);
        if (use_u) {
            for (size_t h = 0; h < H; ++h) wk.duv[h] = tau * wk.step[1 + r + h];
        }
        double ml = 0.0;
        for (size_t i = 0; i < N; ++i) {
            double dl = db * wk.x_b_i[i];
            if (r > 0) {
                const double* qrow = Q_z + i * r;
                for (size_t j = 0; j < r; ++j) dl += qrow[j] * wk.dgm[j];
            }
            if (use_u) dl += wk.duv[h_s[i]];
            ml = std::max(ml, std::abs(dl));
        }
        if (ml > 2.5) {
            const double sc = 2.5 / ml;
            db *= sc;
            for (size_t j = 0; j < r; ++j) wk.dgm[j] *= sc;
            if (use_u) {
                for (size_t h = 0; h < H; ++h) wk.duv[h] *= sc;
            }
        }
        double alpha_ls = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < 15; ++ls) {
            const double cb = beta_b + alpha_ls * db;
            for (size_t j = 0; j < r; ++j) cg[j] = wk.gam_c[j] + alpha_ls * wk.dgm[j];
            for (size_t h = 0; h < H; ++h) cu[h] = wk.u_c[h] + alpha_ls * wk.duv[h];
            double ll_c = 0.0, gr_c = 0.0;
            bool cl_c = false;
            eval_a(cb, cg.data(), cu.data(), ll_c, cl_c, gr_c);
            if (std::isfinite(ll_c) && ll_c >= ll - 1e-12) {
                beta_b = cb;
                wk.gam_c.swap(cg);
                wk.u_c.swap(cu);
                ll = ll_c;
                clipped = cl_c;
                g_raw = gr_c;
                accepted = true;
                break;
            }
            alpha_ls *= 0.5;
        }
        if (!accepted) {
            eval_a(beta_b, wk.gam_c.data(), wk.u_c.data(), ll, clipped, g_raw);
            break;
        }
        double smax = std::abs(alpha_ls * db);
        for (size_t j = 0; j < r; ++j) smax = std::max(smax, std::abs(alpha_ls * wk.dgm[j]));
        if (use_u) {
            for (size_t h = 0; h < H; ++h) smax = std::max(smax, std::abs(alpha_ls * wk.duv[h]));
        }
        if (smax < 1e-8) break;
    }

    double max_lp_fin = 0.0;
    for (size_t i = 0; i < N; ++i) {
        double lp = beta_b * wk.x_b_i[i];
        if (r > 0) {
            const double* qrow = Q_z + i * r;
            for (size_t j = 0; j < r; ++j) lp += qrow[j] * wk.gam_c[j];
        }
        if (use_u) lp += wk.u_c[h_s[i]];
        max_lp_fin = std::max(max_lp_fin, std::abs(lp));
    }
    if (clipped || max_lp_fin >= 18.0 || g_raw > 1e-4) return false;

    // Exact score, profiled info, and hospital CR2 blocks at converged restricted null
    wk.K_nn_pinv.resize(dim * dim);
    if (!sym_pinv_rcond(wk.K_sc.data(), dim, 1e-12, wk.K_nn_pinv.data(), wk.eigh_d, wk.eigh_Z, wk.eigh_e)) {
        return false;
    }
    if (use_u) {
        const size_t off = 1 + r;
        for (size_t i = 0; i < dim; ++i) {
            const double di = (i >= off) ? tau : 1.0;
            for (size_t j = 0; j < dim; ++j) {
                const double dj = (j >= off) ? tau : 1.0;
                wk.K_nn_pinv[i * dim + j] *= (di * dj);
            }
        }
    }

    // xbar[m] via backward suffix sum of x_w * w_1d
    wk.xbar.resize(M);
    wk.xbar_pad.resize(M + 1);
    wk.xbar_pad[0] = 0.0;
    double cur_s1x = 0.0;
    size_t i_cur = N;
    for (size_t mm = M; mm-- > 0;) {
        const size_t fidx = static_cast<size_t>(first_ev_idx[mm]);
        while (i_cur > fidx) {
            --i_cur;
            cur_s1x += x_w[i_cur] * wk.w_1d[i_cur];
        }
        const double xb = cur_s1x / wk.S0[mm];
        wk.xbar[mm] = xb;
        wk.xbar_pad[mm + 1] = xb;
    }

    wk.A0_pad.resize(M + 1);
    wk.B0_pad.resize(M + 1);
    wk.A0_pad[0] = 0.0;
    wk.B0_pad[0] = 0.0;
    double sum_dm_xb2_0 = 0.0, sum_dm_xb2_1 = 0.0, sum_dm_xb2_2 = 0.0;
    std::vector<double> H0_1_pad, H0_2_pad, A1_pad, A2_pad, B1_pad, B2_pad, A_z1_pad;
    if (q == 2) {
        H0_1_pad.resize(M + 1); H0_2_pad.resize(M + 1);
        A1_pad.resize(M + 1); A2_pad.resize(M + 1);
        B1_pad.resize(M + 1); B2_pad.resize(M + 1);
        H0_1_pad[0] = H0_2_pad[0] = A1_pad[0] = A2_pad[0] = B1_pad[0] = B2_pad[0] = 0.0;
        if (r > 0) A_z1_pad.assign((M + 1) * r, 0.0);
    }
    for (size_t m = 0; m < M; ++m) {
        const double xb = wk.xbar[m], xb2 = xb * xb, dh = wk.dH0[m], dm = d_m[m];
        wk.A0_pad[m + 1] = wk.A0_pad[m] + xb * dh;
        wk.B0_pad[m + 1] = wk.B0_pad[m] + xb2 * dh;
        sum_dm_xb2_0 += dm * xb2;
        if (q == 2) {
            const double gm = g_m[m], gm2 = gm * gm;
            H0_1_pad[m + 1] = H0_1_pad[m] + gm * dh;
            H0_2_pad[m + 1] = H0_2_pad[m] + gm2 * dh;
            A1_pad[m + 1] = A1_pad[m] + gm * xb * dh;
            A2_pad[m + 1] = A2_pad[m] + gm2 * xb * dh;
            B1_pad[m + 1] = B1_pad[m] + gm * xb2 * dh;
            B2_pad[m + 1] = B2_pad[m] + gm2 * xb2 * dh;
            sum_dm_xb2_1 += dm * gm * xb2;
            sum_dm_xb2_2 += dm * gm2 * xb2;
            if (r > 0) {
                const double* zb_m = wk.Zbar.data() + m * r;
                const double* prev = A_z1_pad.data() + m * r;
                double* next = A_z1_pad.data() + (m + 1) * r;
                for (size_t j = 0; j < r; ++j) next[j] = prev[j] + (gm * dh) * zb_m[j];
            }
        }
    }

    double U_w[2] = {0.0, 0.0};
    double I_ww[4] = {0.0, 0.0, 0.0, 0.0};
    wk.I_wu0.assign(H, 0.0);
    wk.I_wu1.assign(H, 0.0);
    wk.I_wz0.assign(r, 0.0);
    wk.I_wz1.assign(r, 0.0);
    const size_t qs = static_cast<size_t>(q);
    const size_t qq = qs * qs;
    wk.U_h_w.assign(H * qs, 0.0);
    wk.H_h_ww.assign(H * qq, 0.0);

    for (size_t i = 0; i < N; ++i) {
        const size_t h = static_cast<size_t>(h_s[i]);
        const size_t mi = static_cast<size_t>(m_of_i[i]);
        const double x = x_w[i], x2 = x * x, wv = wk.w_1d[i];
        const double l0 = wk.Lam0[i], m0 = wk.M0_i[i];
        const double a0 = wk.A0_pad[mi], b0 = wk.B0_pad[mi], xbi = wk.xbar_pad[mi];

        U_w[0] += x * m0;
        I_ww[0] += l0 * x2;
        wk.I_wu0[h] += l0 * x - wv * a0;
        if (r > 0) {
            const double* qrow = Q_z + i * r;
            const double* az0 = wk.A_z_pad.data() + mi * r;
            for (size_t j = 0; j < r; ++j) wk.I_wz0[j] += x * (l0 * qrow[j] - wv * az0[j]);
        }
        wk.U_h_w[h * qs + 0] += x * m0 - d_s[i] * xbi + wv * a0;
        wk.H_h_ww[h * qq + 0] += wv * (wk.H0_0_pad[mi] * x2 - 2.0 * x * a0 + b0);

        if (q == 2) {
            const double g_i = (mi > 0) ? g_m[mi - 1] : 0.0;
            const double l1 = wv * H0_1_pad[mi];
            const double l2 = wv * H0_2_pad[mi];
            const double m1 = d_s[i] * g_i - l1;
            const double a1 = A1_pad[mi], a2 = A2_pad[mi], b1 = B1_pad[mi], b2 = B2_pad[mi];

            U_w[1] += x * m1;
            I_ww[1] += l1 * x2;
            I_ww[3] += l2 * x2;
            wk.I_wu1[h] += l1 * x - wv * a1;
            if (r > 0) {
                const double* qrow = Q_z + i * r;
                const double* az1 = A_z1_pad.data() + mi * r;
                for (size_t j = 0; j < r; ++j) wk.I_wz1[j] += x * (l1 * qrow[j] - wv * az1[j]);
            }
            wk.U_h_w[h * 2 + 1] += x * m1 - (d_s[i] * g_i) * xbi + wv * a1;
            const double h01 = wv * (H0_1_pad[mi] * x2 - 2.0 * x * a1 + b1);
            wk.H_h_ww[h * 4 + 1] += h01;
            wk.H_h_ww[h * 4 + 2] += h01;
            wk.H_h_ww[h * 4 + 3] += wv * (H0_2_pad[mi] * x2 - 2.0 * x * a2 + b2);
        }
    }
    I_ww[0] -= sum_dm_xb2_0;
    if (q == 2) {
        I_ww[1] -= sum_dm_xb2_1;
        I_ww[2] = I_ww[1];
        I_ww[3] -= sum_dm_xb2_2;
    }

    wk.I_wn.assign(static_cast<size_t>(q) * dim, 0.0);
    double iwb0 = 0.0, iwb1 = 0.0;
    for (size_t h = 0; h < H; ++h) {
        iwb0 += m_b_h[h] * wk.I_wu0[h];
        if (q == 2) iwb1 += m_b_h[h] * wk.I_wu1[h];
    }
    wk.I_wn[0] = iwb0;
    for (size_t j = 0; j < r; ++j) wk.I_wn[1 + j] = wk.I_wz0[j];
    if (use_u) {
        for (size_t h = 0; h < H; ++h) wk.I_wn[1 + r + h] = wk.I_wu0[h];
    }
    if (q == 2) {
        wk.I_wn[dim + 0] = iwb1;
        for (size_t j = 0; j < r; ++j) wk.I_wn[dim + 1 + j] = wk.I_wz1[j];
        if (use_u) {
            for (size_t h = 0; h < H; ++h) wk.I_wn[dim + 1 + r + h] = wk.I_wu1[h];
        }
    }

    // tmp_mat = K_nn_pinv @ I_wn.T  [dim x q]
    wk.tmp_mat.assign(dim * static_cast<size_t>(q), 0.0);
    for (size_t i = 0; i < dim; ++i) {
        const double* krow = wk.K_nn_pinv.data() + i * dim;
        for (int a = 0; a < q; ++a) {
            const double* iwn_a = wk.I_wn.data() + static_cast<size_t>(a) * dim;
            double s = 0.0;
            for (size_t j = 0; j < dim; ++j) s += krow[j] * iwn_a[j];
            wk.tmp_mat[i * static_cast<size_t>(q) + static_cast<size_t>(a)] = s;
        }
    }

    double I_prof[4] = {};
    for (int a = 0; a < q; ++a) {
        for (int b = 0; b < q; ++b) {
            double sub = 0.0;
            const double* iwn_a = wk.I_wn.data() + static_cast<size_t>(a) * dim;
            for (size_t j = 0; j < dim; ++j) sub += iwn_a[j] * wk.tmp_mat[j * static_cast<size_t>(q) + static_cast<size_t>(b)];
            I_prof[a * q + b] = I_ww[a * q + b] - sub;
        }
    }
    if (q == 2) {
        I_prof[1] = I_prof[2] = 0.5 * (I_prof[1] + I_prof[2]);
    }

    double bw[2] = {0.0, 0.0};
    if (q == 1) {
        if (I_prof[0] <= 1e-8) return false;
        bw[0] = U_w[0] / I_prof[0];
    } else {
        double l1, l2, c, s;
        sym2_eigh(I_prof[0], I_prof[1], I_prof[3], l1, l2, c, s);
        const double tr_p = I_prof[0] + I_prof[3];
        if (tr_p <= 1e-8 || std::min(l1, l2) <= 1e-10 * tr_p) return false;
        const double det = I_prof[0] * I_prof[3] - I_prof[1] * I_prof[1];
        bw[0] = (I_prof[3] * U_w[0] - I_prof[1] * U_w[1]) / det;
        bw[1] = (-I_prof[1] * U_w[0] + I_prof[0] * U_w[1]) / det;
    }

    // Hospital nuisance Lin-Wei scores at converged restricted null
    // U_h_u_cox = diag(M_hosp) - ev_hm @ Pi_pad + (Pi^T * d_m) @ Pi
    // Notice (Pi^T * d_m) @ Pi == diag(Lam_hosp) - I_uu!
    wk.U_h_u_cox.assign(H * H, 0.0);
    for (size_t h = 0; h < H; ++h) {
        for (size_t hp = 0; hp < H; ++hp) {
            wk.U_h_u_cox[h * H + hp] = ((h == hp) ? (wk.M_hosp[h] + wk.Lam_hosp[h]) : 0.0) - wk.I_uu[h * H + hp];
        }
    }
    for (size_t i = 0; i < N; ++i) {
        if (d_s[i] > 0.5 && m_of_i[i] > 0) {
            const size_t h = static_cast<size_t>(h_s[i]);
            const double* pi_m = wk.Pi.data() + static_cast<size_t>(m_of_i[i] - 1) * H;
            double* urow = wk.U_h_u_cox.data() + h * H;
            for (size_t hp = 0; hp < H; ++hp) urow[hp] -= d_s[i] * pi_m[hp];
        }
    }

    wk.U_h_nuis.assign(H * dim, 0.0);
    for (size_t h = 0; h < H; ++h) {
        const double* urow = wk.U_h_u_cox.data() + h * H;
        double ub = 0.0;
        for (size_t hp = 0; hp < H; ++hp) ub += urow[hp] * m_b_h[hp];
        wk.U_h_nuis[h * dim + 0] = ub;
        if (use_u) {
            for (size_t hp = 0; hp < H; ++hp) {
                wk.U_h_nuis[h * dim + 1 + r + hp] = urow[hp] - ((h == hp) ? (wk.u_c[h] / tau2_hat) : 0.0);
            }
        }
    }
    if (r > 0) {
        for (size_t i = 0; i < N; ++i) {
            const size_t h = static_cast<size_t>(h_s[i]);
            const size_t mi = static_cast<size_t>(m_of_i[i]);
            const double* qrow = Q_z + i * r;
            const double* az_i = wk.A_z_pad.data() + mi * r;
            const double* zb_i = (mi > 0) ? (wk.Zbar.data() + (mi - 1) * r) : nullptr;
            double* un_h = wk.U_h_nuis.data() + h * dim + 1;
            for (size_t j = 0; j < r; ++j) {
                un_h[j] += qrow[j] * wk.M0_i[i] - (zb_i ? zb_i[j] * d_s[i] : 0.0) + wk.w_1d[i] * az_i[j];
            }
        }
    }

    wk.U_h_fit.resize(H * static_cast<size_t>(q));
    for (size_t h = 0; h < H; ++h) {
        const double* un_h = wk.U_h_nuis.data() + h * dim;
        for (int a = 0; a < q; ++a) {
            double sub = 0.0;
            for (size_t j = 0; j < dim; ++j) sub += un_h[j] * wk.tmp_mat[j * static_cast<size_t>(q) + static_cast<size_t>(a)];
            wk.U_h_fit[h * static_cast<size_t>(q) + static_cast<size_t>(a)] =
                wk.U_h_w[h * static_cast<size_t>(q) + static_cast<size_t>(a)] - sub;
        }
    }

    const bool ok = cr2_q_and_marginal_single(
        q, H, wk.U_h_fit.data(), wk.H_h_ww.data(), I_ww, I_prof, bw,
        true, false, out_V_cr2, out_V_model, out_eta_raw, out_df_marg,
        out_e_h, out_orth_h, out_prec_h, wk.cr2_sc
    );
    if (!ok) return false;

    for (int a = 0; a < q; ++a) {
        out_U_prof[a] = U_w[a];
        out_beta_w[a] = bw[a];
    }
    std::memcpy(out_I_prof, I_prof, (static_cast<size_t>(q) * static_cast<size_t>(q)) * sizeof(double));
    out_beta_b = beta_b;
    if (r > 0) std::memcpy(out_gamma, wk.gam_c.data(), r * sizeof(double));
    std::memcpy(out_u, wk.u_c.data(), H * sizeof(double));
    return true;
}

static bool polish_stage_b_single(
    int isa,
    size_t N, size_t M, size_t H, size_t r, int q,
    const double* x_w,
    const double* m_b_h,
    bool has_b,
    const double* Q_z,
    const int64_t* h_s,
    const double* d_s,
    const double* d_m,
    const double* g_m,
    const int64_t* first_ev_idx,
    const int64_t* m_of_i,
    double tau2_hat,
    const double* beta_w_init,
    double beta_b_init,
    const double* gamma_init,
    const double* u_init,
    int max_iter,
    double* out_U_prof,
    double* out_I_prof,
    double* out_beta_w,
    double* out_V_cr2,
    double* out_V_model,
    double& out_eta_raw,
    double* out_df_marg,
    double* out_e_h,
    double* out_orth_h,
    double* out_prec_h,
    StageBWork& wk
) {
    const bool use_u = (tau2_hat > 0.0);
    const double tau = use_u ? std::sqrt(tau2_hat) : 0.0;
    const size_t n_b = has_b ? 1 : 0;
    const size_t n_nuis = n_b + r + (use_u ? H : 0);
    const size_t dim = static_cast<size_t>(q) + n_nuis;
    const size_t first0 = (M > 0) ? static_cast<size_t>(first_ev_idx[0]) : N;

    wk.x_b_i.resize(N);
    if (has_b) {
        for (size_t i = 0; i < N; ++i) wk.x_b_i[i] = m_b_h[h_s[i]];
    } else {
        std::fill(wk.x_b_i.begin(), wk.x_b_i.end(), 0.0);
    }

    double bw[2] = {beta_w_init[0], (q == 2) ? beta_w_init[1] : 0.0};
    double bb = has_b ? beta_b_init : 0.0;
    wk.gam_c.assign(gamma_init, gamma_init + r);
    wk.u_c.assign(H, 0.0);
    if (use_u) std::memcpy(wk.u_c.data(), u_init, H * sizeof(double));

    wk.eta0.resize(N);
    wk.w_row.resize(N);
    wk.w_1d.resize(N);
    wk.xbar.resize(M);
    wk.xbar_pad.resize(M + 1);
    wk.dH0.resize(M);
    wk.S0.resize(M);
    wk.Lam0.resize(N);
    wk.Lam1.resize(N);
    wk.Lam2.resize(N);
    wk.M0_i.resize(N);
    wk.M1_i.resize(N);
    wk.Pi.resize(M * H);
    wk.Zbar.resize(M * r);
    wk.M_hosp.resize(H);
    wk.Lam_hosp.resize(H);
    wk.I_uu.resize(H * H);
    wk.I_zz.resize(r * r);
    wk.I_uz.resize(H * r);
    wk.I_wu0.resize(H);
    wk.I_wu1.resize(H);
    wk.I_wz0.resize(r);
    wk.I_wz1.resize(r);
    wk.K_sc.resize(dim * dim);
    wk.g_sc.resize(dim);
    wk.step.resize(dim);
    wk.dlp0.resize(N);
    wk.H0_0_pad.resize(M + 1);

    std::vector<double> cur_s0_h(H), cur_s1_z(r), pi_m(H), zbar_m(r);
    std::vector<double> sum_dm_xb_pi0(H), sum_dm_xb_pi1(H), sum_dm_xb_zb0(r), sum_dm_xb_zb1(r);
    std::vector<double> I_bu(H), I_bz(r), g_z(r), g_u(use_u ? H : 0);

    double I_ww_cur[4] = {};
    double max_abs_eta_cur = 0.0;

    auto eval_full = [&](const double* bw_in, double bb_in, const double* gm_in, const double* uv_in,
                         double& out_ll, bool& out_clipped, double& out_g_raw, double& out_max_eta) {
        out_clipped = false;
        out_max_eta = 0.0;
        for (size_t i = 0; i < N; ++i) {
            double e0 = bw_in[0] * x_w[i];
            if (has_b) e0 += bb_in * wk.x_b_i[i];
            if (r > 0) {
                const double* qrow = Q_z + i * r;
                for (size_t j = 0; j < r; ++j) e0 += qrow[j] * gm_in[j];
            }
            if (use_u) e0 += uv_in[h_s[i]];
            wk.eta0[i] = e0;
        }

        double ll_ev = 0.0;
        for (size_t i = 0; i < N; ++i) {
            if (d_s[i] > 0.5 && m_of_i[i] > 0) {
                const size_t mm = static_cast<size_t>(m_of_i[i] - 1);
                const double e_ev = (q == 2) ? (wk.eta0[i] + bw_in[1] * g_m[mm] * x_w[i]) : wk.eta0[i];
                ll_ev += d_s[i] * clamp_d(e_ev, -30.0, 30.0);
            }
        }

        std::fill(wk.I_uu.begin(), wk.I_uu.end(), 0.0);
        if (r > 0) {
            std::fill(wk.I_zz.begin(), wk.I_zz.end(), 0.0);
            std::fill(wk.I_uz.begin(), wk.I_uz.end(), 0.0);
        }
        std::fill(sum_dm_xb_pi0.begin(), sum_dm_xb_pi0.end(), 0.0);
        std::fill(sum_dm_xb_zb0.begin(), sum_dm_xb_zb0.end(), 0.0);
        if (q == 2) {
            std::fill(sum_dm_xb_pi1.begin(), sum_dm_xb_pi1.end(), 0.0);
            std::fill(sum_dm_xb_zb1.begin(), sum_dm_xb_zb1.end(), 0.0);
        }

        double sum_dm_xb2_0 = 0.0, sum_dm_xb2_1 = 0.0, sum_dm_xb2_2 = 0.0;
        double ll_den = 0.0;

        if (q == 1) {
            // Fast O(N + M*H) time-invariant sweep for q == 1 (ZERO M*N exp!)
            for (size_t i = 0; i < first0; ++i) wk.w_1d[i] = 0.0;
            for (size_t i = first0; i < N; ++i) {
                const double e0 = wk.eta0[i];
                const double ae = std::abs(e0);
                if (ae > out_max_eta) out_max_eta = ae;
                if (ae >= 29.5) out_clipped = true;
                wk.w_1d[i] = std::exp(clamp_d(e0, -30.0, 30.0));
            }
            std::fill(cur_s0_h.begin(), cur_s0_h.end(), 0.0);
            std::fill(cur_s1_z.begin(), cur_s1_z.end(), 0.0);
            double cur_s0 = 0.0, cur_s1x = 0.0;
            size_t i_cur = N;
            for (size_t mm = M; mm-- > 0;) {
                const size_t fidx = static_cast<size_t>(first_ev_idx[mm]);
                while (i_cur > fidx) {
                    --i_cur;
                    const double wv = wk.w_1d[i_cur];
                    cur_s0 += wv;
                    cur_s1x += wv * x_w[i_cur];
                    cur_s0_h[h_s[i_cur]] += wv;
                    if (r > 0) {
                        const double* qrow = Q_z + i_cur * r;
                        for (size_t j = 0; j < r; ++j) cur_s1_z[j] += wv * qrow[j];
                    }
                }
                const double s0_s = std::max(cur_s0, 1e-300);
                wk.S0[mm] = s0_s;
                const double inv_s0 = 1.0 / s0_s;
                wk.xbar[mm] = cur_s1x * inv_s0;
                double* pi_row = wk.Pi.data() + mm * H;
                for (size_t h = 0; h < H; ++h) pi_row[h] = cur_s0_h[h] * inv_s0;
                if (r > 0) {
                    double* zb_row = wk.Zbar.data() + mm * r;
                    for (size_t j = 0; j < r; ++j) zb_row[j] = cur_s1_z[j] * inv_s0;
                }
            }
            wk.H0_0_pad[0] = 0.0;
            for (size_t m = 0; m < M; ++m) {
                const double dm = d_m[m];
                ll_den += dm * std::log(wk.S0[m]);
                const double dh = dm / wk.S0[m];
                wk.dH0[m] = dh;
                wk.H0_0_pad[m + 1] = wk.H0_0_pad[m] + dh;
                const double xb = wk.xbar[m];
                sum_dm_xb2_0 += dm * xb * xb;
                const double* pi_row = wk.Pi.data() + m * H;
                dispatch_sym_rank1_sub(isa, wk.I_uu.data(), H, pi_row, dm);
                const double dm_xb = dm * xb;
                for (size_t h = 0; h < H; ++h) sum_dm_xb_pi0[h] += dm_xb * pi_row[h];
                if (r > 0) {
                    const double* zb_row = wk.Zbar.data() + m * r;
                    for (size_t j = 0; j < r; ++j) {
                        sum_dm_xb_zb0[j] += dm_xb * zb_row[j];
                        for (size_t k = j; k < r; ++k) wk.I_zz[j * r + k] -= dm * zb_row[j] * zb_row[k];
                        for (size_t h = 0; h < H; ++h) wk.I_uz[h * r + j] -= dm * pi_row[h] * zb_row[j];
                    }
                }
            }
            for (size_t i = 0; i < N; ++i) {
                wk.Lam0[i] = wk.w_1d[i] * wk.H0_0_pad[static_cast<size_t>(m_of_i[i])];
            }
        } else {
            // Fast L1-resident row-by-row FMV streaming for q == 2 (ZERO (M, N) heap allocations!)
            std::fill(wk.Lam0.begin(), wk.Lam0.end(), 0.0);
            std::fill(wk.Lam1.begin(), wk.Lam1.end(), 0.0);
            std::fill(wk.Lam2.begin(), wk.Lam2.end(), 0.0);
            for (size_t m = 0; m < M; ++m) {
                const size_t i0 = static_cast<size_t>(first_ev_idx[m]);
                const size_t len = N - i0;
                const double gm = g_m[m];
                const double c_m = bw_in[1] * gm;
                double s0 = 0.0, s1_x = 0.0, mx_row = 0.0;
                dispatch_eval_row(isa, wk.eta0.data() + i0, x_w + i0, c_m, len, wk.w_row.data() + i0, s0, s1_x, mx_row);
                if (mx_row > out_max_eta) out_max_eta = mx_row;
                if (mx_row >= 29.5) out_clipped = true;

                const double s0_s = std::max(s0, 1e-300);
                const double inv_s0 = 1.0 / s0_s;
                const double dm = d_m[m];
                const double dh = dm * inv_s0;
                const double xb = s1_x * inv_s0;
                wk.S0[m] = s0_s;
                wk.dH0[m] = dh;
                wk.xbar[m] = xb;
                ll_den += dm * std::log(s0_s);

                dispatch_accum_lam_q2(
                    isa, wk.w_row.data() + i0, len, dh, dh * gm, dh * gm * gm,
                    wk.Lam0.data() + i0, wk.Lam1.data() + i0, wk.Lam2.data() + i0
                );

                std::fill(pi_m.begin(), pi_m.end(), 0.0);
                if (r > 0) std::fill(zbar_m.begin(), zbar_m.end(), 0.0);
                for (size_t i = i0; i < N; ++i) {
                    const double wv = wk.w_row[i];
                    pi_m[h_s[i]] += wv;
                    if (r > 0) {
                        const double* qrow = Q_z + i * r;
                        for (size_t j = 0; j < r; ++j) zbar_m[j] += wv * qrow[j];
                    }
                }
                double* pi_row = wk.Pi.data() + m * H;
                for (size_t h = 0; h < H; ++h) pi_row[h] = pi_m[h] * inv_s0;
                if (r > 0) {
                    double* zb_row = wk.Zbar.data() + m * r;
                    for (size_t j = 0; j < r; ++j) zb_row[j] = zbar_m[j] * inv_s0;
                }

                const double dm_xb = dm * xb;
                const double dm_gm = dm * gm;
                const double dm_gm_xb = dm_gm * xb;
                sum_dm_xb2_0 += dm_xb * xb;
                sum_dm_xb2_1 += dm_gm_xb * xb;
                sum_dm_xb2_2 += (dm_gm * gm) * xb * xb;
                dispatch_sym_rank1_sub(isa, wk.I_uu.data(), H, pi_row, dm);
                for (size_t h = 0; h < H; ++h) {
                    sum_dm_xb_pi0[h] += dm_xb * pi_row[h];
                    sum_dm_xb_pi1[h] += dm_gm_xb * pi_row[h];
                }
                if (r > 0) {
                    const double* zb_row = wk.Zbar.data() + m * r;
                    for (size_t j = 0; j < r; ++j) {
                        sum_dm_xb_zb0[j] += dm_xb * zb_row[j];
                        sum_dm_xb_zb1[j] += dm_gm_xb * zb_row[j];
                        for (size_t k = j; k < r; ++k) wk.I_zz[j * r + k] -= dm * zb_row[j] * zb_row[k];
                        for (size_t h = 0; h < H; ++h) wk.I_uz[h * r + j] -= dm * pi_row[h] * zb_row[j];
                    }
                }
            }
        }

        double ll = ll_ev - ll_den;
        if (use_u) {
            double u2 = 0.0;
            for (size_t h = 0; h < H; ++h) u2 += uv_in[h] * uv_in[h];
            ll -= (0.5 / tau2_hat) * u2;
        }
        out_ll = ll;

        double g_w[2] = {0.0, 0.0};
        I_ww_cur[0] = I_ww_cur[1] = I_ww_cur[2] = I_ww_cur[3] = 0.0;
        std::fill(wk.M_hosp.begin(), wk.M_hosp.end(), 0.0);
        std::fill(wk.Lam_hosp.begin(), wk.Lam_hosp.end(), 0.0);
        std::fill(wk.I_wu0.begin(), wk.I_wu0.end(), 0.0);
        if (q == 2) std::fill(wk.I_wu1.begin(), wk.I_wu1.end(), 0.0);
        if (r > 0) {
            std::fill(g_z.begin(), g_z.end(), 0.0);
            std::fill(wk.I_wz0.begin(), wk.I_wz0.end(), 0.0);
            if (q == 2) std::fill(wk.I_wz1.begin(), wk.I_wz1.end(), 0.0);
        }

        for (size_t i = 0; i < N; ++i) {
            const size_t h = static_cast<size_t>(h_s[i]);
            const double x = x_w[i], x2 = x * x;
            const double l0 = wk.Lam0[i];
            const double m0 = d_s[i] - l0;
            wk.M0_i[i] = m0;
            g_w[0] += x * m0;
            I_ww_cur[0] += l0 * x2;
            wk.M_hosp[h] += m0;
            wk.Lam_hosp[h] += l0;
            wk.I_wu0[h] += l0 * x;
            if (q == 2) {
                const size_t mi = static_cast<size_t>(m_of_i[i]);
                const double g_i = (mi > 0) ? g_m[mi - 1] : 0.0;
                const double l1 = wk.Lam1[i];
                const double l2 = wk.Lam2[i];
                const double m1 = d_s[i] * g_i - l1;
                wk.M1_i[i] = m1;
                g_w[1] += x * m1;
                I_ww_cur[1] += l1 * x2;
                I_ww_cur[3] += l2 * x2;
                wk.I_wu1[h] += l1 * x;
            }
            if (r > 0) {
                const double* qrow = Q_z + i * r;
                double* iuz_h = wk.I_uz.data() + h * r;
                const double l0x = l0 * x;
                const double l1x = (q == 2) ? (wk.Lam1[i] * x) : 0.0;
                for (size_t j = 0; j < r; ++j) {
                    const double qj = qrow[j];
                    g_z[j] += m0 * qj;
                    iuz_h[j] += l0 * qj;
                    wk.I_wz0[j] += l0x * qj;
                    if (q == 2) wk.I_wz1[j] += l1x * qj;
                    for (size_t k = j; k < r; ++k) wk.I_zz[j * r + k] += l0 * qj * qrow[k];
                }
            }
        }

        I_ww_cur[0] -= sum_dm_xb2_0;
        if (q == 2) {
            I_ww_cur[1] -= sum_dm_xb2_1;
            I_ww_cur[2] = I_ww_cur[1];
            I_ww_cur[3] -= sum_dm_xb2_2;
        }
        for (size_t h = 0; h < H; ++h) {
            wk.I_uu[h * H + h] += wk.Lam_hosp[h];
            for (size_t hp = h + 1; hp < H; ++hp) wk.I_uu[hp * H + h] = wk.I_uu[h * H + hp];
            wk.I_wu0[h] -= sum_dm_xb_pi0[h];
            if (q == 2) wk.I_wu1[h] -= sum_dm_xb_pi1[h];
        }
        for (size_t j = 0; j < r; ++j) {
            wk.I_wz0[j] -= sum_dm_xb_zb0[j];
            if (q == 2) wk.I_wz1[j] -= sum_dm_xb_zb1[j];
            for (size_t k = j + 1; k < r; ++k) wk.I_zz[k * r + j] = wk.I_zz[j * r + k];
        }

        // Assemble K_sc and g_sc
        std::fill(wk.K_sc.begin(), wk.K_sc.end(), 0.0);
        std::fill(wk.g_sc.begin(), wk.g_sc.end(), 0.0);
        for (int a = 0; a < q; ++a) {
            wk.g_sc[a] = g_w[a];
            for (int b = 0; b < q; ++b) wk.K_sc[a * dim + b] = I_ww_cur[a * q + b];
        }
        size_t off = static_cast<size_t>(q);
        double g_b_val = 0.0;
        if (has_b) {
            double I_bb = 0.0;
            for (size_t h = 0; h < H; ++h) {
                g_b_val += m_b_h[h] * wk.M_hosp[h];
                double s_bu = 0.0;
                const double* ru = wk.I_uu.data() + h * H;
                for (size_t hp = 0; hp < H; ++hp) s_bu += ru[hp] * m_b_h[hp];
                I_bu[h] = s_bu;
                I_bb += m_b_h[h] * s_bu;
            }
            wk.K_sc[off * dim + off] = I_bb;
            wk.g_sc[off] = g_b_val;
            double iwb0 = 0.0, iwb1 = 0.0;
            for (size_t h = 0; h < H; ++h) {
                iwb0 += m_b_h[h] * wk.I_wu0[h];
                if (q == 2) iwb1 += m_b_h[h] * wk.I_wu1[h];
            }
            wk.K_sc[0 * dim + off] = wk.K_sc[off * dim + 0] = iwb0;
            if (q == 2) wk.K_sc[1 * dim + off] = wk.K_sc[off * dim + 1] = iwb1;
            if (r > 0) {
                for (size_t j = 0; j < r; ++j) {
                    double s_bz = 0.0;
                    for (size_t h = 0; h < H; ++h) s_bz += wk.I_uz[h * r + j] * m_b_h[h];
                    wk.K_sc[off * dim + (off + 1 + j)] = s_bz;
                    wk.K_sc[(off + 1 + j) * dim + off] = s_bz;
                }
            }
            if (use_u) {
                const size_t uoff = off + 1 + r;
                for (size_t h = 0; h < H; ++h) {
                    wk.K_sc[off * dim + (uoff + h)] = tau * I_bu[h];
                    wk.K_sc[(uoff + h) * dim + off] = tau * I_bu[h];
                }
            }
            off += 1;
        }
        if (r > 0) {
            for (size_t j = 0; j < r; ++j) {
                wk.g_sc[off + j] = g_z[j];
                wk.K_sc[0 * dim + (off + j)] = wk.K_sc[(off + j) * dim + 0] = wk.I_wz0[j];
                if (q == 2) wk.K_sc[1 * dim + (off + j)] = wk.K_sc[(off + j) * dim + 1] = wk.I_wz1[j];
                for (size_t k = 0; k < r; ++k) wk.K_sc[(off + j) * dim + (off + k)] = wk.I_zz[j * r + k];
                if (use_u) {
                    const size_t uoff = off + r;
                    for (size_t h = 0; h < H; ++h) {
                        const double v = tau * wk.I_uz[h * r + j];
                        wk.K_sc[(off + j) * dim + (uoff + h)] = v;
                        wk.K_sc[(uoff + h) * dim + (off + j)] = v;
                    }
                }
            }
            off += r;
        }
        if (use_u) {
            for (size_t h = 0; h < H; ++h) {
                g_u[h] = wk.M_hosp[h] - uv_in[h] / tau2_hat;
                wk.g_sc[off + h] = tau * g_u[h];
                wk.K_sc[0 * dim + (off + h)] = wk.K_sc[(off + h) * dim + 0] = tau * wk.I_wu0[h];
                if (q == 2) wk.K_sc[1 * dim + (off + h)] = wk.K_sc[(off + h) * dim + 1] = tau * wk.I_wu1[h];
                for (size_t hp = 0; hp < H; ++hp) {
                    wk.K_sc[(off + h) * dim + (off + hp)] = tau2_hat * wk.I_uu[h * H + hp] + ((h == hp) ? 1.0 : 0.0);
                }
            }
        }
        double gr = std::abs(g_w[0]);
        if (q == 2) gr = std::max(gr, std::abs(g_w[1]));
        if (has_b) gr = std::max(gr, std::abs(g_b_val));
        for (size_t j = 0; j < r; ++j) gr = std::max(gr, std::abs(g_z[j]));
        if (use_u) {
            for (size_t h = 0; h < H; ++h) gr = std::max(gr, std::abs(g_u[h]));
        }
        out_g_raw = gr;
    };

    double ll = 0.0, g_raw = 0.0;
    bool clipped = false;
    eval_full(bw, bb, wk.gam_c.data(), wk.u_c.data(), ll, clipped, g_raw, max_abs_eta_cur);

    std::vector<double> cg(r), cu(H);
    bool converged_b = (g_raw < 1e-8 && !clipped);
    double last_step_max = 0.0;
    for (int it = 0; it < max_iter; ++it) {
        if (g_raw < 1e-8 && !clipped) {
            converged_b = true;
            break;
        }
        double k_diag_max = 1.0;
        for (size_t j = 0; j < dim; ++j) k_diag_max = std::max(k_diag_max, wk.K_sc[j * dim + j]);
        const double ridge = std::max(1e-10 * k_diag_max, 1e-12);
        if (!solve_sym_spd_or_lu(wk.K_sc.data(), wk.g_sc.data(), dim, ridge, wk.step.data(), wk.solve_w)) {
            return false;
        }
        double dbw0 = wk.step[0];
        double dbw1 = (q == 2) ? wk.step[1] : 0.0;
        size_t off = static_cast<size_t>(q);
        double dbb = has_b ? wk.step[off] : 0.0;
        off += n_b;
        wk.dgm.resize(r);
        for (size_t j = 0; j < r; ++j) wk.dgm[j] = wk.step[off + j];
        off += r;
        wk.duv.assign(H, 0.0);
        if (use_u) {
            for (size_t h = 0; h < H; ++h) wk.duv[h] = tau * wk.step[off + h];
        }

        double ml = 0.0;
        for (size_t i = first0; i < N; ++i) {
            double dl0 = dbw0 * x_w[i];
            if (has_b) dl0 += dbb * wk.x_b_i[i];
            if (r > 0) {
                const double* qrow = Q_z + i * r;
                for (size_t j = 0; j < r; ++j) dl0 += qrow[j] * wk.dgm[j];
            }
            if (use_u) dl0 += wk.duv[h_s[i]];
            wk.dlp0[i] = dl0;
            if (q == 1) {
                ml = std::max(ml, std::abs(dl0));
            }
        }
        if (q == 2) {
            const double g_first = (M > 0) ? g_m[0] : 0.0;
            for (size_t i = first0; i < N; ++i) {
                const size_t mi = static_cast<size_t>(m_of_i[i]);
                if (mi == 0) continue;
                const double g_last = g_m[mi - 1];
                const double v1 = std::abs(wk.dlp0[i] + dbw1 * g_first * x_w[i]);
                const double v2 = std::abs(wk.dlp0[i] + dbw1 * g_last * x_w[i]);
                ml = std::max(ml, std::max(v1, v2));
            }
        }
        if (ml > 2.5) {
            const double sc = 2.5 / ml;
            dbw0 *= sc;
            dbw1 *= sc;
            dbb *= sc;
            for (size_t j = 0; j < r; ++j) wk.dgm[j] *= sc;
            if (use_u) {
                for (size_t h = 0; h < H; ++h) wk.duv[h] *= sc;
            }
        }

        double alpha_ls = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < 15; ++ls) {
            const double cbw[2] = {bw[0] + alpha_ls * dbw0, bw[1] + alpha_ls * dbw1};
            const double cbb = bb + alpha_ls * dbb;
            for (size_t j = 0; j < r; ++j) cg[j] = wk.gam_c[j] + alpha_ls * wk.dgm[j];
            for (size_t h = 0; h < H; ++h) cu[h] = wk.u_c[h] + alpha_ls * wk.duv[h];
            double ll_c = 0.0, gr_c = 0.0, mx_c = 0.0;
            bool cl_c = false;
            eval_full(cbw, cbb, cg.data(), cu.data(), ll_c, cl_c, gr_c, mx_c);
            if (std::isfinite(ll_c) && ll_c >= ll - 1e-12) {
                bw[0] = cbw[0];
                bw[1] = cbw[1];
                bb = cbb;
                wk.gam_c.swap(cg);
                wk.u_c.swap(cu);
                ll = ll_c;
                clipped = cl_c;
                g_raw = gr_c;
                max_abs_eta_cur = mx_c;
                accepted = true;
                break;
            }
            alpha_ls *= 0.5;
        }
        if (!accepted) {
            eval_full(bw, bb, wk.gam_c.data(), wk.u_c.data(), ll, clipped, g_raw, max_abs_eta_cur);
            break;
        }
        double smax = std::max(std::abs(alpha_ls * dbw0), (q == 2) ? std::abs(alpha_ls * dbw1) : 0.0);
        smax = std::max(smax, std::abs(alpha_ls * dbb));
        for (size_t j = 0; j < r; ++j) smax = std::max(smax, std::abs(alpha_ls * wk.dgm[j]));
        if (use_u) {
            for (size_t h = 0; h < H; ++h) smax = std::max(smax, std::abs(alpha_ls * wk.duv[h]));
        }
        last_step_max = smax;
        if (smax < 1e-8) {
            converged_b = true;
            break;
        }
    }

    if (clipped || max_abs_eta_cur >= 18.0 || g_raw > 1e-4 || (!converged_b && last_step_max > 0.05)) return false;

    // Profiled information I_prof = I_ww - I_wn @ K_nn_pinv @ I_wn^T
    double I_prof[4] = {};
    if (n_nuis > 0) {
        wk.K_nn_sc.resize(n_nuis * n_nuis);
        wk.K_nn_pinv.resize(n_nuis * n_nuis);
        wk.I_wn.resize(static_cast<size_t>(q) * n_nuis);
        const size_t u_loc_off = n_b + r;
        for (size_t i = 0; i < n_nuis; ++i) {
            for (size_t j = 0; j < n_nuis; ++j) {
                wk.K_nn_sc[i * n_nuis + j] = wk.K_sc[(static_cast<size_t>(q) + i) * dim + (static_cast<size_t>(q) + j)];
            }
        }
        if (!sym_pinv_rcond(wk.K_nn_sc.data(), n_nuis, 1e-12, wk.K_nn_pinv.data(), wk.eigh_d, wk.eigh_Z, wk.eigh_e)) {
            return false;
        }
        for (size_t i = 0; i < n_nuis; ++i) {
            const double di = (use_u && i >= u_loc_off) ? tau : 1.0;
            for (size_t j = 0; j < n_nuis; ++j) {
                const double dj = (use_u && j >= u_loc_off) ? tau : 1.0;
                wk.K_nn_pinv[i * n_nuis + j] *= (di * dj);
            }
            for (int a = 0; a < q; ++a) {
                wk.I_wn[static_cast<size_t>(a) * n_nuis + i] = wk.K_sc[static_cast<size_t>(a) * dim + (static_cast<size_t>(q) + i)] / di;
            }
        }
        wk.tmp_mat.resize(n_nuis * static_cast<size_t>(q));
        for (size_t i = 0; i < n_nuis; ++i) {
            const double* krow = wk.K_nn_pinv.data() + i * n_nuis;
            for (int a = 0; a < q; ++a) {
                const double* iwn_a = wk.I_wn.data() + static_cast<size_t>(a) * n_nuis;
                double s = 0.0;
                for (size_t j = 0; j < n_nuis; ++j) s += krow[j] * iwn_a[j];
                wk.tmp_mat[i * static_cast<size_t>(q) + static_cast<size_t>(a)] = s;
            }
        }
        for (int a = 0; a < q; ++a) {
            for (int b = 0; b < q; ++b) {
                double sub = 0.0;
                const double* iwn_a = wk.I_wn.data() + static_cast<size_t>(a) * n_nuis;
                for (size_t j = 0; j < n_nuis; ++j) sub += iwn_a[j] * wk.tmp_mat[j * static_cast<size_t>(q) + static_cast<size_t>(b)];
                I_prof[a * q + b] = I_ww_cur[a * q + b] - sub;
            }
        }
    } else {
        std::memcpy(I_prof, I_ww_cur, (static_cast<size_t>(q) * static_cast<size_t>(q)) * sizeof(double));
    }
    if (q == 2) {
        I_prof[1] = I_prof[2] = 0.5 * (I_prof[1] + I_prof[2]);
        double l1, l2, c, s;
        sym2_eigh(I_prof[0], I_prof[1], I_prof[3], l1, l2, c, s);
        const double tr_p = I_prof[0] + I_prof[3];
        if (tr_p <= 1e-8 || std::min(l1, l2) <= 1e-10 * tr_p) return false;
    } else {
        if (I_prof[0] <= 1e-8) return false;
    }

    // Exact Lin-Wei hospital residuals and hospital 2x2 info blocks at converged MLE
    wk.xbar_pad[0] = 0.0;
    for (size_t m = 0; m < M; ++m) wk.xbar_pad[m + 1] = wk.xbar[m];
    const size_t qs = static_cast<size_t>(q);
    const size_t qq = qs * qs;
    wk.U_h_w.assign(H * qs, 0.0);
    wk.H_h_ww.assign(H * qq, 0.0);

    if (q == 1) {
        wk.A0_pad.resize(M + 1);
        wk.B0_pad.resize(M + 1);
        wk.A0_pad[0] = 0.0;
        wk.B0_pad[0] = 0.0;
        for (size_t m = 0; m < M; ++m) {
            wk.A0_pad[m + 1] = wk.A0_pad[m] + wk.xbar[m] * wk.dH0[m];
            wk.B0_pad[m + 1] = wk.B0_pad[m] + (wk.xbar[m] * wk.xbar[m]) * wk.dH0[m];
        }
        for (size_t i = 0; i < N; ++i) {
            const size_t h = static_cast<size_t>(h_s[i]);
            const size_t mi = static_cast<size_t>(m_of_i[i]);
            const double x = x_w[i], wv = wk.w_1d[i];
            const double a0 = wk.A0_pad[mi], b0 = wk.B0_pad[mi];
            const double u0 = d_s[i] * (x - wk.xbar_pad[mi]) - wk.Lam0[i] * x + wv * a0;
            const double h00 = wk.Lam0[i] * (x * x) - 2.0 * wv * x * a0 + wv * b0;
            wk.U_h_w[h] += u0;
            wk.H_h_ww[h] += h00;
        }
    } else {
        wk.acc_u0.assign(N, 0.0);
        wk.acc_u1.assign(N, 0.0);
        wk.acc_h00.assign(N, 0.0);
        wk.acc_h01.assign(N, 0.0);
        wk.acc_h11.assign(N, 0.0);
        for (size_t m = 0; m < M; ++m) {
            const size_t i0 = static_cast<size_t>(first_ev_idx[m]);
            const size_t len = N - i0;
            const double gm = g_m[m];
            const double c_m = bw[1] * gm;
            double s0_d = 0.0, s1_d = 0.0, mx_d = 0.0;
            dispatch_eval_row(isa, wk.eta0.data() + i0, x_w + i0, c_m, len, wk.w_row.data() + i0, s0_d, s1_d, mx_d);
            const double dh = wk.dH0[m];
            dispatch_accum_lw_q2(
                isa, wk.w_row.data() + i0, x_w + i0, len, wk.xbar[m], dh, dh * gm, dh * gm * gm,
                wk.acc_u0.data() + i0, wk.acc_u1.data() + i0,
                wk.acc_h00.data() + i0, wk.acc_h01.data() + i0, wk.acc_h11.data() + i0
            );
        }
        for (size_t i = 0; i < N; ++i) {
            const size_t h = static_cast<size_t>(h_s[i]);
            const size_t mi = static_cast<size_t>(m_of_i[i]);
            const double dx_ev = x_w[i] - wk.xbar_pad[mi];
            const double g_i = (mi > 0) ? g_m[mi - 1] : 0.0;
            wk.U_h_w[h * 2 + 0] += d_s[i] * dx_ev - wk.acc_u0[i];
            wk.U_h_w[h * 2 + 1] += (d_s[i] * g_i) * dx_ev - wk.acc_u1[i];
            wk.H_h_ww[h * 4 + 0] += wk.acc_h00[i];
            wk.H_h_ww[h * 4 + 1] += wk.acc_h01[i];
            wk.H_h_ww[h * 4 + 2] += wk.acc_h01[i];
            wk.H_h_ww[h * 4 + 3] += wk.acc_h11[i];
        }
    }

    if (n_nuis > 0) {
        // Algebraic identity: E_mh_tot = d_m * Pi => E_mh_tot^T @ Pi = diag(Lam_hosp) - I_uu,
        // and H_ind^T @ (E_mi^T @ Zbar) = (Pi^T * d_m) @ Zbar = H_ind^T @ (Lam0 * Q_z) - I_uz!
        wk.U_h_u_cox.assign(H * H, 0.0);
        for (size_t h = 0; h < H; ++h) {
            for (size_t hp = 0; hp < H; ++hp) {
                wk.U_h_u_cox[h * H + hp] = ((h == hp) ? (wk.M_hosp[h] + wk.Lam_hosp[h]) : 0.0) - wk.I_uu[h * H + hp];
            }
        }
        for (size_t i = 0; i < N; ++i) {
            if (d_s[i] > 0.5 && m_of_i[i] > 0) {
                const size_t h = static_cast<size_t>(h_s[i]);
                const double* pi_m = wk.Pi.data() + static_cast<size_t>(m_of_i[i] - 1) * H;
                double* urow = wk.U_h_u_cox.data() + h * H;
                for (size_t hp = 0; hp < H; ++hp) urow[hp] -= d_s[i] * pi_m[hp];
            }
        }

        wk.U_h_nuis.assign(H * n_nuis, 0.0);
        size_t off = 0;
        if (has_b) {
            for (size_t h = 0; h < H; ++h) {
                const double* urow = wk.U_h_u_cox.data() + h * H;
                double ub = 0.0;
                for (size_t hp = 0; hp < H; ++hp) ub += urow[hp] * m_b_h[hp];
                wk.U_h_nuis[h * n_nuis + off] = ub;
            }
            off += 1;
        }
        if (r > 0) {
            // U_h_z[h, j] = sum_{i in h} (Q_z[i, j] * M0_i[i] - Zbar_pad[m(i), j] * d_s[i])
            //               + sum_{i in h} (Lam0[i] * Q_z[i, j]) - I_uz[h, j]
            // Notice M0_i[i] + Lam0[i] == d_s[i]! Wait: check that identity!
            // Q_z * M0_i + Q_z * Lam0 = Q_z * d_s!
            // Let's verify: (Pi^T * d_m) @ Zbar = (H_ind^T * Lam0) @ Q_z - I_uz
            // So H_ind^T @ (Q_z * M0_i) + (Pi^T * d_m) @ Zbar = H_ind^T @ (Q_z * d_s) - I_uz!
            // Subtracting H_ind^T @ (Zbar_pad[m(i)] * d_s) gives:
            //   U_h_z[h, j] = sum_{i in h, d_s[i]>0} d_s[i] * (Q_z[i, j] - Zbar_pad[m(i), j]) - I_uz[h, j]!
            // (Double-check: at converged MLE, sum_h U_h_z[h, j] = sum_i d_s*(Q_z - Zbar) - sum_h I_uz[h, j]
            //  and sum_h I_uz[h, j] = sum_i Lam0 Q_z - sum_m d_m Zbar = 0? No: sum_i Lam0 Q_z - sum_m d_m Zbar = sum_i (Lam0 - d_s) Q_z + sum_i d_s (Q_z - Zbar) = -g_z + sum_i d_s (Q_z - Zbar) => sum_h U_h_z = g_z == 0! Exact!)
            for (size_t h = 0; h < H; ++h) {
                for (size_t j = 0; j < r; ++j) {
                    wk.U_h_nuis[h * n_nuis + off + j] = -wk.I_uz[h * r + j];
                }
            }
            for (size_t i = 0; i < N; ++i) {
                if (d_s[i] > 0.5) {
                    const size_t h = static_cast<size_t>(h_s[i]);
                    const size_t mi = static_cast<size_t>(m_of_i[i]);
                    const double* qrow = Q_z + i * r;
                    const double* zb_i = (mi > 0) ? (wk.Zbar.data() + (mi - 1) * r) : nullptr;
                    double* un_h = wk.U_h_nuis.data() + h * n_nuis + off;
                    for (size_t j = 0; j < r; ++j) {
                        un_h[j] += d_s[i] * (qrow[j] - (zb_i ? zb_i[j] : 0.0));
                    }
                }
            }
            off += r;
        }
        if (use_u) {
            for (size_t h = 0; h < H; ++h) {
                const double* urow = wk.U_h_u_cox.data() + h * H;
                for (size_t hp = 0; hp < H; ++hp) {
                    wk.U_h_nuis[h * n_nuis + off + hp] = urow[hp] - ((h == hp) ? (wk.u_c[h] / tau2_hat) : 0.0);
                }
            }
        }
        wk.U_h_fit.resize(H * static_cast<size_t>(q));
        for (size_t h = 0; h < H; ++h) {
            const double* un_h = wk.U_h_nuis.data() + h * n_nuis;
            for (int a = 0; a < q; ++a) {
                double sub = 0.0;
                for (size_t j = 0; j < n_nuis; ++j) sub += un_h[j] * wk.tmp_mat[j * static_cast<size_t>(q) + static_cast<size_t>(a)];
                wk.U_h_fit[h * static_cast<size_t>(q) + static_cast<size_t>(a)] =
                    wk.U_h_w[h * static_cast<size_t>(q) + static_cast<size_t>(a)] - sub;
            }
        }
    } else {
        wk.U_h_fit = wk.U_h_w;
    }

    const bool ok = cr2_q_and_marginal_single(
        q, H, wk.U_h_fit.data(), wk.H_h_ww.data(), I_ww_cur, I_prof, bw,
        true, true, out_V_cr2, out_V_model, out_eta_raw, out_df_marg,
        out_e_h, out_orth_h, out_prec_h, wk.cr2_sc
    );
    if (!ok) return false;

    if (q == 1) {
        out_U_prof[0] = I_prof[0] * bw[0];
        out_beta_w[0] = bw[0];
    } else {
        out_U_prof[0] = I_prof[0] * bw[0] + I_prof[1] * bw[1];
        out_U_prof[1] = I_prof[2] * bw[0] + I_prof[3] * bw[1];
        out_beta_w[0] = bw[0];
        out_beta_w[1] = bw[1];
    }
    std::memcpy(out_I_prof, I_prof, (static_cast<size_t>(q) * static_cast<size_t>(q)) * sizeof(double));
    return true;
}

// ===========================================================================
// 6. Spec 07.4 EL-SPA-CR2 Exact Gaussian-Rademacher Double-Saddlepoint Kernel
// ===========================================================================

static inline void eval_el_spa_cgf(
    double zeta,
    double lambda_emp,
    double sq_lam,
    double u_max,
    const double* d_act,
    const double* sq_d_act,
    const double* u_act,
    size_t H_act,
    double& out_K0,
    double& out_K1,
    double& out_K2
) {
    const double one_m_lam = 1.0 - lambda_emp;
    double K0 = 0.5 * one_m_lam * zeta * zeta;
    double K1 = one_m_lam * zeta;
    double K2 = one_m_lam;

    for (size_t h = 0; h < H_act; ++h) {
        const double alpha_h = zeta * sq_lam * sq_d_act[h];
        const double m_h = alpha_h * u_max;
        double Z_h = 0.0;
        double z_m1 = 0.0;
        double num_mu = 0.0;
        double num_m2 = 0.0;
        const bool small_m = (m_h < 0.5);
        const double em_mh = small_m ? 1.0 : std::exp(-m_h);
        for (size_t j = 0; j < H_act; ++j) {
            const double uj = u_act[j];
            const double dj = d_act[j];
            const double a = alpha_h * uj;
            if (small_m) {
                const double sh_half = std::sinh(0.5 * a);
                const double ch_m1 = 2.0 * sh_half * sh_half;
                const double c_hj = 1.0 + ch_m1;
                const double s_hj = std::sinh(a);
                z_m1 += dj * ch_m1;
                Z_h += dj * c_hj;
                num_mu += dj * uj * s_hj;
                num_m2 += dj * (uj * uj) * c_hj;
            } else {
                const double ep = std::exp(a - m_h);
                const double em = std::exp(-a - m_h);
                const double c_hj = 0.5 * (ep + em);
                const double s_hj = (a < 0.5) ? (em_mh * std::sinh(a)) : (0.5 * (ep - em));
                Z_h += dj * c_hj;
                num_mu += dj * uj * s_hj;
                num_m2 += dj * (uj * uj) * c_hj;
            }
        }
        const double inv_Z = 1.0 / std::max(Z_h, 1e-300);
        const double mu_h = num_mu * inv_Z;
        const double v_h = std::max(0.0, num_m2 * inv_Z - mu_h * mu_h);
        K0 += small_m ? std::log1p(std::max(z_m1, 0.0)) : (m_h + std::log(std::max(Z_h, 1e-300)));
        K1 += (sq_lam * sq_d_act[h]) * mu_h;
        K2 += (lambda_emp * d_act[h]) * v_h;
    }
    out_K0 = K0;
    out_K1 = K1;
    out_K2 = K2;
}

// ===========================================================================
// 6. Spec 08.3 Exact O(N) Prefix-Sum Factorized Fine-Gray Subdistribution Hazard
//    + Mundlak Hospital Frailty + Fine & Gray (1999) IPCW Martingale Influence
// ===========================================================================

struct FgStratumIndex {
    std::vector<size_t> comp_off;    // [S_G + 1]
    std::vector<int64_t> comp_list;  // [N_comp] sorted patient indices with st_s[i] == 2
    std::vector<size_t> p_off;       // [S_G + 1] prefix offsets for P_c (size K_s + 1 per stratum)
    size_t p_tot = 0;
};

static void fg_build_stratum_index(
    size_t N,
    size_t S_G,
    const int64_t* st_s,
    const int64_t* cs_of_i,
    const int64_t* c_stratum_off,
    FgStratumIndex& idx
) {
    idx.comp_off.assign(S_G + 1, 0);
    for (size_t i = 0; i < N; ++i) {
        if (st_s[i] == 2) {
            idx.comp_off[static_cast<size_t>(cs_of_i[i]) + 1] += 1;
        }
    }
    for (size_t s = 0; s < S_G; ++s) {
        idx.comp_off[s + 1] += idx.comp_off[s];
    }
    idx.comp_list.resize(idx.comp_off[S_G]);
    std::vector<size_t> cursor(idx.comp_off.begin(), idx.comp_off.begin() + static_cast<std::ptrdiff_t>(S_G));
    for (size_t i = 0; i < N; ++i) {
        if (st_s[i] == 2) {
            const size_t s = static_cast<size_t>(cs_of_i[i]);
            idx.comp_list[cursor[s]++] = static_cast<int64_t>(i);
        }
    }
    idx.p_off.resize(S_G + 1);
    idx.p_off[0] = 0;
    for (size_t s = 0; s < S_G; ++s) {
        const size_t ks = static_cast<size_t>(c_stratum_off[s + 1] - c_stratum_off[s]);
        idx.p_off[s + 1] = idx.p_off[s] + ks + 1;
    }
    idx.p_tot = idx.p_off[S_G];
}

// Accumulate hospital-level IPCW martingale influence psi_{h, x}^{IPCW} in exact O(N + K_tot)
// for a single scalar covariate x[0..N-1] with risk-set mean suffix table A_G[s * (M + 1) + m].
static void fg_accum_hosp_ipcw_scalar(
    size_t N,
    size_t M,
    size_t H,
    size_t S_G,
    size_t K_tot,
    const double* x,             // [N]
    const double* w_i,           // [N]
    const double* invG_i,        // [N]
    const int64_t* h_s,          // [N]
    const int64_t* st_s,         // [N]
    const int64_t* cs_of_i,      // [N]
    const int64_t* c_stratum_off,// [S_G + 1]
    const double* c_cnt,         // [K_tot]
    const double* n_c_risk,      // [K_tot]
    const int64_t* comp_end_idx, // [K_tot]
    const int64_t* m_after_u,    // [K_tot]
    const int64_t* r_risk_i,     // [N]
    const int64_t* r_cens_i,     // [N]
    const double* H_G,           // [S_G * (M + 1)]
    const double* A_G,           // [S_G * (M + 1)]
    const FgStratumIndex& sidx,
    std::vector<double>& v_buf,  // [K_tot]
    std::vector<double>& p_buf,  // [sidx.p_tot]
    double* out_psi_h            // [H] (zeroed and filled)
) {
    std::memset(out_psi_h, 0, H * sizeof(double));
    if (K_tot == 0 || sidx.comp_list.empty() || S_G == H) return;
    v_buf.resize(K_tot);
    p_buf.resize(sidx.p_tot);
    const size_t Mp1 = M + 1;
    for (size_t s = 0; s < S_G; ++s) {
        const size_t c0 = static_cast<size_t>(c_stratum_off[s]);
        const size_t c1 = static_cast<size_t>(c_stratum_off[s + 1]);
        const size_t po = sidx.p_off[s];
        p_buf[po] = 0.0;
        size_t p = sidx.comp_off[s];
        const size_t p_end = sidx.comp_off[s + 1];
        double acc0 = 0.0, acc1 = 0.0;
        const double* hg_s = H_G + s * Mp1;
        const double* ag_s = A_G + s * Mp1;
        for (size_t rr = c0; rr < c1; ++rr) {
            const int64_t ilim = comp_end_idx[rr];
            while (p < p_end && sidx.comp_list[p] < ilim) {
                const size_t k = static_cast<size_t>(sidx.comp_list[p]);
                const double wk = w_i[k] * invG_i[k];
                acc0 += wk;
                acc1 += wk * x[k];
                ++p;
            }
            const size_t ma = static_cast<size_t>(m_after_u[rr]);
            const double q_r = acc1 * hg_s[ma] - acc0 * ag_s[ma];
            const double nc = std::max(n_c_risk[rr], 1.0);
            const double dc = c_cnt[rr];
            const double rem = nc - dc;
            const double vr = (rem > 0.0) ? (q_r / rem) : 0.0;
            v_buf[rr] = vr;
            const size_t loc = rr - c0;
            p_buf[po + loc + 1] = p_buf[po + loc] + vr * (dc / nc);
        }
    }
    for (size_t i = 0; i < N; ++i) {
        const size_t h = static_cast<size_t>(h_s[i]);
        const size_t s = static_cast<size_t>(cs_of_i[i]);
        const size_t rr = static_cast<size_t>(r_risk_i[i]);
        double val = -p_buf[sidx.p_off[s] + rr];
        if (st_s[i] == 0 && r_cens_i[i] >= 0) {
            val += v_buf[static_cast<size_t>(c_stratum_off[s]) + static_cast<size_t>(r_cens_i[i])];
        }
        out_psi_h[h] += val;
    }
}

// Same as above, but uses precomputed C0_le_u[rr] so we only sweep x * w * invG in Stage 0!
static void fg_accum_hosp_ipcw_scalar_pre_c0(
    size_t N,
    size_t M,
    size_t H,
    size_t S_G,
    size_t K_tot,
    const double* x,
    const double* w_i,
    const double* invG_i,
    const int64_t* h_s,
    const int64_t* st_s,
    const int64_t* cs_of_i,
    const int64_t* c_stratum_off,
    const double* c_cnt,
    const double* n_c_risk,
    const int64_t* comp_end_idx,
    const int64_t* m_after_u,
    const int64_t* r_risk_i,
    const int64_t* r_cens_i,
    const double* H_G,
    const double* A_G,
    const double* C0_le_u,
    const FgStratumIndex& sidx,
    std::vector<double>& v_buf,
    std::vector<double>& p_buf,
    double* out_psi_h
) {
    std::memset(out_psi_h, 0, H * sizeof(double));
    if (K_tot == 0 || sidx.comp_list.empty() || S_G == H) return;
    v_buf.resize(K_tot);
    p_buf.resize(sidx.p_tot);
    const size_t Mp1 = M + 1;
    for (size_t s = 0; s < S_G; ++s) {
        const size_t c0 = static_cast<size_t>(c_stratum_off[s]);
        const size_t c1 = static_cast<size_t>(c_stratum_off[s + 1]);
        const size_t po = sidx.p_off[s];
        p_buf[po] = 0.0;
        size_t p = sidx.comp_off[s];
        const size_t p_end = sidx.comp_off[s + 1];
        double acc1 = 0.0;
        const double* hg_s = H_G + s * Mp1;
        const double* ag_s = A_G + s * Mp1;
        for (size_t rr = c0; rr < c1; ++rr) {
            const int64_t ilim = comp_end_idx[rr];
            while (p < p_end && sidx.comp_list[p] < ilim) {
                const size_t k = static_cast<size_t>(sidx.comp_list[p]);
                acc1 += w_i[k] * invG_i[k] * x[k];
                ++p;
            }
            const size_t ma = static_cast<size_t>(m_after_u[rr]);
            const double q_r = acc1 * hg_s[ma] - C0_le_u[rr] * ag_s[ma];
            const double nc = std::max(n_c_risk[rr], 1.0);
            const double dc = c_cnt[rr];
            const double rem = nc - dc;
            const double vr = (rem > 0.0) ? (q_r / rem) : 0.0;
            v_buf[rr] = vr;
            const size_t loc = rr - c0;
            p_buf[po + loc + 1] = p_buf[po + loc] + vr * (dc / nc);
        }
    }
    for (size_t i = 0; i < N; ++i) {
        const size_t h = static_cast<size_t>(h_s[i]);
        const size_t s = static_cast<size_t>(cs_of_i[i]);
        const size_t rr = static_cast<size_t>(r_risk_i[i]);
        double val = -p_buf[sidx.p_off[s] + rr];
        if (st_s[i] == 0 && r_cens_i[i] >= 0) {
            val += v_buf[static_cast<size_t>(c_stratum_off[s]) + static_cast<size_t>(r_cens_i[i])];
        }
        out_psi_h[h] += val;
    }
}

struct FgWork {
    // Stage 0 buffers
    std::vector<double> S1_x_at, c1_x, xbar, xbar_pad;
    std::vector<double> A0_pad, B0_pad, A_G, B_G;
    std::vector<double> I_wu, I_wz, I_w0, c_b, q_b, I_w0_Kinv;
    std::vector<double> U_h_w_naive, psi_h_w, U_h_w, H_h_ww, U_h_prof, U_h_prof_naive, Psi_h_prof;
    std::vector<double> v_ipcw, p_ipcw;
    // Stage A/B polish buffers
    std::vector<double> x_b_i, eta0, w_1d, S0, dH0, H0_pad, H_G, Lam0, M0_i;
    std::vector<double> S0_at_mh, Pi, Zbar, S1_at_z, c0_h, c1_z;
    std::vector<double> M_hosp, Lam_hosp, I_uu, I_zz, I_uz, I_bu, I_bz, g_z, g_u;
    std::vector<double> A_z0_pad, A_zG, sum_dm_xb_pi, sum_dm_xb_zb;
    std::vector<double> K_sc, g_sc, step, dlp0, gam_c, u_c, cg, cu, dgm, duv;
    std::vector<double> K_nn_pinv, tmp_vec, I_wn, U_h_u_naive, Psi_h_u, U_h_nuis, Psi_h_nuis;
    std::vector<double> A_pi_G, C0_h_le, V_u_ipcw, P_u_ipcw, xbar_b, A_bG, psi_h_b, psi_h_zk;
    std::vector<double> solve_work, eigh_d, eigh_Z, eigh_e;
    Cr2Scratch cr2_sc;
};

static void fg_accum_hosp_ipcw_u_matrix(
    size_t N,
    size_t M,
    size_t H,
    size_t S_G,
    size_t K_tot,
    const double* w_i,
    const double* invG_i,
    const double* Pi,            // [M * H]
    const double* dH0,           // [M]
    const double* G_ev,          // [S_G * M]
    const double* H_G,           // [S_G * (M + 1)]
    const int64_t* h_s,
    const int64_t* st_s,
    const int64_t* cs_of_i,
    const int64_t* c_stratum_off,
    const double* c_cnt,
    const double* n_c_risk,
    const int64_t* comp_end_idx,
    const int64_t* m_after_u,
    const int64_t* r_risk_i,
    const int64_t* r_cens_i,
    const FgStratumIndex& sidx,
    FgWork& wk,
    double* out_Psi_u            // [H * H]
) {
    std::memset(out_Psi_u, 0, H * H * sizeof(double));
    if (K_tot == 0 || sidx.comp_list.empty()) return;
    // When S_G == H (hospital-stratified KM), sum_{i in h} dM_i^{C, h}(u) == 0 identically!
    if (S_G == H) return;
    // Global KM (S_G == 1)
    const size_t Mp1 = M + 1;
    wk.A_pi_G.assign(Mp1 * H, 0.0);
    for (size_t mm = M; mm-- > 0;) {
        const double gdh = G_ev[mm] * dH0[mm];
        const double* pi_m = Pi + mm * H;
        const double* nxt = wk.A_pi_G.data() + (mm + 1) * H;
        double* cur = wk.A_pi_G.data() + mm * H;
        for (size_t hp = 0; hp < H; ++hp) {
            cur[hp] = nxt[hp] + gdh * pi_m[hp];
        }
    }
    wk.C0_h_le.assign(H, 0.0);
    wk.V_u_ipcw.resize(K_tot * H);
    wk.P_u_ipcw.assign((K_tot + 1) * H, 0.0);
    size_t p = sidx.comp_off[0];
    const size_t p_end = sidx.comp_off[1];
    double acc0 = 0.0;
    for (size_t rr = 0; rr < K_tot; ++rr) {
        const int64_t ilim = comp_end_idx[rr];
        while (p < p_end && sidx.comp_list[p] < ilim) {
            const size_t k = static_cast<size_t>(sidx.comp_list[p]);
            const double wk_v = w_i[k] * invG_i[k];
            acc0 += wk_v;
            wk.C0_h_le[static_cast<size_t>(h_s[k])] += wk_v;
            ++p;
        }
        const size_t ma = static_cast<size_t>(m_after_u[rr]);
        const double hg_ma = H_G[ma];
        const double* api_ma = wk.A_pi_G.data() + ma * H;
        const double nc = std::max(n_c_risk[rr], 1.0);
        const double dc = c_cnt[rr];
        const double rem = nc - dc;
        const double inv_rem = (rem > 0.0) ? (1.0 / rem) : 0.0;
        const double dh_c = dc / nc;
        double* vrow = wk.V_u_ipcw.data() + rr * H;
        const double* prev = wk.P_u_ipcw.data() + rr * H;
        double* nxt = wk.P_u_ipcw.data() + (rr + 1) * H;
        for (size_t hp = 0; hp < H; ++hp) {
            const double q_rhp = wk.C0_h_le[hp] * hg_ma - acc0 * api_ma[hp];
            const double vr = q_rhp * inv_rem;
            vrow[hp] = vr;
            nxt[hp] = prev[hp] + vr * dh_c;
        }
    }
    for (size_t i = 0; i < N; ++i) {
        const size_t h = static_cast<size_t>(h_s[i]);
        const size_t rr = static_cast<size_t>(r_risk_i[i]);
        const double* prow = wk.P_u_ipcw.data() + rr * H;
        double* out_row = out_Psi_u + h * H;
        if (st_s[i] == 0 && r_cens_i[i] >= 0) {
            const double* vrow = wk.V_u_ipcw.data() + static_cast<size_t>(r_cens_i[i]) * H;
            for (size_t hp = 0; hp < H; ++hp) out_row[hp] += vrow[hp] - prow[hp];
        } else {
            for (size_t hp = 0; hp < H; ++hp) out_row[hp] -= prow[hp];
        }
    }
    (void)cs_of_i;
    (void)c_stratum_off;
}

static inline bool vec_all_finite(const double* v, size_t n) {
    if (!v) return n == 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

static bool finegray_stage_a_single(
    int isa,
    size_t N, size_t M, size_t H, size_t S_G, size_t K_tot, size_t r,
    const double* x_w,
    const double* m_b_h,
    const double* Q_z,
    const int64_t* h_s,
    const int64_t* st_s,
    const int64_t* cs_of_i,
    const double* d_m,
    const int64_t* first_ev_idx,
    const int64_t* m_of_i,
    const double* G_ev,
    const double* invG_i,
    const int64_t* c_stratum_off,
    const double* c_cnt,
    const double* n_c_risk,
    const int64_t* comp_end_idx,
    const int64_t* m_after_u,
    const int64_t* r_risk_i,
    const int64_t* r_cens_i,
    const FgStratumIndex& sidx,
    double tau2_hat,
    double beta_b_init,
    const double* gamma_init,
    const double* u_init,
    int max_iter,
    double& out_U_prof,
    double& out_I_prof,
    double& out_beta_w,
    double& out_beta_b,
    double* out_gamma,
    double* out_u,
    double& out_V_cr2,
    double& out_V_model,
    double& out_df_marg,
    double& out_loglik,
    double* out_e_h,
    double* out_orth_h,
    double* out_prec_h,
    double* out_u_hosp_naive,
    double* out_psi_hosp_ipcw,
    FgWork& wk
) {
    const bool use_u = (tau2_hat > 0.0);
    const double tau = use_u ? std::sqrt(tau2_hat) : 0.0;
    const size_t dim = 1 + r + (use_u ? H : 0);
    const size_t first0 = (M > 0) ? static_cast<size_t>(first_ev_idx[0]) : N;
    const size_t Mp1 = M + 1;
    std::vector<uint8_t> stratum_pos_g(S_G, 0);
    for (size_t s = 0; s < S_G; ++s) {
        for (size_t m = 0; m < M; ++m) {
            if (G_ev[s * M + m] > 0.0) {
                stratum_pos_g[s] = 1;
                break;
            }
        }
    }

    wk.x_b_i.resize(N);
    for (size_t i = 0; i < N; ++i) wk.x_b_i[i] = m_b_h[h_s[i]];

    double beta_b = beta_b_init;
    wk.gam_c.assign(r, 0.0);
    if (r > 0 && gamma_init) std::memcpy(wk.gam_c.data(), gamma_init, r * sizeof(double));
    wk.u_c.assign(H, 0.0);
    if (use_u && u_init) std::memcpy(wk.u_c.data(), u_init, H * sizeof(double));

    wk.eta0.resize(N);
    wk.w_1d.resize(N);
    wk.S0.resize(M);
    wk.dH0.resize(M);
    wk.H0_pad.resize(Mp1);
    wk.H_G.resize(S_G * Mp1);
    wk.Lam0.resize(N);
    wk.M0_i.resize(N);
    wk.S0_at_mh.resize(M * H);
    wk.Pi.resize(M * H);
    wk.Zbar.resize(M * r);
    wk.S1_at_z.resize(M * r);
    wk.c0_h.resize(H);
    wk.c1_z.resize(S_G * r);
    wk.M_hosp.resize(H);
    wk.Lam_hosp.resize(H);
    wk.I_uu.resize(H * H);
    wk.I_zz.resize(r * r);
    wk.I_uz.resize(H * r);
    wk.I_bu.resize(H);
    wk.I_bz.resize(r);
    wk.g_z.resize(r);
    wk.g_u.resize(use_u ? H : 0);
    wk.A_z0_pad.resize(Mp1 * r);
    wk.A_zG.resize(S_G * Mp1 * r);
    wk.K_sc.resize(dim * dim);
    wk.g_sc.resize(dim);
    wk.step.resize(dim);
    wk.dlp0.resize(N);
    wk.cg.resize(r);
    wk.cu.resize(H);
    wk.dgm.resize(r);
    wk.duv.resize(H);

    double ll_fg_cur = 0.0;

    auto eval_a = [&](double bb_in, const double* gm_in, const double* uv_in,
                      double& out_ll_pen, double& out_ll_fg, bool& out_clipped, double& out_g_raw, double& out_max_eta) {
        out_clipped = false;
        out_max_eta = 0.0;
        double ll_ev = 0.0;
        for (size_t i = 0; i < N; ++i) {
            double lp = bb_in * wk.x_b_i[i];
            if (r > 0) {
                const double* qrow = Q_z + i * r;
                for (size_t j = 0; j < r; ++j) lp += qrow[j] * gm_in[j];
            }
            if (use_u) lp += uv_in[h_s[i]];
            wk.eta0[i] = lp;
            const bool active = (i >= first0) || (st_s[i] == 2 && stratum_pos_g[static_cast<size_t>(cs_of_i[i])]);
            if (active) {
                const double ae = std::abs(lp);
                if (ae > out_max_eta) out_max_eta = ae;
                if (ae >= 29.5) out_clipped = true;
                const double ec = clamp_d(lp, -30.0, 30.0);
                wk.w_1d[i] = std::exp(ec);
                if (st_s[i] == 1) ll_ev += ec;
            } else {
                wk.w_1d[i] = 0.0;
            }
        }

        // Reverse suffix sums for S0_at_mh and S1_at_z
        std::fill(wk.c0_h.begin(), wk.c0_h.end(), 0.0);
        if (r > 0) std::fill(wk.g_z.begin(), wk.g_z.end(), 0.0);  // reuse g_z as cur_s1_z
        size_t i_cur = N;
        for (size_t mm = M; mm-- > 0;) {
            const size_t fidx = static_cast<size_t>(first_ev_idx[mm]);
            while (i_cur > fidx) {
                --i_cur;
                const double wv = wk.w_1d[i_cur];
                wk.c0_h[static_cast<size_t>(h_s[i_cur])] += wv;
                if (r > 0) {
                    const double* qrow = Q_z + i_cur * r;
                    for (size_t j = 0; j < r; ++j) wk.g_z[j] += wv * qrow[j];
                }
            }
            std::memcpy(wk.S0_at_mh.data() + mm * H, wk.c0_h.data(), H * sizeof(double));
            if (r > 0) std::memcpy(wk.S1_at_z.data() + mm * r, wk.g_z.data(), r * sizeof(double));
        }

        // Forward prefix sums over competing events
        std::fill(wk.c0_h.begin(), wk.c0_h.end(), 0.0);
        if (r > 0) std::fill(wk.c1_z.begin(), wk.c1_z.end(), 0.0);
        size_t i_comp = 0;
        double ll_den = 0.0;
        std::fill(wk.I_uu.begin(), wk.I_uu.end(), 0.0);
        if (r > 0) {
            std::fill(wk.I_zz.begin(), wk.I_zz.end(), 0.0);
            std::fill(wk.I_uz.begin(), wk.I_uz.end(), 0.0);
        }
        wk.H0_pad[0] = 0.0;
        if (r > 0) std::memset(wk.A_z0_pad.data(), 0, r * sizeof(double));

        for (size_t m = 0; m < M; ++m) {
            const size_t fidx = static_cast<size_t>(first_ev_idx[m]);
            while (i_comp < fidx) {
                if (st_s[i_comp] == 2) {
                    const double wk_v = wk.w_1d[i_comp] * invG_i[i_comp];
                    wk.c0_h[static_cast<size_t>(h_s[i_comp])] += wk_v;
                    if (r > 0) {
                        const size_t s = static_cast<size_t>(cs_of_i[i_comp]);
                        const double* qrow = Q_z + i_comp * r;
                        double* cz_s = wk.c1_z.data() + s * r;
                        for (size_t j = 0; j < r; ++j) cz_s[j] += wk_v * qrow[j];
                    }
                }
                ++i_comp;
            }
            const double* s0at = wk.S0_at_mh.data() + m * H;
            double* pi_row = wk.Pi.data() + m * H;
            double s0_m = 0.0;
            for (size_t h = 0; h < H; ++h) {
                const size_t sh = (S_G == 1) ? 0 : h;
                const double val = s0at[h] + G_ev[sh * M + m] * wk.c0_h[h];
                pi_row[h] = val;
                s0_m += val;
            }
            const double s0_s = std::max(s0_m, 1e-300);
            wk.S0[m] = s0_s;
            const double inv_s0 = 1.0 / s0_s;
            for (size_t h = 0; h < H; ++h) pi_row[h] *= inv_s0;

            const double dm = d_m[m];
            ll_den += dm * std::log(s0_s);
            const double dh = dm * inv_s0;
            wk.dH0[m] = dh;
            wk.H0_pad[m + 1] = wk.H0_pad[m] + dh;
            dispatch_sym_rank1_sub(isa, wk.I_uu.data(), H, pi_row, dm);

            if (r > 0) {
                const double* s1z_at = wk.S1_at_z.data() + m * r;
                double* zb_row = wk.Zbar.data() + m * r;
                const double* az_prev = wk.A_z0_pad.data() + m * r;
                double* az_next = wk.A_z0_pad.data() + (m + 1) * r;
                for (size_t j = 0; j < r; ++j) {
                    double s1j = s1z_at[j];
                    for (size_t s = 0; s < S_G; ++s) {
                        s1j += G_ev[s * M + m] * wk.c1_z[s * r + j];
                    }
                    const double zbj = s1j * inv_s0;
                    zb_row[j] = zbj;
                    az_next[j] = az_prev[j] + dh * zbj;
                }
                for (size_t j = 0; j < r; ++j) {
                    const double zbj = zb_row[j];
                    for (size_t k = j; k < r; ++k) wk.I_zz[j * r + k] -= dm * zbj * zb_row[k];
                    for (size_t h = 0; h < H; ++h) wk.I_uz[h * r + j] -= dm * pi_row[h] * zbj;
                }
            }
        }

        // Suffix sums H_G[s, m] and A_zG[s, m, j]
        for (size_t s = 0; s < S_G; ++s) {
            double* hg_s = wk.H_G.data() + s * Mp1;
            hg_s[M] = 0.0;
            if (r > 0) std::memset(wk.A_zG.data() + (s * Mp1 + M) * r, 0, r * sizeof(double));
            for (size_t mm = M; mm-- > 0;) {
                const double gdh = G_ev[s * M + mm] * wk.dH0[mm];
                hg_s[mm] = hg_s[mm + 1] + gdh;
                if (r > 0) {
                    const double* zb_m = wk.Zbar.data() + mm * r;
                    const double* nxt = wk.A_zG.data() + (s * Mp1 + mm + 1) * r;
                    double* cur = wk.A_zG.data() + (s * Mp1 + mm) * r;
                    for (size_t j = 0; j < r; ++j) cur[j] = nxt[j] + gdh * zb_m[j];
                }
            }
        }

        out_ll_fg = ll_ev - ll_den;
        double ll_pen = out_ll_fg;
        if (use_u) {
            double u2 = 0.0;
            for (size_t h = 0; h < H; ++h) u2 += uv_in[h] * uv_in[h];
            ll_pen -= (0.5 / tau2_hat) * u2;
        }
        out_ll_pen = ll_pen;

        std::fill(wk.M_hosp.begin(), wk.M_hosp.end(), 0.0);
        std::fill(wk.Lam_hosp.begin(), wk.Lam_hosp.end(), 0.0);
        if (r > 0) std::fill(wk.g_z.begin(), wk.g_z.end(), 0.0);

        for (size_t i = 0; i < N; ++i) {
            const size_t h = static_cast<size_t>(h_s[i]);
            const size_t mi = static_cast<size_t>(m_of_i[i]);
            const size_t s = static_cast<size_t>(cs_of_i[i]);
            const double wv = wk.w_1d[i];
            const double ig = (st_s[i] == 2) ? invG_i[i] : 0.0;
            const double l0 = wv * (wk.H0_pad[mi] + ig * wk.H_G[s * Mp1 + mi]);
            const double m0 = ((st_s[i] == 1) ? 1.0 : 0.0) - l0;
            wk.Lam0[i] = l0;
            wk.M0_i[i] = m0;
            wk.M_hosp[h] += m0;
            wk.Lam_hosp[h] += l0;
            if (r > 0) {
                const double* qrow = Q_z + i * r;
                double* iuz_h = wk.I_uz.data() + h * r;
                for (size_t j = 0; j < r; ++j) {
                    const double qj = qrow[j];
                    wk.g_z[j] += m0 * qj;
                    iuz_h[j] += l0 * qj;
                    for (size_t k = j; k < r; ++k) wk.I_zz[j * r + k] += l0 * qj * qrow[k];
                }
            }
        }

        for (size_t h = 0; h < H; ++h) {
            wk.I_uu[h * H + h] += wk.Lam_hosp[h];
            for (size_t hp = h + 1; hp < H; ++hp) wk.I_uu[hp * H + h] = wk.I_uu[h * H + hp];
        }
        for (size_t j = 0; j < r; ++j) {
            for (size_t k = j + 1; k < r; ++k) wk.I_zz[k * r + j] = wk.I_zz[j * r + k];
        }

        double g_b = 0.0, I_bb = 0.0;
        for (size_t h = 0; h < H; ++h) {
            g_b += m_b_h[h] * wk.M_hosp[h];
            double ibu = 0.0;
            const double* iuu_h = wk.I_uu.data() + h * H;
            for (size_t hp = 0; hp < H; ++hp) ibu += iuu_h[hp] * m_b_h[hp];
            wk.I_bu[h] = ibu;
            I_bb += m_b_h[h] * ibu;
        }
        for (size_t j = 0; j < r; ++j) {
            double ibz = 0.0;
            for (size_t h = 0; h < H; ++h) ibz += wk.I_uz[h * r + j] * m_b_h[h];
            wk.I_bz[j] = ibz;
        }

        std::fill(wk.K_sc.begin(), wk.K_sc.end(), 0.0);
        wk.K_sc[0] = I_bb;
        wk.g_sc[0] = g_b;
        for (size_t j = 0; j < r; ++j) {
            wk.K_sc[1 + j] = wk.I_bz[j];
            wk.K_sc[(1 + j) * dim + 0] = wk.I_bz[j];
            wk.g_sc[1 + j] = wk.g_z[j];
            for (size_t k = 0; k < r; ++k) wk.K_sc[(1 + j) * dim + (1 + k)] = wk.I_zz[j * r + k];
        }
        double gr = std::abs(g_b);
        for (size_t j = 0; j < r; ++j) gr = std::max(gr, std::abs(wk.g_z[j]));
        if (use_u) {
            const size_t off = 1 + r;
            for (size_t h = 0; h < H; ++h) {
                const double gu = wk.M_hosp[h] - uv_in[h] / tau2_hat;
                wk.g_u[h] = gu;
                gr = std::max(gr, std::abs(gu));
                wk.g_sc[off + h] = tau * gu;
                wk.K_sc[off + h] = tau * wk.I_bu[h];
                wk.K_sc[(off + h) * dim + 0] = tau * wk.I_bu[h];
                for (size_t j = 0; j < r; ++j) {
                    const double v = tau * wk.I_uz[h * r + j];
                    wk.K_sc[(1 + j) * dim + (off + h)] = v;
                    wk.K_sc[(off + h) * dim + (1 + j)] = v;
                }
                for (size_t hp = 0; hp < H; ++hp) {
                    wk.K_sc[(off + h) * dim + (off + hp)] = tau2_hat * wk.I_uu[h * H + hp] + ((h == hp) ? 1.0 : 0.0);
                }
            }
        }
        out_g_raw = gr;
    };

    double ll = 0.0, g_raw = 0.0, max_eta = 0.0;
    bool clipped = false;
    eval_a(beta_b, wk.gam_c.data(), wk.u_c.data(), ll, ll_fg_cur, clipped, g_raw, max_eta);

    auto state_a_finite = [&]() -> bool {
        return std::isfinite(ll) && std::isfinite(ll_fg_cur) && std::isfinite(max_eta) &&
               std::isfinite(g_raw) && std::isfinite(beta_b) &&
               vec_all_finite(wk.gam_c.data(), r) &&
               (!use_u || vec_all_finite(wk.u_c.data(), H)) &&
               vec_all_finite(wk.g_sc.data(), dim) &&
               vec_all_finite(wk.K_sc.data(), dim * dim);
    };
    if (!state_a_finite()) return false;

    for (int it = 0; it < max_iter; ++it) {
        if (!state_a_finite()) return false;
        if (g_raw < 1e-10 && !clipped) break;
        double kd_max = 1.0;
        for (size_t j = 0; j < dim; ++j) kd_max = std::max(kd_max, wk.K_sc[j * dim + j]);
        const double ridge = std::max(1e-10 * kd_max, 1e-12);
        if (!solve_sym_spd_or_lu(wk.K_sc.data(), wk.g_sc.data(), dim, ridge, wk.step.data(), wk.solve_work) ||
            !vec_all_finite(wk.step.data(), dim)) {
            return false;
        }
        double db = wk.step[0];
        for (size_t j = 0; j < r; ++j) wk.dgm[j] = wk.step[1 + j];
        for (size_t h = 0; h < H; ++h) wk.duv[h] = use_u ? (tau * wk.step[1 + r + h]) : 0.0;

        double ml = 0.0;
        for (size_t i = 0; i < N; ++i) {
            if ((i < first0) && !(st_s[i] == 2 && stratum_pos_g[static_cast<size_t>(cs_of_i[i])])) continue;
            double dlp = db * wk.x_b_i[i];
            if (r > 0) {
                const double* qrow = Q_z + i * r;
                for (size_t j = 0; j < r; ++j) dlp += qrow[j] * wk.dgm[j];
            }
            if (use_u) dlp += wk.duv[h_s[i]];
            if (!std::isfinite(dlp)) return false;
            ml = std::max(ml, std::abs(dlp));
        }
        if (ml > 2.5) {
            const double sc = 2.5 / ml;
            db *= sc;
            for (size_t j = 0; j < r; ++j) wk.dgm[j] *= sc;
            for (size_t h = 0; h < H; ++h) wk.duv[h] *= sc;
        }
        double alpha_ls = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < 15; ++ls) {
            const double cb = beta_b + alpha_ls * db;
            for (size_t j = 0; j < r; ++j) wk.cg[j] = wk.gam_c[j] + alpha_ls * wk.dgm[j];
            for (size_t h = 0; h < H; ++h) wk.cu[h] = wk.u_c[h] + alpha_ls * wk.duv[h];
            double ll_c = 0.0, ll_fg_c = 0.0, gr_c = 0.0, me_c = 0.0;
            bool cl_c = false;
            eval_a(cb, wk.cg.data(), wk.cu.data(), ll_c, ll_fg_c, cl_c, gr_c, me_c);
            if (std::isfinite(ll_c) && std::isfinite(ll_fg_c) && std::isfinite(gr_c) && std::isfinite(me_c) &&
                vec_all_finite(wk.g_sc.data(), dim) && vec_all_finite(wk.K_sc.data(), dim * dim) &&
                ll_c >= ll - 1e-11 * std::max(1.0, std::abs(ll))) {
                beta_b = cb;
                wk.gam_c.swap(wk.cg);
                wk.u_c.swap(wk.cu);
                ll = ll_c;
                ll_fg_cur = ll_fg_c;
                clipped = cl_c;
                g_raw = gr_c;
                max_eta = me_c;
                accepted = true;
                break;
            }
            alpha_ls *= 0.5;
        }
        if (!accepted) {
            eval_a(beta_b, wk.gam_c.data(), wk.u_c.data(), ll, ll_fg_cur, clipped, g_raw, max_eta);
            break;
        }
        double smax = std::abs(alpha_ls * db);
        for (size_t j = 0; j < r; ++j) smax = std::max(smax, std::abs(alpha_ls * wk.dgm[j]));
        if (use_u) {
            for (size_t h = 0; h < H; ++h) smax = std::max(smax, std::abs(alpha_ls * wk.duv[h]));
        }
        if (smax < 1e-8 && g_raw < 1e-8) break;
    }

    if (!state_a_finite() || clipped || max_eta >= 18.0 || g_raw > 1e-4) return false;

    // Exact profiled score, info, and hospital CR2 (naive + IPCW) at converged restricted null
    wk.K_nn_pinv.resize(dim * dim);
    if (!sym_pinv_rcond(wk.K_sc.data(), dim, 1e-12, wk.K_nn_pinv.data(), wk.eigh_d, wk.eigh_Z, wk.eigh_e)) {
        return false;
    }
    if (use_u) {
        const size_t off = 1 + r;
        for (size_t i = 0; i < dim; ++i) {
            const double di = (i >= off) ? tau : 1.0;
            for (size_t j = 0; j < dim; ++j) {
                const double dj = (j >= off) ? tau : 1.0;
                wk.K_nn_pinv[i * dim + j] *= (di * dj);
            }
        }
    }

    // xbar[m] via reverse suffix + forward competing prefix
    wk.S1_x_at.resize(M);
    double cur_s1x = 0.0;
    size_t i_cur = N;
    for (size_t mm = M; mm-- > 0;) {
        const size_t fidx = static_cast<size_t>(first_ev_idx[mm]);
        while (i_cur > fidx) {
            --i_cur;
            cur_s1x += x_w[i_cur] * wk.w_1d[i_cur];
        }
        wk.S1_x_at[mm] = cur_s1x;
    }
    wk.c1_x.assign(S_G, 0.0);
    wk.xbar.resize(M);
    wk.xbar_pad.resize(Mp1);
    wk.xbar_pad[0] = 0.0;
    wk.A0_pad.resize(Mp1);
    wk.B0_pad.resize(Mp1);
    wk.A0_pad[0] = 0.0;
    wk.B0_pad[0] = 0.0;
    size_t i_comp = 0;
    double sum_dm_xb2 = 0.0;
    for (size_t m = 0; m < M; ++m) {
        const size_t fidx = static_cast<size_t>(first_ev_idx[m]);
        while (i_comp < fidx) {
            if (st_s[i_comp] == 2) {
                wk.c1_x[static_cast<size_t>(cs_of_i[i_comp])] += x_w[i_comp] * wk.w_1d[i_comp] * invG_i[i_comp];
            }
            ++i_comp;
        }
        double s1m = wk.S1_x_at[m];
        for (size_t s = 0; s < S_G; ++s) s1m += G_ev[s * M + m] * wk.c1_x[s];
        const double xb = s1m / wk.S0[m];
        wk.xbar[m] = xb;
        wk.xbar_pad[m + 1] = xb;
        const double dh = wk.dH0[m];
        wk.A0_pad[m + 1] = wk.A0_pad[m] + xb * dh;
        wk.B0_pad[m + 1] = wk.B0_pad[m] + xb * xb * dh;
        sum_dm_xb2 += d_m[m] * xb * xb;
    }
    wk.A_G.assign(S_G * Mp1, 0.0);
    wk.B_G.assign(S_G * Mp1, 0.0);
    for (size_t s = 0; s < S_G; ++s) {
        double* ag_s = wk.A_G.data() + s * Mp1;
        double* bg_s = wk.B_G.data() + s * Mp1;
        for (size_t mm = M; mm-- > 0;) {
            const double gdh = G_ev[s * M + mm] * wk.dH0[mm];
            const double xb = wk.xbar[mm];
            ag_s[mm] = ag_s[mm + 1] + gdh * xb;
            bg_s[mm] = bg_s[mm + 1] + gdh * xb * xb;
        }
    }

    double U_w0 = 0.0, I_ww = 0.0;
    wk.I_wu.assign(H, 0.0);
    wk.I_wz.assign(r, 0.0);
    wk.U_h_w_naive.assign(H, 0.0);
    wk.H_h_ww.assign(H, 0.0);
    for (size_t i = 0; i < N; ++i) {
        const size_t h = static_cast<size_t>(h_s[i]);
        const size_t mi = static_cast<size_t>(m_of_i[i]);
        const size_t s = static_cast<size_t>(cs_of_i[i]);
        const double x = x_w[i], x2 = x * x, wv = wk.w_1d[i];
        const double ig = (st_s[i] == 2) ? invG_i[i] : 0.0;
        const double l0 = wk.Lam0[i], m0 = wk.M0_i[i];
        const double A_i = wv * (wk.A0_pad[mi] + ig * wk.A_G[s * Mp1 + mi]);
        const double B_i = wv * (wk.B0_pad[mi] + ig * wk.B_G[s * Mp1 + mi]);
        const double ds = (st_s[i] == 1) ? 1.0 : 0.0;

        U_w0 += x * m0;
        I_ww += l0 * x2;
        wk.I_wu[h] += l0 * x - A_i;
        if (r > 0) {
            const double* qrow = Q_z + i * r;
            const double* az0 = wk.A_z0_pad.data() + mi * r;
            const double* azg = wk.A_zG.data() + (s * Mp1 + mi) * r;
            for (size_t j = 0; j < r; ++j) {
                wk.I_wz[j] += x * (l0 * qrow[j] - wv * (az0[j] + ig * azg[j]));
            }
        }
        wk.U_h_w_naive[h] += x * m0 - ds * wk.xbar_pad[mi] + A_i;
        wk.H_h_ww[h] += l0 * x2 - 2.0 * x * A_i + B_i;
    }
    I_ww -= sum_dm_xb2;

    wk.psi_h_w.resize(H);
    fg_accum_hosp_ipcw_scalar(
        N, M, H, S_G, K_tot, x_w, wk.w_1d.data(), invG_i,
        h_s, st_s, cs_of_i, c_stratum_off, c_cnt, n_c_risk, comp_end_idx, m_after_u,
        r_risk_i, r_cens_i, wk.H_G.data(), wk.A_G.data(), sidx,
        wk.v_ipcw, wk.p_ipcw, wk.psi_h_w.data()
    );

    wk.I_wn.assign(dim, 0.0);
    double iwb = 0.0;
    for (size_t h = 0; h < H; ++h) iwb += m_b_h[h] * wk.I_wu[h];
    wk.I_wn[0] = iwb;
    for (size_t j = 0; j < r; ++j) wk.I_wn[1 + j] = wk.I_wz[j];
    if (use_u) {
        for (size_t h = 0; h < H; ++h) wk.I_wn[1 + r + h] = wk.I_wu[h];
    }

    wk.tmp_vec.assign(dim, 0.0);
    double sub_info = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        const double* krow = wk.K_nn_pinv.data() + i * dim;
        double sv = 0.0;
        for (size_t j = 0; j < dim; ++j) sv += krow[j] * wk.I_wn[j];
        wk.tmp_vec[i] = sv;
        sub_info += wk.I_wn[i] * sv;
    }
    const double I_prof = I_ww - sub_info;
    if (!(I_prof > 1e-8)) return false;
    const double bw = U_w0 / I_prof;

    // Naive hospital nuisance scores
    wk.U_h_u_naive.assign(H * H, 0.0);
    for (size_t h = 0; h < H; ++h) {
        for (size_t hp = 0; hp < H; ++hp) {
            wk.U_h_u_naive[h * H + hp] = ((h == hp) ? (wk.M_hosp[h] + wk.Lam_hosp[h]) : 0.0) - wk.I_uu[h * H + hp];
        }
    }
    for (size_t i = 0; i < N; ++i) {
        if (st_s[i] == 1 && m_of_i[i] > 0) {
            const size_t h = static_cast<size_t>(h_s[i]);
            const double* pi_m = wk.Pi.data() + static_cast<size_t>(m_of_i[i] - 1) * H;
            double* urow = wk.U_h_u_naive.data() + h * H;
            for (size_t hp = 0; hp < H; ++hp) urow[hp] -= pi_m[hp];
        }
    }

    wk.U_h_nuis.assign(H * dim, 0.0);
    wk.Psi_h_nuis.assign(H * dim, 0.0);
    for (size_t h = 0; h < H; ++h) {
        const double* urow = wk.U_h_u_naive.data() + h * H;
        double ub = 0.0;
        for (size_t hp = 0; hp < H; ++hp) ub += urow[hp] * m_b_h[hp];
        wk.U_h_nuis[h * dim + 0] = ub;
        if (use_u) {
            for (size_t hp = 0; hp < H; ++hp) {
                wk.U_h_nuis[h * dim + 1 + r + hp] = urow[hp] - ((h == hp) ? (wk.u_c[h] / tau2_hat) : 0.0);
            }
        }
    }
    if (r > 0) {
        for (size_t i = 0; i < N; ++i) {
            const size_t h = static_cast<size_t>(h_s[i]);
            const size_t mi = static_cast<size_t>(m_of_i[i]);
            const size_t s = static_cast<size_t>(cs_of_i[i]);
            const double wv = wk.w_1d[i];
            const double ig = (st_s[i] == 2) ? invG_i[i] : 0.0;
            const double ds = (st_s[i] == 1) ? 1.0 : 0.0;
            const double* qrow = Q_z + i * r;
            const double* az0 = wk.A_z0_pad.data() + mi * r;
            const double* azg = wk.A_zG.data() + (s * Mp1 + mi) * r;
            const double* zb_i = (mi > 0) ? (wk.Zbar.data() + (mi - 1) * r) : nullptr;
            double* un_h = wk.U_h_nuis.data() + h * dim + 1;
            for (size_t j = 0; j < r; ++j) {
                un_h[j] += qrow[j] * wk.M0_i[i] - (zb_i ? zb_i[j] * ds : 0.0) + wv * (az0[j] + ig * azg[j]);
            }
        }
    }

    // IPCW hospital nuisance influences
    if (K_tot > 0 && !sidx.comp_list.empty() && S_G != H) {
        if (use_u) {
            wk.Psi_h_u.resize(H * H);
            fg_accum_hosp_ipcw_u_matrix(
                N, M, H, S_G, K_tot, wk.w_1d.data(), invG_i, wk.Pi.data(), wk.dH0.data(),
                G_ev, wk.H_G.data(), h_s, st_s, cs_of_i, c_stratum_off, c_cnt, n_c_risk,
                comp_end_idx, m_after_u, r_risk_i, r_cens_i, sidx, wk, wk.Psi_h_u.data()
            );
            for (size_t h = 0; h < H; ++h) {
                const double* prow = wk.Psi_h_u.data() + h * H;
                double pb = 0.0;
                for (size_t hp = 0; hp < H; ++hp) {
                    pb += prow[hp] * m_b_h[hp];
                    wk.Psi_h_nuis[h * dim + 1 + r + hp] = prow[hp];
                }
                wk.Psi_h_nuis[h * dim + 0] = pb;
            }
        } else {
            wk.A_bG.assign(S_G * Mp1, 0.0);
            for (size_t s = 0; s < S_G; ++s) {
                double* ab_s = wk.A_bG.data() + s * Mp1;
                for (size_t mm = M; mm-- > 0;) {
                    const double* pi_m = wk.Pi.data() + mm * H;
                    double xbm = 0.0;
                    for (size_t hp = 0; hp < H; ++hp) xbm += pi_m[hp] * m_b_h[hp];
                    ab_s[mm] = ab_s[mm + 1] + G_ev[s * M + mm] * wk.dH0[mm] * xbm;
                }
            }
            wk.psi_h_b.resize(H);
            fg_accum_hosp_ipcw_scalar(
                N, M, H, S_G, K_tot, wk.x_b_i.data(), wk.w_1d.data(), invG_i,
                h_s, st_s, cs_of_i, c_stratum_off, c_cnt, n_c_risk, comp_end_idx, m_after_u,
                r_risk_i, r_cens_i, wk.H_G.data(), wk.A_bG.data(), sidx,
                wk.v_ipcw, wk.p_ipcw, wk.psi_h_b.data()
            );
            for (size_t h = 0; h < H; ++h) wk.Psi_h_nuis[h * dim + 0] = wk.psi_h_b[h];
        }
        if (r > 0) {
            wk.xbar_b.resize(N);  // reuse as z_col[N]
            wk.A_bG.resize(S_G * Mp1);
            wk.psi_h_zk.resize(H);
            for (size_t j = 0; j < r; ++j) {
                for (size_t i = 0; i < N; ++i) wk.xbar_b[i] = Q_z[i * r + j];
                for (size_t s = 0; s < S_G; ++s) {
                    for (size_t m = 0; m <= M; ++m) {
                        wk.A_bG[s * Mp1 + m] = wk.A_zG[(s * Mp1 + m) * r + j];
                    }
                }
                fg_accum_hosp_ipcw_scalar(
                    N, M, H, S_G, K_tot, wk.xbar_b.data(), wk.w_1d.data(), invG_i,
                    h_s, st_s, cs_of_i, c_stratum_off, c_cnt, n_c_risk, comp_end_idx, m_after_u,
                    r_risk_i, r_cens_i, wk.H_G.data(), wk.A_bG.data(), sidx,
                    wk.v_ipcw, wk.p_ipcw, wk.psi_h_zk.data()
                );
                for (size_t h = 0; h < H; ++h) wk.Psi_h_nuis[h * dim + 1 + j] = wk.psi_h_zk[h];
            }
        }
    }

    wk.U_h_prof_naive.resize(H);
    wk.Psi_h_prof.resize(H);
    wk.U_h_prof.resize(H);
    for (size_t h = 0; h < H; ++h) {
        const double* un_h = wk.U_h_nuis.data() + h * dim;
        const double* pn_h = wk.Psi_h_nuis.data() + h * dim;
        double sub_n = 0.0, sub_p = 0.0;
        for (size_t j = 0; j < dim; ++j) {
            sub_n += un_h[j] * wk.tmp_vec[j];
            sub_p += pn_h[j] * wk.tmp_vec[j];
        }
        wk.U_h_prof_naive[h] = wk.U_h_w_naive[h] - sub_n;
        wk.Psi_h_prof[h] = wk.psi_h_w[h] - sub_p;
        wk.U_h_prof[h] = wk.U_h_prof_naive[h] + wk.Psi_h_prof[h];
    }

    double eta_tmp = 1.0;
    const bool ok = cr2_q_and_marginal_single(
        1, H, wk.U_h_prof.data(), wk.H_h_ww.data(), &I_ww, &I_prof, &bw,
        true, false, &out_V_cr2, &out_V_model, eta_tmp, &out_df_marg,
        out_e_h, out_orth_h, out_prec_h, wk.cr2_sc
    );
    if (!ok) return false;

    out_U_prof = U_w0;
    out_I_prof = I_prof;
    out_beta_w = bw;
    out_beta_b = beta_b;
    out_loglik = ll_fg_cur;
    if (r > 0 && out_gamma) std::memcpy(out_gamma, wk.gam_c.data(), r * sizeof(double));
    if (out_u) std::memcpy(out_u, wk.u_c.data(), H * sizeof(double));
    if (out_u_hosp_naive) std::memcpy(out_u_hosp_naive, wk.U_h_prof_naive.data(), H * sizeof(double));
    if (out_psi_hosp_ipcw) std::memcpy(out_psi_hosp_ipcw, wk.Psi_h_prof.data(), H * sizeof(double));
    return true;
}

static bool finegray_stage_b_single(
    int isa,
    size_t N, size_t M, size_t H, size_t S_G, size_t K_tot, size_t r,
    const double* x_w,
    const double* m_b_h,
    bool has_b,
    const double* Q_z,
    const int64_t* h_s,
    const int64_t* st_s,
    const int64_t* cs_of_i,
    const double* d_m,
    const int64_t* first_ev_idx,
    const int64_t* m_of_i,
    const double* G_ev,
    const double* invG_i,
    const int64_t* c_stratum_off,
    const double* c_cnt,
    const double* n_c_risk,
    const int64_t* comp_end_idx,
    const int64_t* m_after_u,
    const int64_t* r_risk_i,
    const int64_t* r_cens_i,
    const FgStratumIndex& sidx,
    double tau2_hat,
    double beta_w_init,
    double beta_b_init,
    const double* gamma_init,
    const double* u_init,
    int max_iter,
    double tol_b,
    double& out_U_prof,
    double& out_I_prof,
    double& out_beta_w,
    double& out_V_cr2,
    double& out_V_model,
    double& out_df_marg,
    double& out_loglik,
    double* out_e_h,
    double* out_orth_h,
    double* out_prec_h,
    double* out_u_hosp_naive,
    double* out_psi_hosp_ipcw,
    FgWork& wk
) {
    const bool use_u = (tau2_hat > 0.0);
    const double tau = use_u ? std::sqrt(tau2_hat) : 0.0;
    const size_t n_b = has_b ? 1 : 0;
    const size_t n_nuis = n_b + r + (use_u ? H : 0);
    const size_t dim = 1 + n_nuis;
    const size_t first0 = (M > 0) ? static_cast<size_t>(first_ev_idx[0]) : N;
    const size_t Mp1 = M + 1;
    std::vector<uint8_t> stratum_pos_g(S_G, 0);
    for (size_t s = 0; s < S_G; ++s) {
        for (size_t m = 0; m < M; ++m) {
            if (G_ev[s * M + m] > 0.0) {
                stratum_pos_g[s] = 1;
                break;
            }
        }
    }

    wk.x_b_i.resize(N);
    if (has_b) {
        for (size_t i = 0; i < N; ++i) wk.x_b_i[i] = m_b_h[h_s[i]];
    } else {
        std::fill(wk.x_b_i.begin(), wk.x_b_i.end(), 0.0);
    }

    double bw = beta_w_init;
    double bb = has_b ? beta_b_init : 0.0;
    wk.gam_c.assign(r, 0.0);
    if (r > 0 && gamma_init) std::memcpy(wk.gam_c.data(), gamma_init, r * sizeof(double));
    wk.u_c.assign(H, 0.0);
    if (use_u && u_init) std::memcpy(wk.u_c.data(), u_init, H * sizeof(double));

    wk.eta0.resize(N);
    wk.w_1d.resize(N);
    wk.S0.resize(M);
    wk.dH0.resize(M);
    wk.H0_pad.resize(Mp1);
    wk.H_G.resize(S_G * Mp1);
    wk.Lam0.resize(N);
    wk.M0_i.resize(N);
    wk.S0_at_mh.resize(M * H);
    wk.S1_x_at.resize(M);
    wk.Pi.resize(M * H);
    wk.xbar.resize(M);
    wk.xbar_pad.resize(Mp1);
    wk.Zbar.resize(M * r);
    wk.S1_at_z.resize(M * r);
    wk.c0_h.resize(H);
    wk.c1_x.resize(S_G);
    wk.c1_z.resize(S_G * r);
    wk.M_hosp.resize(H);
    wk.Lam_hosp.resize(H);
    wk.I_uu.resize(H * H);
    wk.I_zz.resize(r * r);
    wk.I_uz.resize(H * r);
    wk.I_wu.resize(H);
    wk.I_wz.resize(r);
    wk.I_bu.resize(H);
    wk.I_bz.resize(r);
    wk.g_z.resize(r);
    wk.g_u.resize(use_u ? H : 0);
    wk.sum_dm_xb_pi.resize(H);
    wk.sum_dm_xb_zb.resize(r);
    wk.K_sc.resize(dim * dim);
    wk.g_sc.resize(dim);
    wk.step.resize(dim);
    wk.cg.resize(r);
    wk.cu.resize(H);
    wk.dgm.resize(r);
    wk.duv.resize(H);

    double I_ww_cur = 0.0;
    double ll_fg_cur = 0.0;

    auto eval_full = [&](double bw_in, double bb_in, const double* gm_in, const double* uv_in,
                         double& out_ll_pen, double& out_ll_fg, bool& out_clipped, double& out_g_raw, double& out_max_eta) {
        out_clipped = false;
        out_max_eta = 0.0;
        double ll_ev = 0.0;
        for (size_t i = 0; i < N; ++i) {
            double lp = bw_in * x_w[i];
            if (has_b) lp += bb_in * wk.x_b_i[i];
            if (r > 0) {
                const double* qrow = Q_z + i * r;
                for (size_t j = 0; j < r; ++j) lp += qrow[j] * gm_in[j];
            }
            if (use_u) lp += uv_in[h_s[i]];
            wk.eta0[i] = lp;
            const bool active = (i >= first0) || (st_s[i] == 2 && stratum_pos_g[static_cast<size_t>(cs_of_i[i])]);
            if (active) {
                const double ae = std::abs(lp);
                if (ae > out_max_eta) out_max_eta = ae;
                if (ae >= 29.5) out_clipped = true;
                const double ec = clamp_d(lp, -30.0, 30.0);
                wk.w_1d[i] = std::exp(ec);
                if (st_s[i] == 1) ll_ev += ec;
            } else {
                wk.w_1d[i] = 0.0;
            }
        }

        // Reverse suffix sums
        std::fill(wk.c0_h.begin(), wk.c0_h.end(), 0.0);
        if (r > 0) std::fill(wk.g_z.begin(), wk.g_z.end(), 0.0);
        double cur_s1x = 0.0;
        size_t i_cur = N;
        for (size_t mm = M; mm-- > 0;) {
            const size_t fidx = static_cast<size_t>(first_ev_idx[mm]);
            while (i_cur > fidx) {
                --i_cur;
                const double wv = wk.w_1d[i_cur];
                wk.c0_h[static_cast<size_t>(h_s[i_cur])] += wv;
                cur_s1x += wv * x_w[i_cur];
                if (r > 0) {
                    const double* qrow = Q_z + i_cur * r;
                    for (size_t j = 0; j < r; ++j) wk.g_z[j] += wv * qrow[j];
                }
            }
            std::memcpy(wk.S0_at_mh.data() + mm * H, wk.c0_h.data(), H * sizeof(double));
            wk.S1_x_at[mm] = cur_s1x;
            if (r > 0) std::memcpy(wk.S1_at_z.data() + mm * r, wk.g_z.data(), r * sizeof(double));
        }

        // Forward competing prefix sums
        std::fill(wk.c0_h.begin(), wk.c0_h.end(), 0.0);
        std::fill(wk.c1_x.begin(), wk.c1_x.end(), 0.0);
        if (r > 0) std::fill(wk.c1_z.begin(), wk.c1_z.end(), 0.0);
        std::fill(wk.I_uu.begin(), wk.I_uu.end(), 0.0);
        std::fill(wk.sum_dm_xb_pi.begin(), wk.sum_dm_xb_pi.end(), 0.0);
        if (r > 0) {
            std::fill(wk.I_zz.begin(), wk.I_zz.end(), 0.0);
            std::fill(wk.I_uz.begin(), wk.I_uz.end(), 0.0);
            std::fill(wk.sum_dm_xb_zb.begin(), wk.sum_dm_xb_zb.end(), 0.0);
        }

        size_t i_comp = 0;
        double ll_den = 0.0;
        double sum_dm_xb2 = 0.0;
        wk.H0_pad[0] = 0.0;
        wk.xbar_pad[0] = 0.0;

        for (size_t m = 0; m < M; ++m) {
            const size_t fidx = static_cast<size_t>(first_ev_idx[m]);
            while (i_comp < fidx) {
                if (st_s[i_comp] == 2) {
                    const double wk_v = wk.w_1d[i_comp] * invG_i[i_comp];
                    const size_t s = static_cast<size_t>(cs_of_i[i_comp]);
                    wk.c0_h[static_cast<size_t>(h_s[i_comp])] += wk_v;
                    wk.c1_x[s] += wk_v * x_w[i_comp];
                    if (r > 0) {
                        const double* qrow = Q_z + i_comp * r;
                        double* cz_s = wk.c1_z.data() + s * r;
                        for (size_t j = 0; j < r; ++j) cz_s[j] += wk_v * qrow[j];
                    }
                }
                ++i_comp;
            }
            const double* s0at = wk.S0_at_mh.data() + m * H;
            double* pi_row = wk.Pi.data() + m * H;
            double s0_m = 0.0;
            for (size_t h = 0; h < H; ++h) {
                const size_t sh = (S_G == 1) ? 0 : h;
                const double val = s0at[h] + G_ev[sh * M + m] * wk.c0_h[h];
                pi_row[h] = val;
                s0_m += val;
            }
            const double s0_s = std::max(s0_m, 1e-300);
            wk.S0[m] = s0_s;
            const double inv_s0 = 1.0 / s0_s;
            for (size_t h = 0; h < H; ++h) pi_row[h] *= inv_s0;

            double s1xm = wk.S1_x_at[m];
            for (size_t s = 0; s < S_G; ++s) s1xm += G_ev[s * M + m] * wk.c1_x[s];
            const double xb = s1xm * inv_s0;
            wk.xbar[m] = xb;
            wk.xbar_pad[m + 1] = xb;

            const double dm = d_m[m];
            ll_den += dm * std::log(s0_s);
            const double dh = dm * inv_s0;
            wk.dH0[m] = dh;
            wk.H0_pad[m + 1] = wk.H0_pad[m] + dh;

            const double dm_xb = dm * xb;
            sum_dm_xb2 += dm_xb * xb;
            dispatch_sym_rank1_sub(isa, wk.I_uu.data(), H, pi_row, dm);
            for (size_t h = 0; h < H; ++h) wk.sum_dm_xb_pi[h] += dm_xb * pi_row[h];

            if (r > 0) {
                const double* s1z_at = wk.S1_at_z.data() + m * r;
                double* zb_row = wk.Zbar.data() + m * r;
                for (size_t j = 0; j < r; ++j) {
                    double s1j = s1z_at[j];
                    for (size_t s = 0; s < S_G; ++s) s1j += G_ev[s * M + m] * wk.c1_z[s * r + j];
                    zb_row[j] = s1j * inv_s0;
                }
                for (size_t j = 0; j < r; ++j) {
                    const double zbj = zb_row[j];
                    wk.sum_dm_xb_zb[j] += dm_xb * zbj;
                    for (size_t k = j; k < r; ++k) wk.I_zz[j * r + k] -= dm * zbj * zb_row[k];
                    for (size_t h = 0; h < H; ++h) wk.I_uz[h * r + j] -= dm * pi_row[h] * zbj;
                }
            }
        }

        // Suffix H_G[s, m]
        for (size_t s = 0; s < S_G; ++s) {
            double* hg_s = wk.H_G.data() + s * Mp1;
            hg_s[M] = 0.0;
            for (size_t mm = M; mm-- > 0;) {
                hg_s[mm] = hg_s[mm + 1] + G_ev[s * M + mm] * wk.dH0[mm];
            }
        }

        out_ll_fg = ll_ev - ll_den;
        double ll_pen = out_ll_fg;
        if (use_u) {
            double u2 = 0.0;
            for (size_t h = 0; h < H; ++h) u2 += uv_in[h] * uv_in[h];
            ll_pen -= (0.5 / tau2_hat) * u2;
        }
        out_ll_pen = ll_pen;

        double g_w = 0.0;
        I_ww_cur = 0.0;
        std::fill(wk.M_hosp.begin(), wk.M_hosp.end(), 0.0);
        std::fill(wk.Lam_hosp.begin(), wk.Lam_hosp.end(), 0.0);
        std::fill(wk.I_wu.begin(), wk.I_wu.end(), 0.0);
        if (r > 0) {
            std::fill(wk.g_z.begin(), wk.g_z.end(), 0.0);
            std::fill(wk.I_wz.begin(), wk.I_wz.end(), 0.0);
        }

        for (size_t i = 0; i < N; ++i) {
            const size_t h = static_cast<size_t>(h_s[i]);
            const size_t mi = static_cast<size_t>(m_of_i[i]);
            const size_t s = static_cast<size_t>(cs_of_i[i]);
            const double x = x_w[i], x2 = x * x, wv = wk.w_1d[i];
            const double ig = (st_s[i] == 2) ? invG_i[i] : 0.0;
            const double l0 = wv * (wk.H0_pad[mi] + ig * wk.H_G[s * Mp1 + mi]);
            const double m0 = ((st_s[i] == 1) ? 1.0 : 0.0) - l0;
            wk.Lam0[i] = l0;
            wk.M0_i[i] = m0;
            g_w += x * m0;
            I_ww_cur += l0 * x2;
            wk.M_hosp[h] += m0;
            wk.Lam_hosp[h] += l0;
            wk.I_wu[h] += l0 * x;
            if (r > 0) {
                const double* qrow = Q_z + i * r;
                double* iuz_h = wk.I_uz.data() + h * r;
                const double l0x = l0 * x;
                for (size_t j = 0; j < r; ++j) {
                    const double qj = qrow[j];
                    wk.g_z[j] += m0 * qj;
                    iuz_h[j] += l0 * qj;
                    wk.I_wz[j] += l0x * qj;
                    for (size_t k = j; k < r; ++k) wk.I_zz[j * r + k] += l0 * qj * qrow[k];
                }
            }
        }

        I_ww_cur -= sum_dm_xb2;
        for (size_t h = 0; h < H; ++h) {
            wk.I_uu[h * H + h] += wk.Lam_hosp[h];
            for (size_t hp = h + 1; hp < H; ++hp) wk.I_uu[hp * H + h] = wk.I_uu[h * H + hp];
            wk.I_wu[h] -= wk.sum_dm_xb_pi[h];
        }
        for (size_t j = 0; j < r; ++j) {
            wk.I_wz[j] -= wk.sum_dm_xb_zb[j];
            for (size_t k = j + 1; k < r; ++k) wk.I_zz[k * r + j] = wk.I_zz[j * r + k];
        }

        std::fill(wk.K_sc.begin(), wk.K_sc.end(), 0.0);
        std::fill(wk.g_sc.begin(), wk.g_sc.end(), 0.0);
        wk.K_sc[0] = I_ww_cur;
        wk.g_sc[0] = g_w;

        double gr = std::abs(g_w);
        size_t off = 1;
        if (has_b) {
            double g_b = 0.0, I_bb = 0.0, iwb = 0.0;
            for (size_t h = 0; h < H; ++h) {
                g_b += m_b_h[h] * wk.M_hosp[h];
                iwb += m_b_h[h] * wk.I_wu[h];
                double ibu = 0.0;
                const double* iuu_h = wk.I_uu.data() + h * H;
                for (size_t hp = 0; hp < H; ++hp) ibu += iuu_h[hp] * m_b_h[hp];
                wk.I_bu[h] = ibu;
                I_bb += m_b_h[h] * ibu;
            }
            gr = std::max(gr, std::abs(g_b));
            wk.g_sc[off] = g_b;
            wk.K_sc[off * dim + off] = I_bb;
            wk.K_sc[0 * dim + off] = iwb;
            wk.K_sc[off * dim + 0] = iwb;
            if (r > 0) {
                for (size_t j = 0; j < r; ++j) {
                    double ibz = 0.0;
                    for (size_t h = 0; h < H; ++h) ibz += wk.I_uz[h * r + j] * m_b_h[h];
                    wk.K_sc[off * dim + (off + 1 + j)] = ibz;
                    wk.K_sc[(off + 1 + j) * dim + off] = ibz;
                }
            }
            if (use_u) {
                const size_t uoff = off + 1 + r;
                for (size_t h = 0; h < H; ++h) {
                    const double v = tau * wk.I_bu[h];
                    wk.K_sc[off * dim + (uoff + h)] = v;
                    wk.K_sc[(uoff + h) * dim + off] = v;
                }
            }
            off += 1;
        }
        if (r > 0) {
            for (size_t j = 0; j < r; ++j) {
                gr = std::max(gr, std::abs(wk.g_z[j]));
                wk.g_sc[off + j] = wk.g_z[j];
                wk.K_sc[0 * dim + (off + j)] = wk.I_wz[j];
                wk.K_sc[(off + j) * dim + 0] = wk.I_wz[j];
                for (size_t k = 0; k < r; ++k) wk.K_sc[(off + j) * dim + (off + k)] = wk.I_zz[j * r + k];
            }
            if (use_u) {
                const size_t uoff = off + r;
                for (size_t h = 0; h < H; ++h) {
                    for (size_t j = 0; j < r; ++j) {
                        const double v = tau * wk.I_uz[h * r + j];
                        wk.K_sc[(off + j) * dim + (uoff + h)] = v;
                        wk.K_sc[(uoff + h) * dim + (off + j)] = v;
                    }
                }
            }
            off += r;
        }
        if (use_u) {
            for (size_t h = 0; h < H; ++h) {
                const double gu = wk.M_hosp[h] - uv_in[h] / tau2_hat;
                wk.g_u[h] = gu;
                gr = std::max(gr, std::abs(gu));
                wk.g_sc[off + h] = tau * gu;
                const double vw = tau * wk.I_wu[h];
                wk.K_sc[0 * dim + (off + h)] = vw;
                wk.K_sc[(off + h) * dim + 0] = vw;
                for (size_t hp = 0; hp < H; ++hp) {
                    wk.K_sc[(off + h) * dim + (off + hp)] = tau2_hat * wk.I_uu[h * H + hp] + ((h == hp) ? 1.0 : 0.0);
                }
            }
        }
        out_g_raw = gr;
    };

    double ll = 0.0, g_raw = 0.0, max_eta = 0.0;
    bool clipped = false;
    eval_full(bw, bb, wk.gam_c.data(), wk.u_c.data(), ll, ll_fg_cur, clipped, g_raw, max_eta);

    auto state_b_finite = [&]() -> bool {
        return std::isfinite(ll) && std::isfinite(ll_fg_cur) && std::isfinite(max_eta) &&
               std::isfinite(g_raw) && std::isfinite(bw) && std::isfinite(bb) &&
               vec_all_finite(wk.gam_c.data(), r) &&
               (!use_u || vec_all_finite(wk.u_c.data(), H)) &&
               vec_all_finite(wk.g_sc.data(), dim) &&
               vec_all_finite(wk.K_sc.data(), dim * dim);
    };
    if (!state_b_finite()) return false;

    bool conv_b = (g_raw < tol_b && !clipped);
    double last_step_max = 0.0;
    for (int it = 0; it < max_iter; ++it) {
        if (!state_b_finite()) return false;
        if (g_raw < tol_b && !clipped) {
            conv_b = true;
            break;
        }
        double kd_max = 1.0;
        for (size_t j = 0; j < dim; ++j) kd_max = std::max(kd_max, wk.K_sc[j * dim + j]);
        const double ridge = std::max(1e-10 * kd_max, 1e-12);
        if (!solve_sym_spd_or_lu(wk.K_sc.data(), wk.g_sc.data(), dim, ridge, wk.step.data(), wk.solve_work) ||
            !vec_all_finite(wk.step.data(), dim)) {
            return false;
        }
        double dbw = wk.step[0];
        size_t off = 1;
        double dbb = has_b ? wk.step[off] : 0.0;
        off += n_b;
        for (size_t j = 0; j < r; ++j) wk.dgm[j] = wk.step[off + j];
        off += r;
        for (size_t h = 0; h < H; ++h) wk.duv[h] = use_u ? (tau * wk.step[off + h]) : 0.0;

        double ml = 0.0;
        for (size_t i = 0; i < N; ++i) {
            if ((i < first0) && !(st_s[i] == 2 && stratum_pos_g[static_cast<size_t>(cs_of_i[i])])) continue;
            double dlp = dbw * x_w[i] + (has_b ? (dbb * wk.x_b_i[i]) : 0.0);
            if (r > 0) {
                const double* qrow = Q_z + i * r;
                for (size_t j = 0; j < r; ++j) dlp += qrow[j] * wk.dgm[j];
            }
            if (use_u) dlp += wk.duv[h_s[i]];
            if (!std::isfinite(dlp)) return false;
            ml = std::max(ml, std::abs(dlp));
        }
        if (ml > 2.5) {
            const double sc = 2.5 / ml;
            dbw *= sc;
            dbb *= sc;
            for (size_t j = 0; j < r; ++j) wk.dgm[j] *= sc;
            for (size_t h = 0; h < H; ++h) wk.duv[h] *= sc;
        }

        double alpha_ls = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < 15; ++ls) {
            const double cbw = bw + alpha_ls * dbw;
            const double cbb = bb + alpha_ls * dbb;
            for (size_t j = 0; j < r; ++j) wk.cg[j] = wk.gam_c[j] + alpha_ls * wk.dgm[j];
            for (size_t h = 0; h < H; ++h) wk.cu[h] = wk.u_c[h] + alpha_ls * wk.duv[h];
            double ll_c = 0.0, ll_fg_c = 0.0, gr_c = 0.0, me_c = 0.0;
            bool cl_c = false;
            eval_full(cbw, cbb, wk.cg.data(), wk.cu.data(), ll_c, ll_fg_c, cl_c, gr_c, me_c);
            if (std::isfinite(ll_c) && std::isfinite(ll_fg_c) && std::isfinite(gr_c) && std::isfinite(me_c) &&
                vec_all_finite(wk.g_sc.data(), dim) && vec_all_finite(wk.K_sc.data(), dim * dim) &&
                ll_c >= ll - 1e-11 * std::max(1.0, std::abs(ll))) {
                bw = cbw;
                bb = cbb;
                wk.gam_c.swap(wk.cg);
                wk.u_c.swap(wk.cu);
                ll = ll_c;
                ll_fg_cur = ll_fg_c;
                clipped = cl_c;
                g_raw = gr_c;
                max_eta = me_c;
                accepted = true;
                break;
            }
            alpha_ls *= 0.5;
        }
        if (!accepted) {
            eval_full(bw, bb, wk.gam_c.data(), wk.u_c.data(), ll, ll_fg_cur, clipped, g_raw, max_eta);
            break;
        }
        last_step_max = std::max(std::abs(alpha_ls * dbw), std::abs(alpha_ls * dbb));
        for (size_t j = 0; j < r; ++j) last_step_max = std::max(last_step_max, std::abs(alpha_ls * wk.dgm[j]));
        if (use_u) {
            for (size_t h = 0; h < H; ++h) last_step_max = std::max(last_step_max, std::abs(alpha_ls * wk.duv[h]));
        }
        if (last_step_max < tol_b && g_raw < 1e-6) {
            conv_b = true;
            break;
        }
    }

    if (!state_b_finite() || clipped || max_eta >= 18.0 || g_raw > 1e-4 || ((!conv_b) && last_step_max > 0.05)) {
        return false;
    }

    // Exact profiled information I_prof
    double I_prof = I_ww_cur;
    wk.tmp_vec.assign(n_nuis, 0.0);
    if (n_nuis > 0) {
        std::vector<double> K_nn_sc(n_nuis * n_nuis);
        for (size_t i = 0; i < n_nuis; ++i) {
            for (size_t j = 0; j < n_nuis; ++j) {
                K_nn_sc[i * n_nuis + j] = wk.K_sc[(1 + i) * dim + (1 + j)];
            }
        }
        wk.K_nn_pinv.resize(n_nuis * n_nuis);
        if (!sym_pinv_rcond(K_nn_sc.data(), n_nuis, 1e-12, wk.K_nn_pinv.data(), wk.eigh_d, wk.eigh_Z, wk.eigh_e)) {
            return false;
        }
        wk.I_wn.resize(n_nuis);
        const size_t u_loc = n_b + r;
        for (size_t i = 0; i < n_nuis; ++i) {
            const double di = (use_u && i >= u_loc) ? tau : 1.0;
            wk.I_wn[i] = wk.K_sc[1 + i] / di;
            for (size_t j = 0; j < n_nuis; ++j) {
                const double dj = (use_u && j >= u_loc) ? tau : 1.0;
                wk.K_nn_pinv[i * n_nuis + j] *= (di * dj);
            }
        }
        double sub = 0.0;
        for (size_t i = 0; i < n_nuis; ++i) {
            const double* krow = wk.K_nn_pinv.data() + i * n_nuis;
            double sv = 0.0;
            for (size_t j = 0; j < n_nuis; ++j) sv += krow[j] * wk.I_wn[j];
            wk.tmp_vec[i] = sv;
            sub += wk.I_wn[i] * sv;
        }
        I_prof = I_ww_cur - sub;
    }
    if (!(I_prof > 1e-8)) return false;

    // Prefix & suffix integrals for x_w (and Q_z if r > 0) at converged MLE
    wk.A0_pad.resize(Mp1);
    wk.B0_pad.resize(Mp1);
    wk.A0_pad[0] = 0.0;
    wk.B0_pad[0] = 0.0;
    for (size_t m = 0; m < M; ++m) {
        const double xb = wk.xbar[m], dh = wk.dH0[m];
        wk.A0_pad[m + 1] = wk.A0_pad[m] + xb * dh;
        wk.B0_pad[m + 1] = wk.B0_pad[m] + xb * xb * dh;
    }
    wk.A_G.assign(S_G * Mp1, 0.0);
    wk.B_G.assign(S_G * Mp1, 0.0);
    for (size_t s = 0; s < S_G; ++s) {
        double* ag_s = wk.A_G.data() + s * Mp1;
        double* bg_s = wk.B_G.data() + s * Mp1;
        for (size_t mm = M; mm-- > 0;) {
            const double gdh = G_ev[s * M + mm] * wk.dH0[mm];
            const double xb = wk.xbar[mm];
            ag_s[mm] = ag_s[mm + 1] + gdh * xb;
            bg_s[mm] = bg_s[mm + 1] + gdh * xb * xb;
        }
    }

    wk.U_h_w_naive.assign(H, 0.0);
    wk.H_h_ww.assign(H, 0.0);
    for (size_t i = 0; i < N; ++i) {
        const size_t h = static_cast<size_t>(h_s[i]);
        const size_t mi = static_cast<size_t>(m_of_i[i]);
        const size_t s = static_cast<size_t>(cs_of_i[i]);
        const double x = x_w[i], x2 = x * x, wv = wk.w_1d[i];
        const double ig = (st_s[i] == 2) ? invG_i[i] : 0.0;
        const double A_i = wv * (wk.A0_pad[mi] + ig * wk.A_G[s * Mp1 + mi]);
        const double B_i = wv * (wk.B0_pad[mi] + ig * wk.B_G[s * Mp1 + mi]);
        const double ds = (st_s[i] == 1) ? 1.0 : 0.0;
        wk.U_h_w_naive[h] += x * wk.M0_i[i] - ds * wk.xbar_pad[mi] + A_i;
        wk.H_h_ww[h] += wk.Lam0[i] * x2 - 2.0 * x * A_i + B_i;
    }

    wk.psi_h_w.resize(H);
    fg_accum_hosp_ipcw_scalar(
        N, M, H, S_G, K_tot, x_w, wk.w_1d.data(), invG_i,
        h_s, st_s, cs_of_i, c_stratum_off, c_cnt, n_c_risk, comp_end_idx, m_after_u,
        r_risk_i, r_cens_i, wk.H_G.data(), wk.A_G.data(), sidx,
        wk.v_ipcw, wk.p_ipcw, wk.psi_h_w.data()
    );

    wk.U_h_prof_naive.resize(H);
    wk.Psi_h_prof.resize(H);
    wk.U_h_prof.resize(H);
    if (n_nuis > 0) {
        wk.U_h_u_naive.assign(H * H, 0.0);
        for (size_t h = 0; h < H; ++h) {
            for (size_t hp = 0; hp < H; ++hp) {
                wk.U_h_u_naive[h * H + hp] = ((h == hp) ? (wk.M_hosp[h] + wk.Lam_hosp[h]) : 0.0) - wk.I_uu[h * H + hp];
            }
        }
        for (size_t i = 0; i < N; ++i) {
            if (st_s[i] == 1 && m_of_i[i] > 0) {
                const size_t h = static_cast<size_t>(h_s[i]);
                const double* pi_m = wk.Pi.data() + static_cast<size_t>(m_of_i[i] - 1) * H;
                double* urow = wk.U_h_u_naive.data() + h * H;
                for (size_t hp = 0; hp < H; ++hp) urow[hp] -= pi_m[hp];
            }
        }
        wk.U_h_nuis.assign(H * n_nuis, 0.0);
        wk.Psi_h_nuis.assign(H * n_nuis, 0.0);
        size_t off = 0;
        if (has_b) {
            for (size_t h = 0; h < H; ++h) {
                const double* urow = wk.U_h_u_naive.data() + h * H;
                double ub = 0.0;
                for (size_t hp = 0; hp < H; ++hp) ub += urow[hp] * m_b_h[hp];
                wk.U_h_nuis[h * n_nuis + off] = ub;
            }
            off += 1;
        }
        if (r > 0) {
            wk.A_z0_pad.assign(Mp1 * r, 0.0);
            for (size_t m = 0; m < M; ++m) {
                const double dh = wk.dH0[m];
                const double* zb_m = wk.Zbar.data() + m * r;
                const double* prev = wk.A_z0_pad.data() + m * r;
                double* nxt = wk.A_z0_pad.data() + (m + 1) * r;
                for (size_t j = 0; j < r; ++j) nxt[j] = prev[j] + dh * zb_m[j];
            }
            wk.A_zG.assign(S_G * Mp1 * r, 0.0);
            for (size_t s = 0; s < S_G; ++s) {
                for (size_t mm = M; mm-- > 0;) {
                    const double gdh = G_ev[s * M + mm] * wk.dH0[mm];
                    const double* zb_m = wk.Zbar.data() + mm * r;
                    const double* nxt = wk.A_zG.data() + (s * Mp1 + mm + 1) * r;
                    double* cur = wk.A_zG.data() + (s * Mp1 + mm) * r;
                    for (size_t j = 0; j < r; ++j) cur[j] = nxt[j] + gdh * zb_m[j];
                }
            }
            for (size_t i = 0; i < N; ++i) {
                const size_t h = static_cast<size_t>(h_s[i]);
                const size_t mi = static_cast<size_t>(m_of_i[i]);
                const size_t s = static_cast<size_t>(cs_of_i[i]);
                const double wv = wk.w_1d[i];
                const double ig = (st_s[i] == 2) ? invG_i[i] : 0.0;
                const double ds = (st_s[i] == 1) ? 1.0 : 0.0;
                const double* qrow = Q_z + i * r;
                const double* az0 = wk.A_z0_pad.data() + mi * r;
                const double* azg = wk.A_zG.data() + (s * Mp1 + mi) * r;
                const double* zb_i = (mi > 0) ? (wk.Zbar.data() + (mi - 1) * r) : nullptr;
                double* un_h = wk.U_h_nuis.data() + h * n_nuis + off;
                for (size_t j = 0; j < r; ++j) {
                    un_h[j] += qrow[j] * wk.M0_i[i] - (zb_i ? zb_i[j] * ds : 0.0) + wv * (az0[j] + ig * azg[j]);
                }
            }
            off += r;
        }
        if (use_u) {
            for (size_t h = 0; h < H; ++h) {
                const double* urow = wk.U_h_u_naive.data() + h * H;
                double* un_h = wk.U_h_nuis.data() + h * n_nuis + off;
                for (size_t hp = 0; hp < H; ++hp) {
                    un_h[hp] = urow[hp] - ((h == hp) ? (wk.u_c[h] / tau2_hat) : 0.0);
                }
            }
        }

        if (K_tot > 0 && !sidx.comp_list.empty() && S_G != H) {
            if (use_u) {
                wk.Psi_h_u.resize(H * H);
                fg_accum_hosp_ipcw_u_matrix(
                    N, M, H, S_G, K_tot, wk.w_1d.data(), invG_i, wk.Pi.data(), wk.dH0.data(),
                    G_ev, wk.H_G.data(), h_s, st_s, cs_of_i, c_stratum_off, c_cnt, n_c_risk,
                    comp_end_idx, m_after_u, r_risk_i, r_cens_i, sidx, wk, wk.Psi_h_u.data()
                );
                const size_t u_off = n_b + r;
                for (size_t h = 0; h < H; ++h) {
                    const double* prow = wk.Psi_h_u.data() + h * H;
                    if (has_b) {
                        double pb = 0.0;
                        for (size_t hp = 0; hp < H; ++hp) pb += prow[hp] * m_b_h[hp];
                        wk.Psi_h_nuis[h * n_nuis + 0] = pb;
                    }
                    for (size_t hp = 0; hp < H; ++hp) wk.Psi_h_nuis[h * n_nuis + u_off + hp] = prow[hp];
                }
            } else if (has_b) {
                wk.A_bG.assign(S_G * Mp1, 0.0);
                for (size_t s = 0; s < S_G; ++s) {
                    double* ab_s = wk.A_bG.data() + s * Mp1;
                    for (size_t mm = M; mm-- > 0;) {
                        const double* pi_m = wk.Pi.data() + mm * H;
                        double xbm = 0.0;
                        for (size_t hp = 0; hp < H; ++hp) xbm += pi_m[hp] * m_b_h[hp];
                        ab_s[mm] = ab_s[mm + 1] + G_ev[s * M + mm] * wk.dH0[mm] * xbm;
                    }
                }
                wk.psi_h_b.resize(H);
                fg_accum_hosp_ipcw_scalar(
                    N, M, H, S_G, K_tot, wk.x_b_i.data(), wk.w_1d.data(), invG_i,
                    h_s, st_s, cs_of_i, c_stratum_off, c_cnt, n_c_risk, comp_end_idx, m_after_u,
                    r_risk_i, r_cens_i, wk.H_G.data(), wk.A_bG.data(), sidx,
                    wk.v_ipcw, wk.p_ipcw, wk.psi_h_b.data()
                );
                for (size_t h = 0; h < H; ++h) wk.Psi_h_nuis[h * n_nuis + 0] = wk.psi_h_b[h];
            }
            if (r > 0) {
                wk.xbar_b.resize(N);
                wk.A_bG.resize(S_G * Mp1);
                wk.psi_h_zk.resize(H);
                for (size_t j = 0; j < r; ++j) {
                    for (size_t i = 0; i < N; ++i) wk.xbar_b[i] = Q_z[i * r + j];
                    for (size_t s = 0; s < S_G; ++s) {
                        for (size_t m = 0; m <= M; ++m) {
                            wk.A_bG[s * Mp1 + m] = wk.A_zG[(s * Mp1 + m) * r + j];
                        }
                    }
                    fg_accum_hosp_ipcw_scalar(
                        N, M, H, S_G, K_tot, wk.xbar_b.data(), wk.w_1d.data(), invG_i,
                        h_s, st_s, cs_of_i, c_stratum_off, c_cnt, n_c_risk, comp_end_idx, m_after_u,
                        r_risk_i, r_cens_i, wk.H_G.data(), wk.A_bG.data(), sidx,
                        wk.v_ipcw, wk.p_ipcw, wk.psi_h_zk.data()
                    );
                    for (size_t h = 0; h < H; ++h) wk.Psi_h_nuis[h * n_nuis + n_b + j] = wk.psi_h_zk[h];
                }
            }
        }

        for (size_t h = 0; h < H; ++h) {
            const double* un_h = wk.U_h_nuis.data() + h * n_nuis;
            const double* pn_h = wk.Psi_h_nuis.data() + h * n_nuis;
            double sub_n = 0.0, sub_p = 0.0;
            for (size_t j = 0; j < n_nuis; ++j) {
                sub_n += un_h[j] * wk.tmp_vec[j];
                sub_p += pn_h[j] * wk.tmp_vec[j];
            }
            wk.U_h_prof_naive[h] = wk.U_h_w_naive[h] - sub_n;
            wk.Psi_h_prof[h] = wk.psi_h_w[h] - sub_p;
            wk.U_h_prof[h] = wk.U_h_prof_naive[h] + wk.Psi_h_prof[h];
        }
    } else {
        for (size_t h = 0; h < H; ++h) {
            wk.U_h_prof_naive[h] = wk.U_h_w_naive[h];
            wk.Psi_h_prof[h] = wk.psi_h_w[h];
            wk.U_h_prof[h] = wk.U_h_w_naive[h] + wk.psi_h_w[h];
        }
    }

    double eta_tmp = 1.0;
    const bool ok = cr2_q_and_marginal_single(
        1, H, wk.U_h_prof.data(), wk.H_h_ww.data(), &I_ww_cur, &I_prof, &bw,
        true, true, &out_V_cr2, &out_V_model, eta_tmp, &out_df_marg,
        out_e_h, out_orth_h, out_prec_h, wk.cr2_sc
    );
    if (!ok) return false;

    out_U_prof = I_prof * bw;
    out_I_prof = I_prof;
    out_beta_w = bw;
    out_loglik = ll_fg_cur;
    if (out_u_hosp_naive) std::memcpy(out_u_hosp_naive, wk.U_h_prof_naive.data(), H * sizeof(double));
    if (out_psi_hosp_ipcw) std::memcpy(out_psi_hosp_ipcw, wk.Psi_h_prof.data(), H * sizeof(double));
    return true;
}

}  // namespace

extern "C" {

int quickmaffs_survival_isa_level() {
    return detect_runtime_isa();
}

int quickmaffs_survival_mundlak_winsorize_f64(
    const double* E_b,        // [B * N]
    const int64_t* h_s,       // [N]
    const double* n_h,        // [H]
    size_t B,
    size_t N,
    size_t H,
    double c_huber,
    size_t n_threads,
    double* out_X_w,          // [B * N]
    double* out_M_B_std,      // [B * H]
    double* out_feat_scale,   // [B]
    int64_t* out_n_nonmed     // [B]
) {
    if (!E_b || !h_s || !n_h || !out_X_w || !out_M_B_std || !out_feat_scale || !out_n_nonmed) return -1;
    if (B == 0 || N == 0 || H == 0) return 0;

    std::vector<uint8_t> is_multi(N, 0);
    size_t n_multi = 0;
    for (size_t i = 0; i < N; ++i) {
        if (h_s[i] < 0 || static_cast<size_t>(h_s[i]) >= H) return -1;
        if (n_h[h_s[i]] >= 2.0) {
            is_multi[i] = 1;
            ++n_multi;
        }
    }
    if (n_multi < 2) {
        std::memset(out_X_w, 0, B * N * sizeof(double));
        std::memset(out_M_B_std, 0, B * H * sizeof(double));
        std::memset(out_feat_scale, 0, B * sizeof(double));
        std::memset(out_n_nonmed, 0, B * sizeof(int64_t));
        return 0;
    }

    std::vector<double> inv_nh(H);
    for (size_t h = 0; h < H; ++h) inv_nh[h] = 1.0 / std::max(n_h[h], 1.0);
    const bool finite_huber = std::isfinite(c_huber);
    [[maybe_unused]] const int eff_threads = resolve_threads(n_threads);

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
#endif
    {
        std::vector<double> m_raw(H), clip_mean(H), ew(N), xclip(N), xrec(N);
        std::vector<double> buf_m(n_multi), dev_m(n_multi), abs_m(n_multi), nz_buf(n_multi);

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t g = 0; g < B; ++g) {
            const double* row = E_b + g * N;
            std::fill(m_raw.begin(), m_raw.end(), 0.0);
            double e_min = row[0], e_max = row[0], e_max_abs = std::abs(row[0]);
            for (size_t i = 0; i < N; ++i) {
                const double v = row[i];
                m_raw[h_s[i]] += v;
                if (v < e_min) e_min = v;
                if (v > e_max) e_max = v;
                if (std::abs(v) > e_max_abs) e_max_abs = std::abs(v);
            }
            for (size_t h = 0; h < H; ++h) m_raw[h] *= inv_nh[h];

            const double raw_ptp_all = e_max - e_min;
            const double within_floor = 1e-10 * std::max(std::max(raw_ptp_all, e_max_abs), 1.0);

            size_t km = 0;
            double wm_min = std::numeric_limits<double>::infinity();
            double wm_max = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < N; ++i) {
                const double v = row[i] - m_raw[h_s[i]];
                ew[i] = v;
                if (is_multi[i]) {
                    buf_m[km++] = v;
                    if (v < wm_min) wm_min = v;
                    if (v > wm_max) wm_max = v;
                }
            }
            const double row_ptp = wm_max - wm_min;
            const bool has_within_var = (row_ptp > within_floor);
            const double rel_eps = 1e-12 * std::max(row_ptp, 1e-300);

            const double med = fast_median_inplace(buf_m.data(), n_multi);
            int64_t n_nonmed = 0;
            km = 0;
            for (size_t i = 0; i < N; ++i) {
                if (is_multi[i]) {
                    const double dv = ew[i] - med;
                    const double adv = std::abs(dv);
                    dev_m[km] = dv;
                    abs_m[km] = adv;
                    ++km;
                    if (adv > rel_eps) ++n_nonmed;
                }
            }
            out_n_nonmed[g] = has_within_var ? n_nonmed : 0;

            if (!finite_huber) {
                std::memcpy(xclip.data(), ew.data(), N * sizeof(double));
            } else {
                std::memcpy(buf_m.data(), abs_m.data(), n_multi * sizeof(double));
                double scale = MAD_CONST * fast_median_inplace(buf_m.data(), n_multi);
                if (row_ptp > 0.0 && scale <= rel_eps) {
                    km = 0;
                    for (size_t i = 0; i < N; ++i) {
                        if (is_multi[i]) buf_m[km++] = ew[i];
                    }
                    std::sort(buf_m.begin(), buf_m.end());
                    const double q25 = sorted_percentile_linear(buf_m.data(), n_multi, 25.0);
                    const double q75 = sorted_percentile_linear(buf_m.data(), n_multi, 75.0);
                    scale = (q75 - q25) / IQR_CONST;
                    if (scale <= rel_eps) {
                        size_t knz = 0;
                        for (size_t k = 0; k < n_multi; ++k) {
                            if (abs_m[k] > rel_eps) nz_buf[knz++] = abs_m[k];
                        }
                        scale = (knz > 0) ? (MAD_CONST * fast_median_inplace(nz_buf.data(), knz)) : 0.0;
                    }
                }
                const double cap = c_huber * scale;
                km = 0;
                for (size_t i = 0; i < N; ++i) {
                    if (is_multi[i]) {
                        const double dv = dev_m[km++];
                        xclip[i] = (scale > 0.0) ? (med + clamp_d(dv, -cap, cap)) : ew[i];
                    } else {
                        xclip[i] = 0.0;
                    }
                }
            }

            std::fill(clip_mean.begin(), clip_mean.end(), 0.0);
            for (size_t i = 0; i < N; ++i) clip_mean[h_s[i]] += xclip[i];
            for (size_t h = 0; h < H; ++h) clip_mean[h] *= inv_nh[h];

            double sum_x = 0.0;
            for (size_t i = 0; i < N; ++i) {
                const double xr = is_multi[i] ? (xclip[i] - clip_mean[h_s[i]]) : 0.0;
                xrec[i] = xr;
                sum_x += xr;
            }
            const double mean_x = sum_x / static_cast<double>(N);
            double ss = 0.0;
            for (size_t i = 0; i < N; ++i) {
                const double dx = xrec[i] - mean_x;
                ss += dx * dx;
            }
            const double fscale = (N > 1) ? std::sqrt(ss / static_cast<double>(N - 1)) : 0.0;
            const bool has_var = has_within_var && (fscale > within_floor);
            out_feat_scale[g] = has_var ? fscale : 0.0;
            double* xw_out = out_X_w + g * N;
            if (has_var) {
                const double inv_fs = 1.0 / fscale;
                for (size_t i = 0; i < N; ++i) xw_out[i] = xrec[i] * inv_fs;
            } else {
                std::memset(xw_out, 0, N * sizeof(double));
            }

            double w_bar = 0.0, mb_raw_sc = 0.0;
            for (size_t h = 0; h < H; ++h) {
                w_bar += m_raw[h] * n_h[h];
                if (std::abs(m_raw[h]) > mb_raw_sc) mb_raw_sc = std::abs(m_raw[h]);
            }
            w_bar /= static_cast<double>(N);
            double mb_sc = 0.0;
            for (size_t h = 0; h < H; ++h) {
                const double c = m_raw[h] - w_bar;
                if (std::abs(c) > mb_sc) mb_sc = std::abs(c);
            }
            const bool mb_ok = (mb_sc > 1e-12 * std::max(mb_raw_sc, 1e-300));
            double* mb_out = out_M_B_std + g * H;
            if (mb_ok) {
                const double inv_mb = 1.0 / mb_sc;
                for (size_t h = 0; h < H; ++h) mb_out[h] = (m_raw[h] - w_bar) * inv_mb;
            } else {
                std::memset(mb_out, 0, H * sizeof(double));
            }
        }
    }
    return 0;
}

int quickmaffs_survival_fubini_batch_f64(
    const double* X_w,          // [B * N]
    const double* M_B,          // [B * H]
    const uint8_t* has_var_b,   // [B]
    const int64_t* h_s,         // [N]
    const double* d_s,          // [N]
    const double* d_g_i,        // [N]
    const int64_t* first_ev_idx,// [M]
    const int64_t* m_of_i,      // [N]
    const double* w,            // [N]
    const double* S0,           // [M]
    const double* d_m,          // [M]
    const double* dH0,          // [M]
    const double* dH0_g1,       // [M]
    const double* dH0_g2,       // [M]
    const double* dm_g1,        // [M]
    const double* dm_g2,        // [M]
    const double* Lam0,         // [N]
    const double* Lam1,         // [N]
    const double* Lam2,         // [N]
    const double* M0_i,         // [N]
    const double* M1_i,         // [N]
    const double* D_z0,         // [N * r_cov]
    const double* D_z1,         // [N * r_cov]
    const double* I_uu,         // [H * H]
    const double* M_hosp0,      // [H]
    const double* K_base_pinv,  // [dim0 * dim0]
    const double* C_base_from_m,// [dim0 * H]
    const double* Kinv_C,       // [dim0 * H]
    const double* U_hosp_base,  // [H * dim0]
    const double* Ubase_Kinv,   // [H * dim0]
    const double* U_hosp_u_cox, // [H * H]
    size_t B,
    size_t N,
    size_t M,
    size_t H,
    size_t r_cov,
    size_t dim0,
    int q,
    int use_u_int,
    size_t n_threads,
    uint8_t* out_ok,            // [B]
    double* out_U_prof,         // [B * q]
    double* out_I_prof,         // [B * q * q]
    double* out_beta_w,         // [B * q]
    double* out_V_cr2,          // [B * q * q]
    double* out_V_model,        // [B * q * q]
    double* out_eta_raw,        // [B]
    double* out_df_marg,        // [B * q]
    double* out_e_h,            // [B * H * q]
    double* out_orth_h,         // [B * H * q]
    double* out_prec_h,         // [B * H * q]
    double* out_U_b0,           // [B]
    double* out_I_bb,           // [B]
    double* out_inv_s_b,        // [B]
    uint8_t* out_has_b,         // [B]
    double* out_q_b             // [B * dim0] (nullable if dim0 == 0)
) {
    if (!X_w || !M_B || !has_var_b || !h_s || !d_s || !first_ev_idx || !m_of_i ||
        !w || !S0 || !d_m || !dH0 || !Lam0 || !M0_i || !I_uu || !M_hosp0 || !U_hosp_u_cox ||
        !out_ok || !out_U_prof || !out_I_prof || !out_beta_w || !out_V_cr2 || !out_V_model ||
        !out_eta_raw || !out_df_marg || !out_e_h || !out_orth_h || !out_prec_h ||
        !out_U_b0 || !out_I_bb || !out_inv_s_b || !out_has_b) {
        return -1;
    }
    if (q != 1 && q != 2) return -1;
    if (B == 0) return 0;
    if (q == 2 && (!d_g_i || !dH0_g1 || !dH0_g2 || !dm_g1 || !dm_g2 || !Lam1 || !Lam2 || !M1_i)) return -1;
    if (r_cov > 0 && (!D_z0 || (q == 2 && !D_z1))) return -1;
    if (dim0 > 0 && (!K_base_pinv || !C_base_from_m || !Kinv_C || !U_hosp_base || !Ubase_Kinv)) return -1;
    if (use_u_int != 0 && dim0 < r_cov + H) return -1;
    if (dim0 < r_cov) return -1;
    for (size_t i = 0; i < N; ++i) {
        if (h_s[i] < 0 || static_cast<size_t>(h_s[i]) >= H) return -1;
        if (m_of_i[i] < 0 || static_cast<size_t>(m_of_i[i]) > M) return -1;
    }
    for (size_t m = 0; m < M; ++m) {
        if (first_ev_idx[m] < 0 || static_cast<size_t>(first_ev_idx[m]) >= N) return -1;
    }

    const bool use_u = (use_u_int != 0);
    const size_t qs = static_cast<size_t>(q);
    const size_t qq = qs * qs;
    [[maybe_unused]] const int eff_threads = resolve_threads(n_threads);

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
#endif
    {
        std::vector<double> xbar(M), xbar_pad(M + 1);
        std::vector<double> A0(M + 1), B0(M + 1), A1(M + 1), A2(M + 1), B1(M + 1), B2(M + 1);
        std::vector<double> Xw_M0_h(H), Xw_M1_h(H), Xw_Lam0_h(H), Xw_Lam1_h(H);
        std::vector<double> A0_w_h(H), A1_w_h(H), xbar_d0_h(H), xbar_d1_h(H);
        std::vector<double> U_h_w(H * static_cast<size_t>(q)), H_h_ww(H * qq), U_h_prof(H * static_cast<size_t>(q));
        std::vector<double> I_wu(static_cast<size_t>(q) * H);
        std::vector<double> I_w0(static_cast<size_t>(q) * dim0), I_w0_Kinv(static_cast<size_t>(q) * dim0);
        std::vector<double> c_b(dim0), q_b(dim0);
        Cr2Scratch cr2_sc;

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t g = 0; g < B; ++g) {
            if (!has_var_b[g]) {
                out_ok[g] = 0;
                out_U_b0[g] = 0.0;
                out_I_bb[g] = 0.0;
                out_inv_s_b[g] = 0.0;
                out_has_b[g] = 0;
                out_eta_raw[g] = 1.0;
                for (int a = 0; a < q; ++a) {
                    out_U_prof[g * static_cast<size_t>(q) + a] = 0.0;
                    out_beta_w[g * static_cast<size_t>(q) + a] = 0.0;
                    out_df_marg[g * static_cast<size_t>(q) + a] = 1.0;
                }
                for (size_t k = 0; k < qq; ++k) {
                    out_I_prof[g * qq + k] = 0.0;
                    out_V_cr2[g * qq + k] = ((k % (static_cast<size_t>(q) + 1)) == 0) ? 1e12 : 0.0;
                    out_V_model[g * qq + k] = ((k % (static_cast<size_t>(q) + 1)) == 0) ? 1e12 : 0.0;
                }
                const size_t Hq_z = H * static_cast<size_t>(q);
                std::memset(out_e_h + g * Hq_z, 0, Hq_z * sizeof(double));
                std::memset(out_orth_h + g * Hq_z, 0, Hq_z * sizeof(double));
                std::memset(out_prec_h + g * Hq_z, 0, Hq_z * sizeof(double));
                if (out_q_b && dim0 > 0) std::memset(out_q_b + g * dim0, 0, dim0 * sizeof(double));
                continue;
            }

            const double* xw = X_w + g * N;
            const double* mb = M_B + g * H;

            // 1. Backward suffix sum for xbar[m]
            xbar_pad[0] = 0.0;
            double cur_s1 = 0.0;
            size_t i_cur = N;
            for (size_t mm = M; mm-- > 0;) {
                const size_t fidx = static_cast<size_t>(first_ev_idx[mm]);
                while (i_cur > fidx) {
                    --i_cur;
                    cur_s1 += xw[i_cur] * w[i_cur];
                }
                const double xb = cur_s1 / S0[mm];
                xbar[mm] = xb;
                xbar_pad[mm + 1] = xb;
            }

            A0[0] = 0.0; B0[0] = 0.0;
            if (q == 2) { A1[0] = A2[0] = B1[0] = B2[0] = 0.0; }
            double sum_xb2_0 = 0.0, sum_xb2_1 = 0.0, sum_xb2_2 = 0.0;
            for (size_t m = 0; m < M; ++m) {
                const double xb = xbar[m], xb2 = xb * xb;
                A0[m + 1] = A0[m] + xb * dH0[m];
                B0[m + 1] = B0[m] + xb2 * dH0[m];
                sum_xb2_0 += xb2 * d_m[m];
                if (q == 2) {
                    A1[m + 1] = A1[m] + xb * dH0_g1[m];
                    A2[m + 1] = A2[m] + xb * dH0_g2[m];
                    B1[m + 1] = B1[m] + xb2 * dH0_g1[m];
                    B2[m + 1] = B2[m] + xb2 * dH0_g2[m];
                    sum_xb2_1 += xb2 * dm_g1[m];
                    sum_xb2_2 += xb2 * dm_g2[m];
                }
            }

            // 2. Single O(N) patient pass for all hospital sums & covariate cross-info
            std::fill(Xw_M0_h.begin(), Xw_M0_h.end(), 0.0);
            std::fill(Xw_Lam0_h.begin(), Xw_Lam0_h.end(), 0.0);
            std::fill(A0_w_h.begin(), A0_w_h.end(), 0.0);
            std::fill(xbar_d0_h.begin(), xbar_d0_h.end(), 0.0);
            std::fill(H_h_ww.begin(), H_h_ww.end(), 0.0);
            if (q == 2) {
                std::fill(Xw_M1_h.begin(), Xw_M1_h.end(), 0.0);
                std::fill(Xw_Lam1_h.begin(), Xw_Lam1_h.end(), 0.0);
                std::fill(A1_w_h.begin(), A1_w_h.end(), 0.0);
                std::fill(xbar_d1_h.begin(), xbar_d1_h.end(), 0.0);
            }
            if (dim0 > 0) std::fill(I_w0.begin(), I_w0.end(), 0.0);

            double sum_xw2_0 = 0.0, sum_xw2_1 = 0.0, sum_xw2_2 = 0.0;
            for (size_t i = 0; i < N; ++i) {
                const size_t h = static_cast<size_t>(h_s[i]);
                const size_t mi = static_cast<size_t>(m_of_i[i]);
                const double x = xw[i], x2 = x * x, wi = w[i], xw_wi = x * wi;
                const double a0 = A0[mi], b0 = B0[mi], xbi = xbar_pad[mi];

                Xw_M0_h[h] += x * M0_i[i];
                Xw_Lam0_h[h] += x * Lam0[i];
                A0_w_h[h] += wi * a0;
                xbar_d0_h[h] += d_s[i] * xbi;
                const double xl0 = x2 * Lam0[i];
                sum_xw2_0 += xl0;
                H_h_ww[h * qq + 0] += xl0 - 2.0 * xw_wi * a0 + wi * b0;

                if (q == 2) {
                    const double a1 = A1[mi], a2 = A2[mi], b1 = B1[mi], b2 = B2[mi];
                    Xw_M1_h[h] += x * M1_i[i];
                    Xw_Lam1_h[h] += x * Lam1[i];
                    A1_w_h[h] += wi * a1;
                    xbar_d1_h[h] += d_g_i[i] * xbi;
                    const double xl1 = x2 * Lam1[i];
                    const double xl2 = x2 * Lam2[i];
                    sum_xw2_1 += xl1;
                    sum_xw2_2 += xl2;
                    const double h01 = xl1 - 2.0 * xw_wi * a1 + wi * b1;
                    H_h_ww[h * 4 + 1] += h01;
                    H_h_ww[h * 4 + 2] += h01;
                    H_h_ww[h * 4 + 3] += xl2 - 2.0 * xw_wi * a2 + wi * b2;
                }
                if (r_cov > 0) {
                    const double* dz0_i = D_z0 + i * r_cov;
                    for (size_t j = 0; j < r_cov; ++j) I_w0[j] += x * dz0_i[j];
                    if (q == 2) {
                        const double* dz1_i = D_z1 + i * r_cov;
                        for (size_t j = 0; j < r_cov; ++j) I_w0[dim0 + j] += x * dz1_i[j];
                    }
                }
            }

            double U_w0[2] = {0.0, 0.0};
            double I_ww[4] = {sum_xw2_0 - sum_xb2_0, 0.0, 0.0, 0.0};
            if (q == 2) {
                I_ww[1] = I_ww[2] = sum_xw2_1 - sum_xb2_1;
                I_ww[3] = sum_xw2_2 - sum_xb2_2;
            }
            for (size_t h = 0; h < H; ++h) {
                U_w0[0] += Xw_M0_h[h];
                I_wu[h] = Xw_Lam0_h[h] - A0_w_h[h];
                U_h_w[h * static_cast<size_t>(q) + 0] = Xw_M0_h[h] - xbar_d0_h[h] + A0_w_h[h];
                if (q == 2) {
                    U_w0[1] += Xw_M1_h[h];
                    I_wu[H + h] = Xw_Lam1_h[h] - A1_w_h[h];
                    U_h_w[h * 2 + 1] = Xw_M1_h[h] - xbar_d1_h[h] + A1_w_h[h];
                }
            }

            // 3. Rank-1 bordered O(H^2) profiling of (beta_B, gamma, u)
            double I_wb[2] = {0.0, 0.0};
            double U_b0 = 0.0, I_bb = 0.0;
            for (size_t h = 0; h < H; ++h) {
                const double mbh = mb[h];
                U_b0 += mbh * M_hosp0[h];
                I_wb[0] += I_wu[h] * mbh;
                if (q == 2) I_wb[1] += I_wu[H + h] * mbh;
                double s_iu = 0.0;
                const double* iuu_h = I_uu + h * H;
                for (size_t hp = 0; hp < H; ++hp) s_iu += iuu_h[hp] * mb[hp];
                I_bb += mbh * s_iu;
            }
            out_U_b0[g] = U_b0;
            out_I_bb[g] = I_bb;

            double I_prof[4] = {};
            double U_prof[2] = {};
            if (dim0 > 0) {
                if (use_u) {
                    for (size_t h = 0; h < H; ++h) {
                        I_w0[r_cov + h] = I_wu[h];
                        if (q == 2) I_w0[dim0 + r_cov + h] = I_wu[H + h];
                    }
                }
                double cb_qb = 0.0;
                for (size_t j = 0; j < dim0; ++j) {
                    double cv = 0.0, qv = 0.0;
                    const double* c_row = C_base_from_m + j * H;
                    const double* k_row = Kinv_C + j * H;
                    for (size_t h = 0; h < H; ++h) {
                        cv += c_row[h] * mb[h];
                        qv += k_row[h] * mb[h];
                    }
                    c_b[j] = cv;
                    q_b[j] = qv;
                    cb_qb += cv * qv;
                }
                if (out_q_b) std::memcpy(out_q_b + g * dim0, q_b.data(), dim0 * sizeof(double));
                const double s_b = I_bb - cb_qb;
                const bool has_b = (s_b > 1e-10 * std::max(I_bb, 1.0));
                const double inv_s_b = has_b ? (1.0 / s_b) : 0.0;
                out_has_b[g] = has_b ? 1 : 0;
                out_inv_s_b[g] = inv_s_b;

                double Delta_wb[2] = {I_wb[0], I_wb[1]};
                for (int a = 0; a < q; ++a) {
                    const double* iw_a = I_w0.data() + static_cast<size_t>(a) * dim0;
                    double dot_q = 0.0;
                    for (size_t j = 0; j < dim0; ++j) dot_q += iw_a[j] * q_b[j];
                    Delta_wb[a] -= dot_q;
                }
                for (int a = 0; a < q; ++a) {
                    const double* iw_a = I_w0.data() + static_cast<size_t>(a) * dim0;
                    double* ik_a = I_w0_Kinv.data() + static_cast<size_t>(a) * dim0;
                    for (size_t k = 0; k < dim0; ++k) {
                        double s = 0.0;
                        const double* kcol = K_base_pinv + k * dim0;
                        for (size_t j = 0; j < dim0; ++j) s += iw_a[j] * kcol[j];
                        ik_a[k] = s;
                    }
                }
                for (int a = 0; a < q; ++a) {
                    U_prof[a] = U_w0[a] - (inv_s_b * U_b0) * Delta_wb[a];
                    const double* ik_a = I_w0_Kinv.data() + static_cast<size_t>(a) * dim0;
                    for (int b = 0; b < q; ++b) {
                        const double* iw_b = I_w0.data() + static_cast<size_t>(b) * dim0;
                        double quad = 0.0;
                        for (size_t j = 0; j < dim0; ++j) quad += ik_a[j] * iw_b[j];
                        I_prof[a * q + b] = I_ww[a * q + b] - quad - inv_s_b * Delta_wb[a] * Delta_wb[b];
                    }
                }
                for (size_t h = 0; h < H; ++h) {
                    const double* ucox_h = U_hosp_u_cox + h * H;
                    double uhb = 0.0;
                    for (size_t hp = 0; hp < H; ++hp) uhb += ucox_h[hp] * mb[hp];
                    const double* ub_h = U_hosp_base + h * dim0;
                    double qb_ub = 0.0;
                    for (size_t j = 0; j < dim0; ++j) qb_ub += q_b[j] * ub_h[j];
                    const double rhb = uhb - qb_ub;
                    const double* ubk_h = Ubase_Kinv + h * dim0;
                    for (int a = 0; a < q; ++a) {
                        const double* iw_a = I_w0.data() + static_cast<size_t>(a) * dim0;
                        double bsub = 0.0;
                        for (size_t j = 0; j < dim0; ++j) bsub += iw_a[j] * ubk_h[j];
                        U_h_prof[h * static_cast<size_t>(q) + a] =
                            U_h_w[h * static_cast<size_t>(q) + a] - bsub - (inv_s_b * rhb) * Delta_wb[a];
                    }
                }
            } else {
                const double s_b = I_bb;
                const bool has_b = (s_b > 1e-10 * std::max(I_bb, 1.0));
                const double inv_s_b = has_b ? (1.0 / s_b) : 0.0;
                out_has_b[g] = has_b ? 1 : 0;
                out_inv_s_b[g] = inv_s_b;
                for (int a = 0; a < q; ++a) {
                    U_prof[a] = U_w0[a] - (inv_s_b * U_b0) * I_wb[a];
                    for (int b = 0; b < q; ++b) {
                        I_prof[a * q + b] = I_ww[a * q + b] - inv_s_b * I_wb[a] * I_wb[b];
                    }
                }
                for (size_t h = 0; h < H; ++h) {
                    const double* ucox_h = U_hosp_u_cox + h * H;
                    double uhb = 0.0;
                    for (size_t hp = 0; hp < H; ++hp) uhb += ucox_h[hp] * mb[hp];
                    for (int a = 0; a < q; ++a) {
                        U_h_prof[h * static_cast<size_t>(q) + a] =
                            U_h_w[h * static_cast<size_t>(q) + a] - (inv_s_b * uhb) * I_wb[a];
                    }
                }
            }
            if (q == 2) I_prof[1] = I_prof[2] = 0.5 * (I_prof[1] + I_prof[2]);

            double I_pr_sq[4] = {}, I_pr_ih[4] = {}, V_mod_tmp[4] = {}, eig_p[2] = {};
            spd_powers_q(q, I_prof, 1e-12, I_pr_sq, I_pr_ih, V_mod_tmp, eig_p);
            bool rank_ok;
            if (q == 2) {
                const double tr_p = I_prof[0] + I_prof[3];
                rank_ok = (tr_p > 1e-8) && (std::min(eig_p[0], eig_p[1]) > 1e-10 * tr_p);
            } else {
                rank_ok = (I_prof[0] > 1e-8);
            }
            double bw[2] = {0.0, 0.0};
            if (rank_ok) {
                if (q == 1) {
                    bw[0] = V_mod_tmp[0] * U_prof[0];
                } else {
                    bw[0] = V_mod_tmp[0] * U_prof[0] + V_mod_tmp[1] * U_prof[1];
                    bw[1] = V_mod_tmp[2] * U_prof[0] + V_mod_tmp[3] * U_prof[1];
                }
            }

            const bool ok = cr2_q_and_marginal_single(
                q, H, U_h_prof.data(), H_h_ww.data(), I_ww, I_prof, bw,
                rank_ok, false,
                out_V_cr2 + g * qq,
                out_V_model + g * qq,
                out_eta_raw[g],
                out_df_marg + g * static_cast<size_t>(q),
                out_e_h + g * H * static_cast<size_t>(q),
                out_orth_h + g * H * static_cast<size_t>(q),
                out_prec_h + g * H * static_cast<size_t>(q),
                cr2_sc
            );
            out_ok[g] = ok ? 1 : 0;
            for (int a = 0; a < q; ++a) {
                out_U_prof[g * static_cast<size_t>(q) + a] = U_prof[a];
                out_beta_w[g * static_cast<size_t>(q) + a] = bw[a];
            }
            std::memcpy(out_I_prof + g * qq, I_prof, qq * sizeof(double));
        }
    }
    return 0;
}

int quickmaffs_survival_stage_a_polish_f64(
    const double* X_w_pol,       // [n_pol * N]
    const double* M_B_pol,       // [n_pol * H]
    const double* beta_b_init,   // [n_pol]
    const double* gamma_init,    // [n_pol * r]
    const double* u_init,        // [n_pol * H]
    const double* Q_z,           // [N * r]
    const int64_t* h_s,          // [N]
    const double* d_s,           // [N]
    const double* d_m,           // [M]
    const double* g_m,           // [M]
    const int64_t* first_ev_idx, // [M]
    const int64_t* m_of_i,       // [N]
    size_t n_pol,
    size_t N,
    size_t M,
    size_t H,
    size_t r,
    int q,
    double tau2_hat,
    int max_iter,
    size_t n_threads,
    uint8_t* out_ok,             // [n_pol]
    double* out_U_prof,          // [n_pol * q]
    double* out_I_prof,          // [n_pol * q * q]
    double* out_beta_w,          // [n_pol * q]
    double* out_beta_b,          // [n_pol]
    double* out_gamma,           // [n_pol * r]
    double* out_u,               // [n_pol * H]
    double* out_V_cr2,           // [n_pol * q * q]
    double* out_V_model,         // [n_pol * q * q]
    double* out_eta_raw,         // [n_pol]
    double* out_df_marg,         // [n_pol * q]
    double* out_e_h,             // [n_pol * H * q]
    double* out_orth_h,          // [n_pol * H * q]
    double* out_prec_h           // [n_pol * H * q]
) {
    if (n_pol == 0) return 0;
    if (!X_w_pol || !M_B_pol || !beta_b_init || !u_init || !h_s || !d_s || !d_m || !g_m ||
        !first_ev_idx || !m_of_i || !out_ok || !out_U_prof || !out_I_prof || !out_beta_w ||
        !out_beta_b || !out_u || !out_V_cr2 || !out_V_model || !out_eta_raw || !out_df_marg ||
        !out_e_h || !out_orth_h || !out_prec_h) {
        return -1;
    }
    if (q != 1 && q != 2) return -1;
    if (r > 0 && (!Q_z || !gamma_init || !out_gamma)) return -1;
    for (size_t i = 0; i < N; ++i) {
        if (h_s[i] < 0 || static_cast<size_t>(h_s[i]) >= H) return -1;
        if (m_of_i[i] < 0 || static_cast<size_t>(m_of_i[i]) > M) return -1;
    }
    for (size_t m = 0; m < M; ++m) {
        if (first_ev_idx[m] < 0 || static_cast<size_t>(first_ev_idx[m]) >= N) return -1;
    }
    const int isa = detect_runtime_isa();
    [[maybe_unused]] const int eff_threads = resolve_threads(n_threads);
    const size_t qs = static_cast<size_t>(q);
    const size_t qq = qs * qs;
    const size_t Hq = H * qs;

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
#endif
    {
        StageBWork wk;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 4)
#endif
        for (size_t k = 0; k < n_pol; ++k) {
            const bool ok = polish_stage_a_single(
                isa, N, M, H, r, q,
                X_w_pol + k * N,
                M_B_pol + k * H,
                Q_z, h_s, d_s, d_m, g_m, first_ev_idx, m_of_i,
                tau2_hat,
                beta_b_init[k],
                (r > 0 && gamma_init) ? (gamma_init + k * r) : nullptr,
                u_init + k * H,
                max_iter,
                out_U_prof + k * static_cast<size_t>(q),
                out_I_prof + k * qq,
                out_beta_w + k * static_cast<size_t>(q),
                out_beta_b[k],
                (r > 0 && out_gamma) ? (out_gamma + k * r) : nullptr,
                out_u + k * H,
                out_V_cr2 + k * qq,
                out_V_model + k * qq,
                out_eta_raw[k],
                out_df_marg + k * static_cast<size_t>(q),
                out_e_h + k * Hq,
                out_orth_h + k * Hq,
                out_prec_h + k * Hq,
                wk
            );
            out_ok[k] = ok ? 1 : 0;
        }
    }
    return 0;
}

int quickmaffs_survival_stage_b_polish_f64(
    const double* X_w_pol,       // [n_pol * N]
    const double* M_B_pol,       // [n_pol * H]
    const uint8_t* has_b_pol,    // [n_pol]
    const double* beta_w_init,   // [n_pol * q]
    const double* beta_b_init,   // [n_pol]
    const double* gamma_init,    // [n_pol * r]
    const double* u_init,        // [n_pol * H]
    const double* Q_z,           // [N * r]
    const int64_t* h_s,          // [N]
    const double* d_s,           // [N]
    const double* d_m,           // [M]
    const double* g_m,           // [M]
    const int64_t* first_ev_idx, // [M]
    const int64_t* m_of_i,       // [N]
    size_t n_pol,
    size_t N,
    size_t M,
    size_t H,
    size_t r,
    int q,
    double tau2_hat,
    int max_iter,
    size_t n_threads,
    uint8_t* out_ok,             // [n_pol]
    double* out_U_prof,          // [n_pol * q]
    double* out_I_prof,          // [n_pol * q * q]
    double* out_beta_w,          // [n_pol * q]
    double* out_V_cr2,           // [n_pol * q * q]
    double* out_V_model,         // [n_pol * q * q]
    double* out_eta_raw,         // [n_pol]
    double* out_df_marg,         // [n_pol * q]
    double* out_e_h,             // [n_pol * H * q]
    double* out_orth_h,          // [n_pol * H * q]
    double* out_prec_h           // [n_pol * H * q]
) {
    if (n_pol == 0) return 0;
    if (!X_w_pol || !M_B_pol || !has_b_pol || !beta_w_init || !beta_b_init || !u_init ||
        !h_s || !d_s || !d_m || !g_m || !first_ev_idx || !m_of_i || !out_ok ||
        !out_U_prof || !out_I_prof || !out_beta_w || !out_V_cr2 || !out_V_model ||
        !out_eta_raw || !out_df_marg || !out_e_h || !out_orth_h || !out_prec_h) {
        return -1;
    }
    if (q != 1 && q != 2) return -1;
    if (r > 0 && (!Q_z || !gamma_init)) return -1;
    for (size_t i = 0; i < N; ++i) {
        if (h_s[i] < 0 || static_cast<size_t>(h_s[i]) >= H) return -1;
        if (m_of_i[i] < 0 || static_cast<size_t>(m_of_i[i]) > M) return -1;
    }
    for (size_t m = 0; m < M; ++m) {
        if (first_ev_idx[m] < 0 || static_cast<size_t>(first_ev_idx[m]) >= N) return -1;
    }
    const int isa = detect_runtime_isa();
    [[maybe_unused]] const int eff_threads = resolve_threads(n_threads);
    const size_t qs = static_cast<size_t>(q);
    const size_t qq = qs * qs;
    const size_t Hq = H * qs;

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
#endif
    {
        StageBWork wk;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 4)
#endif
        for (size_t k = 0; k < n_pol; ++k) {
            const bool ok = polish_stage_b_single(
                isa, N, M, H, r, q,
                X_w_pol + k * N,
                M_B_pol + k * H,
                has_b_pol[k] != 0,
                Q_z, h_s, d_s, d_m, g_m, first_ev_idx, m_of_i,
                tau2_hat,
                beta_w_init + k * static_cast<size_t>(q),
                beta_b_init[k],
                (r > 0 && gamma_init) ? (gamma_init + k * r) : nullptr,
                u_init + k * H,
                max_iter,
                out_U_prof + k * static_cast<size_t>(q),
                out_I_prof + k * qq,
                out_beta_w + k * static_cast<size_t>(q),
                out_V_cr2 + k * qq,
                out_V_model + k * qq,
                out_eta_raw[k],
                out_df_marg + k * static_cast<size_t>(q),
                out_e_h + k * Hq,
                out_orth_h + k * Hq,
                out_prec_h + k * Hq,
                wk
            );
            out_ok[k] = ok ? 1 : 0;
        }
    }
    return 0;
}

int quickmaffs_el_spa_cr2_f64(
    const double* scores_soa,     // [H * G]
    const double* precision_soa,  // [H * G] (nullable -> uniform 1.0)
    const double* e_cr2_soa,      // [H * G] (nullable -> compute 1-df CR2 residuals)
    const double* v_ref_in,       // [G] (nullable -> use V_cr2)
    const double* nu_ref_in,      // [G] (nullable -> use nu_BM)
    size_t H,
    size_t G,
    double c_u,
    int use_subgaussian_cap,
    size_t n_threads,
    double* out_p_el_spa,         // [G]
    double* out_tau,              // [G]
    double* out_nu_bm,            // [G]
    double* out_nu_ref,           // [G]
    double* out_v_cr2,            // [G]
    double* out_lambda_emp,       // [G]
    double* out_w_adj             // [G]
) {
    if (!scores_soa || !out_p_el_spa || !out_tau || !out_nu_bm || !out_nu_ref ||
        !out_v_cr2 || !out_lambda_emp || !out_w_adj) {
        return -1;
    }
    if (G == 0) return 0;
    if (H < 2) {
        for (size_t g = 0; g < G; ++g) {
            out_p_el_spa[g] = 1.0;
            out_tau[g] = 0.0;
            out_nu_bm[g] = 1.0;
            out_nu_ref[g] = 1.0;
            out_v_cr2[g] = 0.0;
            out_lambda_emp[g] = 0.0;
            out_w_adj[g] = 0.0;
        }
        return 0;
    }

    [[maybe_unused]] const int eff_threads = resolve_threads(n_threads);
    const double nan_v = std::numeric_limits<double>::quiet_NaN();

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
#endif
    {
        std::vector<double> s_col(H), w_col(H), w_p2(H), e_col(H);
        std::vector<double> d_act(H), sq_d_act(H), u_act(H), ds_act(H);
        std::vector<size_t> idx_act(H);

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t g = 0; g < G; ++g) {
            bool all_fin = true;
            double w_max = 0.0;
            for (size_t h = 0; h < H; ++h) {
                const double sv = scores_soa[h * G + g];
                const double wv = precision_soa ? precision_soa[h * G + g] : 1.0;
                if (!std::isfinite(sv) || !std::isfinite(wv)) {
                    all_fin = false;
                    break;
                }
                if (e_cr2_soa) {
                    const double ev = e_cr2_soa[h * G + g];
                    if (!std::isfinite(ev)) {
                        all_fin = false;
                        break;
                    }
                    e_col[h] = ev;
                }
                s_col[h] = sv;
                const double wp = (wv > 0.0) ? wv : 0.0;
                w_col[h] = wp;
                if (wp > w_max) w_max = wp;
            }
            if (!all_fin) {
                out_p_el_spa[g] = nan_v;
                out_tau[g] = nan_v;
                out_nu_bm[g] = nan_v;
                out_nu_ref[g] = nan_v;
                out_v_cr2[g] = nan_v;
                out_lambda_emp[g] = nan_v;
                out_w_adj[g] = nan_v;
                continue;
            }
            if (!(w_max > 0.0)) {
                out_p_el_spa[g] = 1.0;
                out_tau[g] = 0.0;
                out_nu_bm[g] = 1.0;
                out_nu_ref[g] = 1.0;
                out_v_cr2[g] = 0.0;
                out_lambda_emp[g] = 0.0;
                out_w_adj[g] = 0.0;
                continue;
            }

            // Exact power-of-2 scaling via frexp/ldexp: max(w_p2) in [1.0, 2.0), zero mantissa rounding,
            // zero overflow/underflow across the entire float64 range (subnormal 2e-309 to 1e308).
            int exp_w = 0;
            (void)std::frexp(w_max, &exp_w);
            const int shift_w = -(exp_w - 1);
            double w_sum_p2 = 0.0;
            for (size_t h = 0; h < H; ++h) {
                const double wp2 = std::ldexp(w_col[h], shift_w);
                w_p2[h] = wp2;
                w_sum_p2 += wp2;
            }
            size_t H_act = 0;
            double d_act_sum = 0.0;
            double w_sum_act_p2 = 0.0;
            for (size_t h = 0; h < H; ++h) {
                const double dr = w_p2[h] / w_sum_p2;
                if (dr > 1e-8) {
                    idx_act[H_act] = h;
                    d_act[H_act] = dr;
                    d_act_sum += dr;
                    w_sum_act_p2 += w_p2[h];
                    ++H_act;
                }
            }
            const double V_model = std::ldexp(1.0 / ((w_sum_act_p2 > 0.0) ? w_sum_act_p2 : w_sum_p2), shift_w);
            double d_max = 0.0;
            size_t a_ref = 0;
            if (H_act >= 2 && d_act_sum > 0.0) {
                const double inv_ds = 1.0 / d_act_sum;
                for (size_t a = 0; a < H_act; ++a) {
                    d_act[a] *= inv_ds;
                    if (d_act[a] > d_max) {
                        d_max = d_act[a];
                        a_ref = a;
                    }
                }
            }
            if (H_act < 2 || d_max >= 0.995) {
                out_p_el_spa[g] = 1.0;
                out_tau[g] = 0.0;
                out_nu_bm[g] = 1.0;
                out_nu_ref[g] = 1.0;
                out_v_cr2[g] = 0.0;
                out_lambda_emp[g] = 0.0;
                out_w_adj[g] = 0.0;
                continue;
            }

            // Active-set numerator sum (exact same active set as residuals, CR2 variance, and df)
            double theta_hat = 0.0;
            double theta_comp = 0.0;
            for (size_t a = 0; a < H_act; ++a) {
                const double sv = s_col[idx_act[a]];
                const double y = sv - theta_comp;
                const double t = theta_hat + y;
                theta_comp = (t - theta_hat) - y;
                theta_hat = t;
            }

            // Reference-shifted centred residuals using exact TwoProd (fma) on unrounded power-of-2
            // scaled weights w_p2 (exact mean-shift invariance for both equal and unequal weights).
            double ds_sum = 0.0;
            double ds_comp = 0.0;
            double ds_max = 0.0;
            if (!e_cr2_soa) {
                const size_t h_ref = idx_act[a_ref];
                const double w_ref_p2 = w_p2[h_ref];
                const double s_ref = s_col[h_ref];
                bool all_eq_w = true;
                for (size_t a = 0; a < H_act; ++a) {
                    if (w_p2[idx_act[a]] != w_ref_p2) {
                        all_eq_w = false;
                        break;
                    }
                }
                const double b_ref = all_eq_w ? 0.0 : (s_ref / w_ref_p2);
                for (size_t a = 0; a < H_act; ++a) {
                    const size_t h = idx_act[a];
                    double dsa;
                    if (all_eq_w) {
                        dsa = s_col[h] - s_ref;
                    } else {
                        const double wa = w_p2[h];
                        const double p_hi = b_ref * wa;
                        const double p_lo = std::fma(b_ref, wa, -p_hi);
                        dsa = (s_col[h] - p_hi) - p_lo;
                    }
                    ds_act[a] = dsa;
                    const double adsa = std::abs(dsa);
                    if (adsa > ds_max) ds_max = adsa;
                    const double y = dsa - ds_comp;
                    const double t = ds_sum + y;
                    ds_comp = (t - ds_sum) - y;
                    ds_sum = t;
                }
            }

            double V_cr2 = 0.0;
            double v_norm = 0.0;
            double ss_norm = 0.0;
            const double inv_ds_max = (ds_max > 0.0) ? (1.0 / ds_max) : 0.0;
            double sum_d2 = 0.0, sum_m2 = 0.0, sum_m4 = 0.0;
            for (size_t a = 0; a < H_act; ++a) {
                const size_t h = idx_act[a];
                const double dh = d_act[a];
                const double omd = std::max(1.0 - dh, 1e-6);
                const double inv_sq_omd = 1.0 / std::sqrt(omd);
                double eh;
                if (e_cr2_soa) {
                    eh = e_col[h];
                } else {
                    eh = (ds_act[a] - dh * ds_sum) * inv_sq_omd;
                    e_col[h] = eh;
                    if (ds_max > 0.0) {
                        const double en = eh * inv_ds_max;
                        const double dn = ds_act[a] * inv_ds_max;
                        v_norm += en * en;
                        ss_norm += dn * dn;
                    }
                }
                V_cr2 += eh * eh;
                const double mh = dh * inv_sq_omd;
                const double mh2 = mh * mh;
                sum_d2 += dh * dh;
                sum_m2 += mh2;
                sum_m4 += mh2 * mh2;
            }
            if (!e_cr2_soa && (ds_max == 0.0 || v_norm <= 1e-28 * ss_norm)) {
                V_cr2 = 0.0;
            }
            const double denom_bm = std::max(sum_d2 + sum_m2 * sum_m2 - sum_m4, 1e-30);
            const double nu_bm = std::max(1.0, 1.0 / denom_bm);
            const double V_ref = v_ref_in ? v_ref_in[g] : V_cr2;
            const double nu_ref_raw = nu_ref_in ? nu_ref_in[g] : nu_bm;

            out_nu_bm[g] = nu_bm;
            out_v_cr2[g] = V_cr2;

            if (!std::isfinite(V_ref) || !std::isfinite(nu_ref_raw) || nu_ref_raw <= 0.0 ||
                V_ref <= 1e-24 * V_model || theta_hat == 0.0) {
                out_p_el_spa[g] = 1.0;
                out_tau[g] = 0.0;
                out_nu_ref[g] = std::isfinite(nu_ref_raw) ? std::max(nu_ref_raw, 1.0) : 1.0;
                out_lambda_emp[g] = 0.0;
                out_w_adj[g] = 0.0;
                continue;
            }

            const double nu_g = std::max(nu_ref_raw, 1.0);
            const double tau_g = std::abs(theta_hat) / std::sqrt(V_ref);
            const double lambda_emp = clamp_d((nu_bm - 2.0) / (nu_bm + 4.0), 0.0, 1.0);

            out_tau[g] = tau_g;
            out_nu_ref[g] = nu_g;
            out_lambda_emp[g] = lambda_emp;

            const double r_tn = tau_g / std::sqrt(nu_g);
            const double w_gauss = (r_tn > 1e100)
                ? std::sqrt(nu_g * (2.0 * std::log(r_tn)))
                : std::sqrt(nu_g * std::log1p(r_tn * r_tn));

            if (lambda_emp <= 1e-12 || tau_g < 1e-7) {
                out_w_adj[g] = w_gauss;
                out_p_el_spa[g] = t_sf_two_sided_exact(tau_g, nu_g);
                continue;
            }

            // Standardized H1-free innovations u_tilde
            double ss_u = 0.0;
            if (V_cr2 > 1e-24 * V_model) {
                for (size_t a = 0; a < H_act; ++a) {
                    const size_t h = idx_act[a];
                    const double uraw = e_col[h] / std::sqrt(d_act[a] * V_cr2);
                    const double uwin = clamp_d(uraw, -c_u, c_u);
                    u_act[a] = std::abs(uwin);
                    ss_u += d_act[a] * uwin * uwin;
                }
            }
            double u_max = 1.0;
            if (ss_u > 1e-12) {
                const double inv_su = 1.0 / std::sqrt(ss_u);
                u_max = 0.0;
                for (size_t a = 0; a < H_act; ++a) {
                    u_act[a] *= inv_su;
                    if (u_act[a] > u_max) u_max = u_act[a];
                }
            } else {
                for (size_t a = 0; a < H_act; ++a) u_act[a] = 1.0;
            }
            for (size_t a = 0; a < H_act; ++a) sq_d_act[a] = std::sqrt(d_act[a]);

            // 1D safeguarded Newton-bisection for g(zeta) = K1(zeta) - tau_g * s_hat(zeta) = 0
            const double sq_lam = std::sqrt(lambda_emp);
            const double s_gauss = 1.0 / std::hypot(1.0, r_tn);
            const double zeta0 = tau_g * s_gauss;

            double zeta = zeta0;
            double lo = 0.0;
            double hi = std::numeric_limits<double>::infinity();
            double K0 = 0.0, K1 = 0.0, K2 = 1.0;
            double s_hat = s_gauss;

            for (int it = 0; it < 50; ++it) {
                eval_el_spa_cgf(zeta, lambda_emp, sq_lam, u_max, d_act.data(), sq_d_act.data(), u_act.data(), H_act, K0, K1, K2);
                const double tz = tau_g * zeta;
                const double disc = std::hypot(tz, 2.0 * nu_g);
                s_hat = (2.0 * nu_g) / (tz + disc);
                const double s_prime = -(tau_g * s_hat) / disc;
                const double ts = tau_g * s_hat;
                const double g_val = K1 - ts;
                const double g_der = K2 - tau_g * s_prime;

                if (g_val < 0.0) {
                    lo = zeta;
                } else {
                    hi = zeta;
                }
                if (std::abs(g_val) <= 1e-12 * std::max(1.0, ts)) break;
                if (std::isfinite(hi) && (hi - lo) <= 1e-13 * std::max(1.0, zeta)) break;

                double z_new = (g_der > 1e-30) ? (zeta - g_val / g_der) : (0.5 * (lo + hi));
                if (std::isfinite(hi)) {
                    if (!(z_new > lo && z_new < hi)) z_new = 0.5 * (lo + hi);
                } else {
                    if (!(z_new > lo)) z_new = std::max(2.0 * zeta, lo + 1.0);
                }
                zeta = z_new;
            }

            // Re-evaluate CGF & s_hat at final zeta
            eval_el_spa_cgf(zeta, lambda_emp, sq_lam, u_max, d_act.data(), sq_d_act.data(), u_act.data(), H_act, K0, K1, K2);
            const double tz_f = tau_g * zeta;
            const double disc_f = std::hypot(tz_f, 2.0 * nu_g);
            s_hat = (2.0 * nu_g) / (tz_f + disc_f);
            const double ts_f = tau_g * s_hat;

            const double D_emp = K2 * nu_g * (1.0 + s_hat * s_hat) + ts_f * ts_f;
            const double D_gauss = 2.0 * nu_g;
            const double R_star = std::max(0.0, zeta * ts_f - K0 + 0.5 * nu_g * (s_hat * s_hat - 1.0 - 2.0 * std::log(s_hat)));
            const double w_star = std::sqrt(2.0 * R_star);
            const double u_rel = (zeta / std::max(zeta0, 1e-300)) * std::sqrt(std::max(D_emp / D_gauss, 1e-300));

            double w_raw;
            if (w_star <= 0.10) {
                w_raw = w_star;
            } else {
                const double ratio_u = std::max((u_rel * w_gauss) / w_star, 1e-6);
                const double denom = std::max(w_star, 1.0);
                const double d2 = denom * denom;
                double log_r = std::log(ratio_u);
                const double z_r = log_r / d2;
                if (z_r > 0.25) {
                    log_r = d2 * (0.25 + 0.25 * std::tanh(4.0 * (z_r - 0.25)));
                }
                double phi = 1.0;
                if (w_star < 0.30) {
                    const double t_bl = (w_star - 0.10) / 0.20;
                    phi = t_bl * t_bl * t_bl * (10.0 + t_bl * (-15.0 + 6.0 * t_bl));
                }
                w_raw = std::max(0.0, w_star + phi * log_r / denom);
            }

            const bool capped = (use_subgaussian_cap != 0) && (w_raw >= w_gauss);
            const double w_adj = capped ? w_gauss : w_raw;
            out_w_adj[g] = w_adj;

            if (capped || (w_adj == w_gauss)) {
                out_p_el_spa[g] = t_sf_two_sided_exact(tau_g, nu_g);
            } else {
                const double eta_g = (w_adj * w_adj) / nu_g;
                const double tau_eq = (eta_g <= 700.0)
                    ? std::sqrt(nu_g * std::expm1(eta_g))
                    : (std::sqrt(nu_g) * std::exp(0.5 * std::min(eta_g, 1400.0)));
                out_p_el_spa[g] = t_sf_two_sided_exact(tau_eq, nu_g);
            }
        }
    }
    return 0;
}

// Exact O(N) prefix-sum Fine-Gray evaluator / MLE fitter for an arbitrary (N x p) design matrix X.
int quickmaffs_finegray_eval_single_f64(
    const double* X,              // [N * p]
    const double* offset,         // [N] (nullable)
    const double* beta_in,        // [p]
    const int64_t* st_s,          // [N] in {0, 1, 2}
    const int64_t* cs_of_i,       // [N] in [0, S_G)
    const int64_t* first_ev_idx,  // [M]
    const int64_t* m_of_i,        // [N] in [0, M]
    const double* d_m,            // [M]
    const double* G_ev,           // [S_G * M]
    const double* invG_i,         // [N]
    const int64_t* c_stratum_off, // [S_G + 1]
    const double* c_cnt,          // [K_tot]
    const double* n_c_risk,       // [K_tot]
    const int64_t* comp_end_idx,  // [K_tot]
    const int64_t* m_after_u,     // [K_tot]
    const int64_t* r_risk_i,      // [N]
    const int64_t* r_cens_i,      // [N]
    size_t N,
    size_t p,
    size_t M,
    size_t S_G,
    size_t K_tot,
    int fit_mle,
    int max_iter,
    double tol,
    double* out_beta,             // [p]
    double* out_loglik,           // [1]
    double* out_score,            // [p]
    double* out_hessian,          // [p * p]
    double* out_u_naive,          // [N * p] (nullable)
    double* out_psi_ipcw,         // [N * p] (nullable)
    uint8_t* out_converged        // [1] (nullable)
) {
    if (!X || !beta_in || !st_s || !cs_of_i || !first_ev_idx || !m_of_i || !d_m || !G_ev || !invG_i ||
        !c_stratum_off || !r_risk_i || !r_cens_i || !out_beta || !out_loglik || !out_score || !out_hessian) {
        return -1;
    }
    if (p == 0 || N == 0 || M == 0 || S_G == 0) return -1;
    if (K_tot > 0 && (!c_cnt || !n_c_risk || !comp_end_idx || !m_after_u)) return -1;
    if (c_stratum_off[0] != 0 || static_cast<size_t>(c_stratum_off[S_G]) != K_tot) return -1;
    for (size_t s = 0; s < S_G; ++s) {
        if (c_stratum_off[s] > c_stratum_off[s + 1]) return -1;
    }
    for (size_t i = 0; i < N; ++i) {
        if (cs_of_i[i] < 0 || static_cast<size_t>(cs_of_i[i]) >= S_G) return -1;
        if (m_of_i[i] < 0 || static_cast<size_t>(m_of_i[i]) > M) return -1;
        const size_t s = static_cast<size_t>(cs_of_i[i]);
        const int64_t ks = c_stratum_off[s + 1] - c_stratum_off[s];
        if (r_risk_i[i] < 0 || r_risk_i[i] > ks) return -1;
        if (r_cens_i[i] < -1 || r_cens_i[i] >= ks) return -1;
    }
    for (size_t m = 0; m < M; ++m) {
        if (first_ev_idx[m] < 0 || static_cast<size_t>(first_ev_idx[m]) >= N) return -1;
    }
    for (size_t rr = 0; rr < K_tot; ++rr) {
        if (comp_end_idx[rr] < 0 || static_cast<size_t>(comp_end_idx[rr]) > N) return -1;
        if (m_after_u[rr] < 0 || static_cast<size_t>(m_after_u[rr]) > M) return -1;
    }

    const size_t first0 = static_cast<size_t>(first_ev_idx[0]);
    const size_t pp = p * p;
    const size_t Mp1 = M + 1;

    // Validate finite design matrix, initial beta, offset, and KM tables before solving (C-07)
    const bool inputs_ok =
        vec_all_finite(X, N * p) &&
        vec_all_finite(beta_in, p) &&
        (!offset || vec_all_finite(offset, N)) &&
        vec_all_finite(d_m, M) &&
        vec_all_finite(G_ev, S_G * M) &&
        vec_all_finite(invG_i, N) &&
        (K_tot == 0 || (vec_all_finite(c_cnt, K_tot) && vec_all_finite(n_c_risk, K_tot)));
    if (!inputs_ok) {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        std::memcpy(out_beta, beta_in, p * sizeof(double));
        *out_loglik = qnan;
        for (size_t a = 0; a < p; ++a) out_score[a] = qnan;
        for (size_t a = 0; a < pp; ++a) out_hessian[a] = qnan;
        if (out_u_naive) {
            for (size_t i = 0; i < N * p; ++i) out_u_naive[i] = qnan;
        }
        if (out_psi_ipcw) {
            for (size_t i = 0; i < N * p; ++i) out_psi_ipcw[i] = qnan;
        }
        if (out_converged) *out_converged = 0;
        return 0;
    }

    std::vector<uint8_t> stratum_pos_g(S_G, 0);
    for (size_t s = 0; s < S_G; ++s) {
        for (size_t m = 0; m < M; ++m) {
            if (G_ev[s * M + m] > 0.0) {
                stratum_pos_g[s] = 1;
                break;
            }
        }
    }

    std::vector<double> beta(beta_in, beta_in + p);
    std::vector<double> eta(N), w(N), S0(M), xbar(M * p), score(p), Hmat(pp);
    std::vector<double> S0_at(M), S1_at(M * p), S2_at(M * pp);
    std::vector<double> c0(S_G), c1(S_G * p), c2(S_G * pp);
    std::vector<double> cur1(p), cur2(pp);
    std::vector<double> step(p), cand(p), solve_work;

    auto eval_fg = [&](const double* b_in, double& ll_out, bool& clipped_out, double& max_eta_out, bool& state_ok_out) {
        clipped_out = false;
        max_eta_out = 0.0;
        state_ok_out = true;
        double ll_ev = 0.0;
        double lp_min = std::numeric_limits<double>::infinity();
        double lp_max = -std::numeric_limits<double>::infinity();
        bool any_active = false;
        for (size_t i = 0; i < N; ++i) {
            const bool active = (i >= first0) || (st_s[i] == 2 && stratum_pos_g[static_cast<size_t>(cs_of_i[i])]);
            if (!active) {
                eta[i] = 0.0;
                continue;
            }
            double lp = offset ? offset[i] : 0.0;
            const double* xrow = X + i * p;
            for (size_t a = 0; a < p; ++a) lp += xrow[a] * b_in[a];
            if (!std::isfinite(lp)) state_ok_out = false;
            eta[i] = lp;
            if (lp < lp_min) lp_min = lp;
            if (lp > lp_max) lp_max = lp;
            any_active = true;
        }
        const double lp_mid = any_active ? (0.5 * (lp_min + lp_max)) : 0.0;
        if (!std::isfinite(lp_mid)) state_ok_out = false;
        for (size_t i = 0; i < N; ++i) {
            const bool active = (i >= first0) || (st_s[i] == 2 && stratum_pos_g[static_cast<size_t>(cs_of_i[i])]);
            if (active) {
                const double lp_c = eta[i] - lp_mid;
                const double ae = std::abs(lp_c);
                if (!std::isfinite(ae)) state_ok_out = false;
                if (ae > max_eta_out) max_eta_out = ae;
                if (ae >= 29.5) clipped_out = true;
                const double ec = clamp_d(lp_c, -30.0, 30.0);
                eta[i] = ec;
                w[i] = std::exp(ec);
                if (st_s[i] == 1) ll_ev += ec;
            } else {
                eta[i] = 0.0;
                w[i] = 0.0;
            }
        }

        // Reverse suffix sums S0_at, S1_at, S2_at
        double cur0 = 0.0;
        std::fill(cur1.begin(), cur1.end(), 0.0);
        std::fill(cur2.begin(), cur2.end(), 0.0);
        size_t i_cur = N;
        for (size_t mm = M; mm-- > 0;) {
            const size_t fidx = static_cast<size_t>(first_ev_idx[mm]);
            while (i_cur > fidx) {
                --i_cur;
                const double wv = w[i_cur];
                const double* xrow = X + i_cur * p;
                cur0 += wv;
                for (size_t a = 0; a < p; ++a) {
                    const double wxa = wv * xrow[a];
                    cur1[a] += wxa;
                    for (size_t b = a; b < p; ++b) cur2[a * p + b] += wxa * xrow[b];
                }
            }
            S0_at[mm] = cur0;
            std::memcpy(S1_at.data() + mm * p, cur1.data(), p * sizeof(double));
            std::memcpy(S2_at.data() + mm * pp, cur2.data(), pp * sizeof(double));
        }

        // Forward prefix sums over competing events
        std::fill(c0.begin(), c0.end(), 0.0);
        std::fill(c1.begin(), c1.end(), 0.0);
        std::fill(c2.begin(), c2.end(), 0.0);
        std::fill(score.begin(), score.end(), 0.0);
        std::fill(Hmat.begin(), Hmat.end(), 0.0);
        for (size_t i = 0; i < N; ++i) {
            if (st_s[i] == 1) {
                const double* xrow = X + i * p;
                for (size_t a = 0; a < p; ++a) score[a] += xrow[a];
            }
        }

        size_t i_comp = 0;
        double ll_den = 0.0;
        for (size_t m = 0; m < M; ++m) {
            const size_t fidx = static_cast<size_t>(first_ev_idx[m]);
            while (i_comp < fidx) {
                if (st_s[i_comp] == 2) {
                    const size_t s = static_cast<size_t>(cs_of_i[i_comp]);
                    const double wk = w[i_comp] * invG_i[i_comp];
                    const double* xrow = X + i_comp * p;
                    c0[s] += wk;
                    double* c1s = c1.data() + s * p;
                    double* c2s = c2.data() + s * pp;
                    for (size_t a = 0; a < p; ++a) {
                        const double wxa = wk * xrow[a];
                        c1s[a] += wxa;
                        for (size_t b = a; b < p; ++b) c2s[a * p + b] += wxa * xrow[b];
                    }
                }
                ++i_comp;
            }
            double s0m = S0_at[m];
            for (size_t s = 0; s < S_G; ++s) s0m += G_ev[s * M + m] * c0[s];
            const double s0s = std::max(s0m, 1e-300);
            S0[m] = s0s;
            const double inv_s0 = 1.0 / s0s;
            const double dm = d_m[m];
            ll_den += dm * std::log(s0s);

            const double* s1m = S1_at.data() + m * p;
            double* xbm = xbar.data() + m * p;
            for (size_t a = 0; a < p; ++a) {
                double v1 = s1m[a];
                for (size_t s = 0; s < S_G; ++s) v1 += G_ev[s * M + m] * c1[s * p + a];
                const double xba = v1 * inv_s0;
                xbm[a] = xba;
                score[a] -= dm * xba;
            }

            const double* s2m = S2_at.data() + m * pp;
            for (size_t a = 0; a < p; ++a) {
                for (size_t b = a; b < p; ++b) {
                    double v2 = s2m[a * p + b];
                    for (size_t s = 0; s < S_G; ++s) v2 += G_ev[s * M + m] * c2[s * pp + a * p + b];
                    Hmat[a * p + b] += dm * (v2 * inv_s0 - xbm[a] * xbm[b]);
                }
            }
        }
        for (size_t a = 0; a < p; ++a) {
            for (size_t b = a + 1; b < p; ++b) Hmat[b * p + a] = Hmat[a * p + b];
        }
        ll_out = ll_ev - ll_den;
        state_ok_out = state_ok_out &&
                       std::isfinite(ll_out) &&
                       std::isfinite(max_eta_out) &&
                       vec_all_finite(score.data(), p) &&
                       vec_all_finite(Hmat.data(), pp);
    };

    double ll = 0.0, max_eta = 0.0;
    bool clipped = false, state_ok = false;
    eval_fg(beta.data(), ll, clipped, max_eta, state_ok);

    bool conv = state_ok && vec_all_finite(beta.data(), p);
    if (fit_mle != 0) {
        conv = false;
        for (int it = 0; it < max_iter; ++it) {
            if (!state_ok || !vec_all_finite(beta.data(), p)) {
                conv = false;
                break;
            }
            double gmax = 0.0;
            for (size_t a = 0; a < p; ++a) gmax = std::max(gmax, std::abs(score[a]));
            if (gmax < tol && !clipped) {
                conv = true;
                break;
            }
            double hd_max = 1.0;
            for (size_t a = 0; a < p; ++a) hd_max = std::max(hd_max, Hmat[a * p + a]);
            const double ridge = std::max(1e-11 * hd_max, 1e-13);
            if (!solve_sym_spd_or_lu(Hmat.data(), score.data(), p, ridge, step.data(), solve_work) ||
                !vec_all_finite(step.data(), p)) {
                break;
            }
            double max_lp = 0.0;
            bool dlp_ok = true;
            for (size_t i = 0; i < N; ++i) {
                if ((i < first0) && !(st_s[i] == 2 && stratum_pos_g[static_cast<size_t>(cs_of_i[i])])) continue;
                const double* xrow = X + i * p;
                double dlp = 0.0;
                for (size_t a = 0; a < p; ++a) dlp += xrow[a] * step[a];
                if (!std::isfinite(dlp)) {
                    dlp_ok = false;
                    break;
                }
                max_lp = std::max(max_lp, std::abs(dlp));
            }
            if (!dlp_ok) break;
            if (max_lp > 2.5) {
                const double sc = 2.5 / max_lp;
                for (size_t a = 0; a < p; ++a) step[a] *= sc;
            }
            double alpha_ls = 1.0;
            bool accepted = false;
            for (int ls = 0; ls < 25; ++ls) {
                for (size_t a = 0; a < p; ++a) cand[a] = beta[a] + alpha_ls * step[a];
                double ll_c = 0.0, me_c = 0.0;
                bool cl_c = false, ok_c = false;
                eval_fg(cand.data(), ll_c, cl_c, me_c, ok_c);
                if (ok_c && vec_all_finite(cand.data(), p) &&
                    ll_c >= ll - 1e-11 * std::max(1.0, std::abs(ll))) {
                    beta.swap(cand);
                    ll = ll_c;
                    clipped = cl_c;
                    max_eta = me_c;
                    state_ok = ok_c;
                    accepted = true;
                    break;
                }
                alpha_ls *= 0.5;
            }
            if (!accepted) {
                eval_fg(beta.data(), ll, clipped, max_eta, state_ok);
                break;
            }
            double smax = 0.0, g_after = 0.0;
            for (size_t a = 0; a < p; ++a) {
                smax = std::max(smax, std::abs(alpha_ls * step[a]));
                g_after = std::max(g_after, std::abs(score[a]));
            }
            if (state_ok && (g_after < tol || (smax < tol && g_after < 1e-5)) && !clipped) {
                conv = true;
                break;
            }
        }
        const bool fin_ok = state_ok &&
                            std::isfinite(ll) &&
                            std::isfinite(max_eta) &&
                            vec_all_finite(beta.data(), p) &&
                            vec_all_finite(score.data(), p) &&
                            vec_all_finite(Hmat.data(), pp);
        double g_fin = 0.0;
        if (fin_ok) {
            for (size_t a = 0; a < p; ++a) g_fin = std::max(g_fin, std::abs(score[a]));
        }
        if (!fin_ok || clipped || max_eta >= 18.0 || g_fin > 1e-4) conv = false;
    }

    std::memcpy(out_beta, beta.data(), p * sizeof(double));
    *out_loglik = ll;
    std::memcpy(out_score, score.data(), p * sizeof(double));
    std::memcpy(out_hessian, Hmat.data(), pp * sizeof(double));
    if (out_converged) *out_converged = conv ? 1 : 0;

    if (out_u_naive || out_psi_ipcw) {
        std::vector<double> dH0(M), H0_pad(Mp1, 0.0), A0_pad(Mp1 * p, 0.0);
        for (size_t m = 0; m < M; ++m) {
            const double dh = d_m[m] / S0[m];
            dH0[m] = dh;
            H0_pad[m + 1] = H0_pad[m] + dh;
            const double* xbm = xbar.data() + m * p;
            const double* prev = A0_pad.data() + m * p;
            double* nxt = A0_pad.data() + (m + 1) * p;
            for (size_t a = 0; a < p; ++a) nxt[a] = prev[a] + dh * xbm[a];
        }
        std::vector<double> H_G(S_G * Mp1, 0.0), A_G(S_G * Mp1 * p, 0.0);
        for (size_t s = 0; s < S_G; ++s) {
            double* hgs = H_G.data() + s * Mp1;
            for (size_t mm = M; mm-- > 0;) {
                const double gdh = G_ev[s * M + mm] * dH0[mm];
                hgs[mm] = hgs[mm + 1] + gdh;
                const double* xbm = xbar.data() + mm * p;
                const double* nxt = A_G.data() + (s * Mp1 + mm + 1) * p;
                double* cur = A_G.data() + (s * Mp1 + mm) * p;
                for (size_t a = 0; a < p; ++a) cur[a] = nxt[a] + gdh * xbm[a];
            }
        }
        if (out_u_naive) {
            for (size_t i = 0; i < N; ++i) {
                const size_t mi = static_cast<size_t>(m_of_i[i]);
                const size_t s = static_cast<size_t>(cs_of_i[i]);
                const double wv = w[i];
                const double ig = (st_s[i] == 2) ? invG_i[i] : 0.0;
                const double lam_i = wv * (H0_pad[mi] + ig * H_G[s * Mp1 + mi]);
                const double ds = (st_s[i] == 1) ? 1.0 : 0.0;
                const double m0 = ds - lam_i;
                const double* xrow = X + i * p;
                const double* a0 = A0_pad.data() + mi * p;
                const double* ag = A_G.data() + (s * Mp1 + mi) * p;
                const double* xbi = (st_s[i] == 1 && mi > 0) ? (xbar.data() + (mi - 1) * p) : nullptr;
                double* urow = out_u_naive + i * p;
                for (size_t a = 0; a < p; ++a) {
                    urow[a] = xrow[a] * m0 - (xbi ? xbi[a] : 0.0) + wv * (a0[a] + ig * ag[a]);
                }
            }
        }
        if (out_psi_ipcw) {
            std::memset(out_psi_ipcw, 0, N * p * sizeof(double));
            FgStratumIndex sidx;
            fg_build_stratum_index(N, S_G, st_s, cs_of_i, c_stratum_off, sidx);
            if (K_tot > 0 && !sidx.comp_list.empty()) {
                std::vector<double> V_c(K_tot * p, 0.0), P_c(sidx.p_tot * p, 0.0), acc1(p);
                for (size_t s = 0; s < S_G; ++s) {
                    const size_t c0_s = static_cast<size_t>(c_stratum_off[s]);
                    const size_t c1_s = static_cast<size_t>(c_stratum_off[s + 1]);
                    const size_t po = sidx.p_off[s];
                    size_t ptr = sidx.comp_off[s];
                    const size_t ptr_end = sidx.comp_off[s + 1];
                    double acc0 = 0.0;
                    std::fill(acc1.begin(), acc1.end(), 0.0);
                    const double* hgs = H_G.data() + s * Mp1;
                    for (size_t rr = c0_s; rr < c1_s; ++rr) {
                        const int64_t ilim = comp_end_idx[rr];
                        while (ptr < ptr_end && sidx.comp_list[ptr] < ilim) {
                            const size_t k = static_cast<size_t>(sidx.comp_list[ptr]);
                            const double wk = w[k] * invG_i[k];
                            acc0 += wk;
                            const double* xrow = X + k * p;
                            for (size_t a = 0; a < p; ++a) acc1[a] += wk * xrow[a];
                            ++ptr;
                        }
                        const size_t ma = static_cast<size_t>(m_after_u[rr]);
                        const double hg_ma = hgs[ma];
                        const double* ag_ma = A_G.data() + (s * Mp1 + ma) * p;
                        const double nc = std::max(n_c_risk[rr], 1.0);
                        const double dc = c_cnt[rr];
                        const double rem = nc - dc;
                        const double inv_rem = (rem > 0.0) ? (1.0 / rem) : 0.0;
                        const double dh_c = dc / nc;
                        const size_t loc = rr - c0_s;
                        double* vrow = V_c.data() + rr * p;
                        const double* prev = P_c.data() + (po + loc) * p;
                        double* nxt = P_c.data() + (po + loc + 1) * p;
                        for (size_t a = 0; a < p; ++a) {
                            const double vr = (acc1[a] * hg_ma - acc0 * ag_ma[a]) * inv_rem;
                            vrow[a] = vr;
                            nxt[a] = prev[a] + vr * dh_c;
                        }
                    }
                }
                for (size_t i = 0; i < N; ++i) {
                    const size_t s = static_cast<size_t>(cs_of_i[i]);
                    const size_t rr = static_cast<size_t>(r_risk_i[i]);
                    const double* prow = P_c.data() + (sidx.p_off[s] + rr) * p;
                    double* out_row = out_psi_ipcw + i * p;
                    if (st_s[i] == 0 && r_cens_i[i] >= 0) {
                        const double* vrow = V_c.data() + (static_cast<size_t>(c_stratum_off[s]) + static_cast<size_t>(r_cens_i[i])) * p;
                        for (size_t a = 0; a < p; ++a) out_row[a] = vrow[a] - prow[a];
                    } else {
                        for (size_t a = 0; a < p; ++a) out_row[a] = -prow[a];
                    }
                }
            }
        }
    }
    return 0;
}

// Bare-metal C++17 OpenMP batch Fine-Gray + Mundlak + Laplace Hospital-Frailty + IPCW + CR2 engine.
int quickmaffs_finegray_frailty_batch_f64(
    const double* X_w,              // [B * N]
    const double* M_B,              // [B * H]
    const uint8_t* has_var_b,       // [B]
    const int64_t* h_s,             // [N]
    const int64_t* st_s,            // [N] in {0, 1, 2}
    const int64_t* cs_of_i,         // [N] in [0, S_G)
    const double* Q_z,              // [N * r_cov] (nullable when r_cov == 0)
    const int64_t* first_ev_idx,    // [M]
    const int64_t* m_of_i,          // [N] in [0, M]
    const double* d_m,              // [M]
    const double* G_ev,             // [S_G * M]
    const double* invG_i,           // [N]
    const int64_t* c_stratum_off,   // [S_G + 1]
    const double* c_cnt,            // [K_tot]
    const double* n_c_risk,         // [K_tot]
    const int64_t* comp_end_idx,    // [K_tot]
    const int64_t* m_after_u,       // [K_tot]
    const int64_t* r_risk_i,        // [N]
    const int64_t* r_cens_i,        // [N]
    const double* gamma_null,       // [r_cov]
    const double* u_null,           // [H]
    double tau2_hat,
    double ll_fg_null,
    const double* w_null,           // [N]
    const double* S0_null,          // [M]
    const double* dH0_null,         // [M]
    const double* H_G_null,         // [S_G * (M + 1)]
    const double* Lam0_null,        // [N]
    const double* M0_null,          // [N]
    const double* D_z0_null,        // [N * r_cov]
    const double* I_uu_null,        // [H * H]
    const double* M_hosp0,          // [H]
    const double* K_base_pinv,      // [dim0 * dim0]
    const double* C_base_from_m,    // [dim0 * H]
    const double* Kinv_C,           // [dim0 * H]
    const double* U_hosp_base_naive,// [H * dim0]
    const double* Psi_hosp_base,    // [H * dim0]
    const double* Ubase_Kinv_naive, // [H * dim0]
    const double* Psibase_Kinv,     // [H * dim0]
    const double* U_hosp_u_naive,   // [H * H]
    const double* Psi_hosp_u,       // [H * H]
    const double* C0_le_u_null,     // [K_tot]
    size_t B,
    size_t N,
    size_t M,
    size_t H,
    size_t S_G,
    size_t K_tot,
    size_t r_cov,
    size_t dim0,
    int use_u,
    int polish_mode,                // 0=none, 1=adaptive Stage A/B, 2=full MLE all testable
    int max_iter_a,
    int max_iter_b,
    size_t n_threads,
    uint8_t* out_ok,                // [B]
    double* out_U_prof,             // [B]
    double* out_I_prof,             // [B]
    double* out_beta_w,             // [B]
    double* out_V_cr2,              // [B]
    double* out_V_model,            // [B]
    double* out_df_marg,            // [B]
    double* out_loglik,             // [B]
    double* out_e_h,                // [B * H]
    double* out_orth_h,             // [B * H]
    double* out_prec_h,             // [B * H]
    double* out_u_hosp_naive,       // [B * H] (nullable)
    double* out_psi_hosp_ipcw,      // [B * H] (nullable)
    uint8_t* out_polished_null,     // [B]
    uint8_t* out_polished_full      // [B]
) {
    if (B == 0) return 0;
    if (!X_w || !M_B || !has_var_b || !h_s || !st_s || !cs_of_i || !first_ev_idx || !m_of_i || !d_m ||
        !G_ev || !invG_i || !c_stratum_off || !r_risk_i || !r_cens_i || !u_null || !w_null || !S0_null ||
        !dH0_null || !H_G_null || !Lam0_null || !M0_null || !I_uu_null || !M_hosp0 ||
        !U_hosp_u_naive || !Psi_hosp_u || !out_ok || !out_U_prof || !out_I_prof || !out_beta_w ||
        !out_V_cr2 || !out_V_model || !out_df_marg || !out_loglik || !out_e_h || !out_orth_h || !out_prec_h ||
        !out_polished_null || !out_polished_full) {
        return -1;
    }
    if (N == 0 || M == 0 || H < 2 || (S_G != 1 && S_G != H)) return -1;
    if (dim0 != r_cov + (use_u ? H : 0)) return -1;
    if (r_cov > 0 && (!Q_z || !gamma_null || !D_z0_null)) return -1;
    if (dim0 > 0 && (!K_base_pinv || !C_base_from_m || !Kinv_C || !U_hosp_base_naive ||
                     !Psi_hosp_base || !Ubase_Kinv_naive || !Psibase_Kinv)) {
        return -1;
    }
    if (K_tot > 0 && (!c_cnt || !n_c_risk || !comp_end_idx || !m_after_u || !C0_le_u_null)) return -1;
    if (c_stratum_off[0] != 0 || static_cast<size_t>(c_stratum_off[S_G]) != K_tot) return -1;
    for (size_t s = 0; s < S_G; ++s) {
        if (c_stratum_off[s] > c_stratum_off[s + 1]) return -1;
    }
    for (size_t i = 0; i < N; ++i) {
        if (h_s[i] < 0 || static_cast<size_t>(h_s[i]) >= H) return -1;
        const int64_t expected_cs = (S_G == 1) ? 0 : h_s[i];
        if (cs_of_i[i] != expected_cs) return -1;
        if (m_of_i[i] < 0 || static_cast<size_t>(m_of_i[i]) > M) return -1;
        const size_t s = static_cast<size_t>(cs_of_i[i]);
        const int64_t ks = c_stratum_off[s + 1] - c_stratum_off[s];
        if (r_risk_i[i] < 0 || r_risk_i[i] > ks) return -1;
        if (r_cens_i[i] < -1 || r_cens_i[i] >= ks) return -1;
    }
    for (size_t m = 0; m < M; ++m) {
        if (first_ev_idx[m] < 0 || static_cast<size_t>(first_ev_idx[m]) >= N) return -1;
    }
    for (size_t rr = 0; rr < K_tot; ++rr) {
        if (comp_end_idx[rr] < 0 || static_cast<size_t>(comp_end_idx[rr]) > N) return -1;
        if (m_after_u[rr] < 0 || static_cast<size_t>(m_after_u[rr]) > M) return -1;
    }

    FgStratumIndex sidx;
    fg_build_stratum_index(N, S_G, st_s, cs_of_i, c_stratum_off, sidx);

    const int isa = detect_runtime_isa();
    [[maybe_unused]] const int eff_threads = resolve_threads(n_threads);
    const size_t Mp1 = M + 1;
    const double tol_b = (polish_mode == 2) ? 1e-11 : 1e-8;

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
#endif
    {
        FgWork wk;
        std::vector<double> gam_ws(r_cov), u_ws(H);

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 8)
#endif
        for (size_t g = 0; g < B; ++g) {
            out_polished_null[g] = 0;
            out_polished_full[g] = 0;
            out_loglik[g] = ll_fg_null;

            if (!has_var_b[g]) {
                out_ok[g] = 0;
                out_U_prof[g] = 0.0;
                out_I_prof[g] = 0.0;
                out_beta_w[g] = 0.0;
                out_V_cr2[g] = 1e12;
                out_V_model[g] = 1e12;
                out_df_marg[g] = 1.0;
                std::memset(out_e_h + g * H, 0, H * sizeof(double));
                std::memset(out_orth_h + g * H, 0, H * sizeof(double));
                std::memset(out_prec_h + g * H, 0, H * sizeof(double));
                if (out_u_hosp_naive) std::memset(out_u_hosp_naive + g * H, 0, H * sizeof(double));
                if (out_psi_hosp_ipcw) std::memset(out_psi_hosp_ipcw + g * H, 0, H * sizeof(double));
                continue;
            }

            const double* xw = X_w + g * N;
            const double* mb = M_B + g * H;

            // --- Stage 0: Exact O(N + H^2) Fine-Gray Fubini + IPCW + CR2 ---
            wk.S1_x_at.resize(M);
            double cur_s1 = 0.0;
            size_t i_cur = N;
            for (size_t mm = M; mm-- > 0;) {
                const size_t fidx = static_cast<size_t>(first_ev_idx[mm]);
                while (i_cur > fidx) {
                    --i_cur;
                    cur_s1 += xw[i_cur] * w_null[i_cur];
                }
                wk.S1_x_at[mm] = cur_s1;
            }
            wk.c1_x.assign(S_G, 0.0);
            wk.xbar.resize(M);
            wk.xbar_pad.resize(Mp1);
            wk.xbar_pad[0] = 0.0;
            wk.A0_pad.resize(Mp1);
            wk.B0_pad.resize(Mp1);
            wk.A0_pad[0] = 0.0;
            wk.B0_pad[0] = 0.0;
            size_t i_comp = 0;
            double sum_dm_xb2 = 0.0;
            for (size_t m = 0; m < M; ++m) {
                const size_t fidx = static_cast<size_t>(first_ev_idx[m]);
                while (i_comp < fidx) {
                    if (st_s[i_comp] == 2) {
                        wk.c1_x[static_cast<size_t>(cs_of_i[i_comp])] += xw[i_comp] * w_null[i_comp] * invG_i[i_comp];
                    }
                    ++i_comp;
                }
                double s1m = wk.S1_x_at[m];
                for (size_t s = 0; s < S_G; ++s) s1m += G_ev[s * M + m] * wk.c1_x[s];
                const double xb = s1m / S0_null[m];
                wk.xbar[m] = xb;
                wk.xbar_pad[m + 1] = xb;
                const double dh = dH0_null[m];
                wk.A0_pad[m + 1] = wk.A0_pad[m] + xb * dh;
                wk.B0_pad[m + 1] = wk.B0_pad[m] + xb * xb * dh;
                sum_dm_xb2 += d_m[m] * xb * xb;
            }
            wk.A_G.assign(S_G * Mp1, 0.0);
            wk.B_G.assign(S_G * Mp1, 0.0);
            for (size_t s = 0; s < S_G; ++s) {
                double* ag_s = wk.A_G.data() + s * Mp1;
                double* bg_s = wk.B_G.data() + s * Mp1;
                for (size_t mm = M; mm-- > 0;) {
                    const double gdh = G_ev[s * M + mm] * dH0_null[mm];
                    const double xb = wk.xbar[mm];
                    ag_s[mm] = ag_s[mm + 1] + gdh * xb;
                    bg_s[mm] = bg_s[mm + 1] + gdh * xb * xb;
                }
            }

            double U_w0 = 0.0, I_ww = 0.0;
            wk.I_wu.assign(H, 0.0);
            wk.U_h_w_naive.assign(H, 0.0);
            wk.H_h_ww.assign(H, 0.0);
            wk.I_w0.assign(dim0, 0.0);
            for (size_t i = 0; i < N; ++i) {
                const size_t h = static_cast<size_t>(h_s[i]);
                const size_t mi = static_cast<size_t>(m_of_i[i]);
                const size_t s = static_cast<size_t>(cs_of_i[i]);
                const double x = xw[i], x2 = x * x, wv = w_null[i];
                const double ig = (st_s[i] == 2) ? invG_i[i] : 0.0;
                const double l0 = Lam0_null[i], m0 = M0_null[i];
                const double A_i = wv * (wk.A0_pad[mi] + ig * wk.A_G[s * Mp1 + mi]);
                const double B_i = wv * (wk.B0_pad[mi] + ig * wk.B_G[s * Mp1 + mi]);
                const double ds = (st_s[i] == 1) ? 1.0 : 0.0;

                U_w0 += x * m0;
                I_ww += l0 * x2;
                wk.I_wu[h] += l0 * x - A_i;
                wk.U_h_w_naive[h] += x * m0 - ds * wk.xbar_pad[mi] + A_i;
                wk.H_h_ww[h] += l0 * x2 - 2.0 * x * A_i + B_i;
                if (r_cov > 0) {
                    const double* dz = D_z0_null + i * r_cov;
                    for (size_t j = 0; j < r_cov; ++j) wk.I_w0[j] += x * dz[j];
                }
            }
            I_ww -= sum_dm_xb2;

            wk.psi_h_w.resize(H);
            fg_accum_hosp_ipcw_scalar_pre_c0(
                N, M, H, S_G, K_tot, xw, w_null, invG_i,
                h_s, st_s, cs_of_i, c_stratum_off, c_cnt, n_c_risk, comp_end_idx, m_after_u,
                r_risk_i, r_cens_i, H_G_null, wk.A_G.data(), C0_le_u_null, sidx,
                wk.v_ipcw, wk.p_ipcw, wk.psi_h_w.data()
            );

            double I_wb = 0.0, U_b0 = 0.0, I_bb = 0.0;
            for (size_t h = 0; h < H; ++h) {
                const double mh = mb[h];
                I_wb += wk.I_wu[h] * mh;
                U_b0 += M_hosp0[h] * mh;
                double iuu_mh = 0.0;
                const double* iuu_row = I_uu_null + h * H;
                for (size_t hp = 0; hp < H; ++hp) iuu_mh += iuu_row[hp] * mb[hp];
                I_bb += mh * iuu_mh;
            }

            wk.c_b.resize(dim0);
            wk.q_b.resize(dim0);
            wk.I_w0_Kinv.resize(dim0);
            wk.U_h_prof_naive.resize(H);
            wk.Psi_h_prof.resize(H);
            wk.U_h_prof.resize(H);

            double U_prof = 0.0, I_prof = 0.0;
            bool has_b = false;
            double inv_s_b = 0.0;
            if (dim0 > 0) {
                if (use_u) {
                    for (size_t h = 0; h < H; ++h) wk.I_w0[r_cov + h] = wk.I_wu[h];
                }
                double cb_qb = 0.0;
                for (size_t j = 0; j < dim0; ++j) {
                    double cv = 0.0, qv = 0.0;
                    const double* c_row = C_base_from_m + j * H;
                    const double* k_row = Kinv_C + j * H;
                    for (size_t h = 0; h < H; ++h) {
                        cv += c_row[h] * mb[h];
                        qv += k_row[h] * mb[h];
                    }
                    wk.c_b[j] = cv;
                    wk.q_b[j] = qv;
                    cb_qb += cv * qv;
                }
                const double s_b = I_bb - cb_qb;
                has_b = (s_b > 1e-10 * std::max(I_bb, 1.0));
                inv_s_b = has_b ? (1.0 / s_b) : 0.0;

                double dot_q = 0.0;
                for (size_t j = 0; j < dim0; ++j) dot_q += wk.I_w0[j] * wk.q_b[j];
                const double Delta_wb = I_wb - dot_q;

                double quad = 0.0;
                for (size_t k = 0; k < dim0; ++k) {
                    double sv = 0.0;
                    const double* kcol = K_base_pinv + k * dim0;
                    for (size_t j = 0; j < dim0; ++j) sv += wk.I_w0[j] * kcol[j];
                    wk.I_w0_Kinv[k] = sv;
                    quad += sv * wk.I_w0[k];
                }
                U_prof = U_w0 - (inv_s_b * U_b0) * Delta_wb;
                I_prof = I_ww - quad - inv_s_b * Delta_wb * Delta_wb;

                for (size_t h = 0; h < H; ++h) {
                    const double* un_h = U_hosp_u_naive + h * H;
                    const double* pn_h = Psi_hosp_u + h * H;
                    double uhb_n = 0.0, uhb_p = 0.0;
                    for (size_t hp = 0; hp < H; ++hp) {
                        uhb_n += un_h[hp] * mb[hp];
                        uhb_p += pn_h[hp] * mb[hp];
                    }
                    const double* ub_n = U_hosp_base_naive + h * dim0;
                    const double* ub_p = Psi_hosp_base + h * dim0;
                    double qb_n = 0.0, qb_p = 0.0;
                    for (size_t j = 0; j < dim0; ++j) {
                        qb_n += wk.q_b[j] * ub_n[j];
                        qb_p += wk.q_b[j] * ub_p[j];
                    }
                    const double rhb_n = uhb_n - qb_n;
                    const double rhb_p = uhb_p - qb_p;
                    const double* ubk_n = Ubase_Kinv_naive + h * dim0;
                    const double* ubk_p = Psibase_Kinv + h * dim0;
                    double bsub_n = 0.0, bsub_p = 0.0;
                    for (size_t j = 0; j < dim0; ++j) {
                        bsub_n += wk.I_w0[j] * ubk_n[j];
                        bsub_p += wk.I_w0[j] * ubk_p[j];
                    }
                    wk.U_h_prof_naive[h] = wk.U_h_w_naive[h] - bsub_n - (inv_s_b * rhb_n) * Delta_wb;
                    wk.Psi_h_prof[h] = wk.psi_h_w[h] - bsub_p - (inv_s_b * rhb_p) * Delta_wb;
                    wk.U_h_prof[h] = wk.U_h_prof_naive[h] + wk.Psi_h_prof[h];
                }
            } else {
                const double s_b = I_bb;
                has_b = (s_b > 1e-10 * std::max(I_bb, 1.0));
                inv_s_b = has_b ? (1.0 / s_b) : 0.0;
                U_prof = U_w0 - (inv_s_b * U_b0) * I_wb;
                I_prof = I_ww - inv_s_b * I_wb * I_wb;
                for (size_t h = 0; h < H; ++h) {
                    const double* un_h = U_hosp_u_naive + h * H;
                    const double* pn_h = Psi_hosp_u + h * H;
                    double uhb_n = 0.0, uhb_p = 0.0;
                    for (size_t hp = 0; hp < H; ++hp) {
                        uhb_n += un_h[hp] * mb[hp];
                        uhb_p += pn_h[hp] * mb[hp];
                    }
                    wk.U_h_prof_naive[h] = wk.U_h_w_naive[h] - (inv_s_b * uhb_n) * I_wb;
                    wk.Psi_h_prof[h] = wk.psi_h_w[h] - (inv_s_b * uhb_p) * I_wb;
                    wk.U_h_prof[h] = wk.U_h_prof_naive[h] + wk.Psi_h_prof[h];
                }
            }

            const bool rank_ok = (I_prof > 1e-8);
            double bw = rank_ok ? (U_prof / I_prof) : 0.0;
            double v_cr2 = 1e12, v_mod = 1e12, eta_tmp = 1.0, df_m = 1.0;
            bool ok = cr2_q_and_marginal_single(
                1, H, wk.U_h_prof.data(), wk.H_h_ww.data(), &I_ww, &I_prof, &bw,
                rank_ok, false, &v_cr2, &v_mod, eta_tmp, &df_m,
                out_e_h + g * H, out_orth_h + g * H, out_prec_h + g * H, wk.cr2_sc
            );
            double ll_g = ll_fg_null;
            if (out_u_hosp_naive) std::memcpy(out_u_hosp_naive + g * H, wk.U_h_prof_naive.data(), H * sizeof(double));
            if (out_psi_hosp_ipcw) std::memcpy(out_psi_hosp_ipcw + g * H, wk.Psi_h_prof.data(), H * sizeof(double));

            // --- Optional Stage A & Stage B Exact O(N) Fine-Gray Newton Polish ---
            double bb_cached = 0.0;
            if (r_cov > 0) std::memcpy(gam_ws.data(), gamma_null, r_cov * sizeof(double));
            std::memcpy(u_ws.data(), u_null, H * sizeof(double));

            if (polish_mode == 1 && ok && has_b) {
                const double z_b = std::abs(U_b0) / std::sqrt(std::max(I_bb, 1e-12));
                if (z_b > 1.5) {
                    const double bb0 = clamp_d(inv_s_b * U_b0, -2.0, 2.0);
                    if (dim0 > 0) {
                        for (size_t j = 0; j < r_cov; ++j) gam_ws[j] -= bb0 * wk.q_b[j];
                        if (use_u) {
                            for (size_t h = 0; h < H; ++h) u_ws[h] -= bb0 * wk.q_b[r_cov + h];
                        }
                    }
                    double up_a = 0.0, ip_a = 0.0, bw_a = 0.0, bb_a = 0.0, vc_a = 0.0, vm_a = 0.0, df_a = 1.0, ll_a = ll_fg_null;
                    std::vector<double> eh_a(H), oh_a(H), ph_a(H), un_a(H), ps_a(H);
                    std::vector<double> gm_a(r_cov), u_a(H);
                    const bool ok_a = finegray_stage_a_single(
                        isa, N, M, H, S_G, K_tot, r_cov,
                        xw, mb, Q_z, h_s, st_s, cs_of_i, d_m, first_ev_idx, m_of_i,
                        G_ev, invG_i, c_stratum_off, c_cnt, n_c_risk, comp_end_idx, m_after_u,
                        r_risk_i, r_cens_i, sidx, tau2_hat, bb0,
                        r_cov > 0 ? gam_ws.data() : nullptr, u_ws.data(), max_iter_a,
                        up_a, ip_a, bw_a, bb_a, r_cov > 0 ? gm_a.data() : nullptr, u_a.data(),
                        vc_a, vm_a, df_a, ll_a, eh_a.data(), oh_a.data(), ph_a.data(),
                        out_u_hosp_naive ? un_a.data() : nullptr,
                        out_psi_hosp_ipcw ? ps_a.data() : nullptr, wk
                    );
                    if (ok_a) {
                        out_polished_null[g] = 1;
                        U_prof = up_a;
                        I_prof = ip_a;
                        bw = bw_a;
                        v_cr2 = vc_a;
                        v_mod = vm_a;
                        df_m = df_a;
                        ll_g = ll_a;
                        bb_cached = bb_a;
                        if (r_cov > 0) gam_ws.swap(gm_a);
                        u_ws.swap(u_a);
                        std::memcpy(out_e_h + g * H, eh_a.data(), H * sizeof(double));
                        std::memcpy(out_orth_h + g * H, oh_a.data(), H * sizeof(double));
                        std::memcpy(out_prec_h + g * H, ph_a.data(), H * sizeof(double));
                        if (out_u_hosp_naive) std::memcpy(out_u_hosp_naive + g * H, un_a.data(), H * sizeof(double));
                        if (out_psi_hosp_ipcw) std::memcpy(out_psi_hosp_ipcw + g * H, ps_a.data(), H * sizeof(double));
                    } else {
                        if (r_cov > 0) std::memcpy(gam_ws.data(), gamma_null, r_cov * sizeof(double));
                        std::memcpy(u_ws.data(), u_null, H * sizeof(double));
                    }
                }
            }

            const bool run_stage_b = (polish_mode == 2 && ok) || (polish_mode == 1 && ok && std::abs(bw) > 0.35);
            if (run_stage_b) {
                double up_b = 0.0, ip_b = 0.0, bw_b = 0.0, vc_b = 0.0, vm_b = 0.0, df_b = 1.0, ll_b = ll_g;
                std::vector<double> eh_b(H), oh_b(H), ph_b(H), un_b(H), ps_b(H);
                const bool ok_b = finegray_stage_b_single(
                    isa, N, M, H, S_G, K_tot, r_cov,
                    xw, mb, has_b, Q_z, h_s, st_s, cs_of_i, d_m, first_ev_idx, m_of_i,
                    G_ev, invG_i, c_stratum_off, c_cnt, n_c_risk, comp_end_idx, m_after_u,
                    r_risk_i, r_cens_i, sidx, tau2_hat,
                    bw, bb_cached, r_cov > 0 ? gam_ws.data() : nullptr, u_ws.data(),
                    max_iter_b, tol_b,
                    up_b, ip_b, bw_b, vc_b, vm_b, df_b, ll_b,
                    eh_b.data(), oh_b.data(), ph_b.data(),
                    out_u_hosp_naive ? un_b.data() : nullptr,
                    out_psi_hosp_ipcw ? ps_b.data() : nullptr, wk
                );
                if (ok_b) {
                    out_polished_full[g] = 1;
                    U_prof = up_b;
                    I_prof = ip_b;
                    bw = bw_b;
                    v_cr2 = vc_b;
                    v_mod = vm_b;
                    df_m = df_b;
                    ll_g = ll_b;
                    std::memcpy(out_e_h + g * H, eh_b.data(), H * sizeof(double));
                    std::memcpy(out_orth_h + g * H, oh_b.data(), H * sizeof(double));
                    std::memcpy(out_prec_h + g * H, ph_b.data(), H * sizeof(double));
                    if (out_u_hosp_naive) std::memcpy(out_u_hosp_naive + g * H, un_b.data(), H * sizeof(double));
                    if (out_psi_hosp_ipcw) std::memcpy(out_psi_hosp_ipcw + g * H, ps_b.data(), H * sizeof(double));
                }
            }

            out_ok[g] = ok ? 1 : 0;
            out_U_prof[g] = U_prof;
            out_I_prof[g] = I_prof;
            out_beta_w[g] = bw;
            out_V_cr2[g] = v_cr2;
            out_V_model[g] = v_mod;
            out_df_marg[g] = df_m;
            out_loglik[g] = ll_g;
        }
    }
    return 0;
}

}  // extern "C"
