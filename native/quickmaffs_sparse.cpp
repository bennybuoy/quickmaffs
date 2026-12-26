// Zero-dependency C++17 OpenMP Sparse CSR Single-Cell & Pseudobulk CR2 Engine for quickmaffs.
// Exact algorithmic parity with native/quickmaffs_core.cpp (OLS + 3-step unclipped NB warm-start,
// 4-phase 0.5-damped IRLS, exact cancellation-free NB Huber moments + closed-form j2==0 low-mu
// branch + direct exact small-k (lo<=0, k2<=12) NB PMF recurrence + L1-friendly LUT, sum-then-clamp MoM + safeguarded per-observation log-phi solver,
// full (F+K)x(F+K) Schur-complement Stefanski-Boos with EB attenuation, Pustejovsky-Tipton /
// Bell-McCaffrey trace-ratio CR2 df_eff, independent-donor contrast replication guard, and
// exact Smyth (2004) digamma/trigamma EB moderation) with ZERO dense G x N allocation.
//
// Build (portable x86-64 baseline with runtime IFUNC/FMV dispatch to AVX2/AVX-512):
//   g++ -O3 -march=x86-64 -mtune=generic -fopenmp -shared -fPIC -std=c++17 -Wall -Wextra -Werror native/quickmaffs_sparse.cpp -o native/libquickmaffs_sparse.so.tmp && mv -f native/libquickmaffs_sparse.so.tmp native/libquickmaffs_sparse.so

#include "quickmaffs_copies.hpp"
#include "quickmaffs_design.hpp"
#include <optional>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <tuple>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(QUICKMAFFS_DISABLE_RUNTIME_ISA)
#include <immintrin.h>
#define QUICKMAFFS_HAS_RUNTIME_ISA 1
#define QUICKMAFFS_HAS_AVX512_INTRINSICS 1
#if defined(__clang__)
#if defined(__ELF__) && defined(__has_attribute) && __has_attribute(target_clones)
#define QUICKMAFFS_TARGET_CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define QUICKMAFFS_TARGET_CLONES
#endif
#elif defined(__ELF__) && __GNUC__ >= 11
#define QUICKMAFFS_TARGET_CLONES __attribute__((target_clones("arch=x86-64-v4,arch=x86-64-v3,default")))
#elif defined(__ELF__)
#define QUICKMAFFS_TARGET_CLONES __attribute__((target_clones("avx512f,avx2,default")))
#else
#define QUICKMAFFS_TARGET_CLONES
#endif
#define QUICKMAFFS_TARGET_AVX512DQ __attribute__((target("avx512f,avx512dq,fma")))
#define QUICKMAFFS_TARGET_AVX512DQ_INLINE [[maybe_unused]] __attribute__((target("avx512f,avx512dq,fma"), always_inline)) inline
#define QUICKMAFFS_TARGET_AVX2 __attribute__((target("avx2")))
#define QUICKMAFFS_NOINLINE __attribute__((noinline))
#elif defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define QUICKMAFFS_HAS_RUNTIME_ISA 0
#define QUICKMAFFS_HAS_AVX512_INTRINSICS 1
#define QUICKMAFFS_TARGET_CLONES
#define QUICKMAFFS_TARGET_AVX512DQ
#define QUICKMAFFS_TARGET_AVX512DQ_INLINE [[maybe_unused]] inline
#define QUICKMAFFS_TARGET_AVX2
#define QUICKMAFFS_NOINLINE
#else
#define QUICKMAFFS_HAS_RUNTIME_ISA 0
#define QUICKMAFFS_HAS_AVX512_INTRINSICS 0
#define QUICKMAFFS_TARGET_CLONES
#define QUICKMAFFS_TARGET_AVX512DQ
#define QUICKMAFFS_TARGET_AVX512DQ_INLINE [[maybe_unused]] inline
#define QUICKMAFFS_TARGET_AVX2
#define QUICKMAFFS_NOINLINE
#endif

static inline int quickmaffs_runtime_isa_tier() {
#if QUICKMAFFS_HAS_RUNTIME_ISA
    static const int tier = []() {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("fma")) {
            return 2;
        }
        if (__builtin_cpu_supports("avx2")) {
            return 1;
        }
        return 0;
    }();
    return tier;
#elif QUICKMAFFS_HAS_AVX512_INTRINSICS
    return 2;
#else
    return 0;
#endif
}

static inline bool quickmaffs_runtime_has_avx512dq() {
    return quickmaffs_runtime_isa_tier() >= 2;
}

#ifdef _OPENMP
#include <omp.h>
#endif

[[maybe_unused]] static inline int resolve_omp_threads(size_t n_threads) {
#ifdef _OPENMP
    const int hw_procs = std::max(omp_get_num_procs(), 1);
    if (n_threads > 0) {
        return static_cast<int>(std::min<size_t>(n_threads, static_cast<size_t>(hw_procs)));
    }
    if (const char* env = std::getenv("QUICKMAFFS_NUM_THREADS")) {
        char* end = nullptr;
        const long parsed = std::strtol(env, &end, 10);
        if (end && end != env && parsed > 0) {
            return static_cast<int>(std::min<long>(parsed, static_cast<long>(hw_procs)));
        }
    }
    return std::max(omp_get_max_threads(), 1);
#else
    (void)n_threads;
    return 1;
#endif
}

namespace {

constexpr double LN_2 = 0.693147180559945309417232121458176568;

inline long double lgammal_exact(long double x) {
#if defined(__GLIBC__) && defined(_GNU_SOURCE)
    int sgn = 0;
    return lgammal_r(x, &sgn);
#elif defined(_WIN32)
    if (!(x > 0.0L) || !std::isfinite(x)) return std::lgammal(x);
    long double shift = 0.0L;
    long double y = x;
    while (y < 16.0L) {
        shift += std::log(y);
        y += 1.0L;
    }
    constexpr long double HALF_LOG_2PI = 0.91893853320467274178032973640561763986L;
    const long double inv = 1.0L / y;
    const long double inv2 = inv * inv;
    const long double series = inv * (
        (1.0L / 12.0L) - inv2 * (
        (1.0L / 360.0L) - inv2 * (
        (1.0L / 1260.0L) - inv2 * (
        (1.0L / 1680.0L) - inv2 * (
        (1.0L / 1188.0L) - inv2 * (691.0L / 360360.0L))))));
    return (y - 0.5L) * std::log(y) - y + HALF_LOG_2PI + series - shift;
#else
    return std::lgammal(x);
#endif
}

inline double lgamma_exact(double x) {
#if defined(__GLIBC__)
    int sgn = 0;
    return lgamma_r(x, &sgn);
#elif defined(_WIN32)
    return static_cast<double>(lgammal_exact(static_cast<long double>(x)));
#else
    return std::lgamma(x);
#endif
}

inline double betacf(double a, double b, double x) {
    constexpr int MAX_ITER = 2000;
    constexpr double EPS = 1e-15;
    constexpr double FPMIN = 1e-300;

    const double qab = a + b;
    const double qap = a + 1.0;
    const double qam = a - 1.0;

    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::abs(d) < FPMIN) d = FPMIN;
    d = 1.0 / d;
    double h = d;

    for (int m = 1; m <= MAX_ITER; ++m) {
        const double mf = static_cast<double>(m);
        const double m2 = 2.0 * mf;

        const double aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if (std::abs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa_even / c;
        if (std::abs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d;
        h *= d * c;

        const double aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if (std::abs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa_odd / c;
        if (std::abs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;

        if (std::abs(del - 1.0) < EPS) break;
    }
    return h;
}

inline void betainc_both(double a, double b, double x, double omx, double& out_cdf, double& out_sf) {
    if (x <= 0.0) {
        out_cdf = 0.0;
        out_sf = 1.0;
        return;
    }
    if (omx <= 0.0) {
        out_cdf = 1.0;
        out_sf = 0.0;
        return;
    }
    const double log_x = (omx < 0.5) ? std::log1p(-omx) : std::log(x);
    const double log_omx = (x < 0.5) ? std::log1p(-x) : std::log(omx);
    const long double log_beta_inv =
        lgammal_exact(static_cast<long double>(a) + static_cast<long double>(b)) -
        lgammal_exact(static_cast<long double>(a)) -
        lgammal_exact(static_cast<long double>(b));
    const double log_bt = static_cast<double>(log_beta_inv) + a * log_x + b * log_omx;
    const double bt = (log_bt < -740.0) ? 0.0 : std::exp(log_bt);

    if (x < (a + 1.0) / (a + b + 2.0)) {
        const double cdf = std::clamp(bt * betacf(a, b, x) / a, 0.0, 1.0);
        out_cdf = cdf;
        out_sf = std::clamp(1.0 - cdf, 0.0, 1.0);
    } else {
        const double sf = std::clamp(bt * betacf(b, a, omx) / b, 0.0, 1.0);
        out_sf = sf;
        out_cdf = std::clamp(1.0 - sf, 0.0, 1.0);
    }
}

inline double betainc_pair(double a, double b, double x, double omx) {
    double cdf, sf;
    betainc_both(a, b, x, omx, cdf, sf);
    return cdf;
}

inline double gammainc_series(double a, double x) {
    if (x <= 0.0) return 0.0;
    double ap = a;
    double sum = 1.0 / a;
    double del = sum;
    for (int n = 1; n <= 10000; ++n) {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if (std::abs(del) < std::abs(sum) * 1e-15) break;
    }
    const double lp = -x + a * std::log(x) - lgamma_exact(a) + std::log(std::max(sum, 1e-300));
    return (lp < -745.0) ? 0.0 : std::clamp(std::exp(lp), 0.0, 1.0);
}

inline double gammaincc_cf(double a, double x) {
    constexpr double FPMIN = 1e-300;
    double b = x + 1.0 - a;
    double c = 1.0 / FPMIN;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 10000; ++i) {
        const double di = static_cast<double>(i);
        const double an = -di * (di - a);
        b += 2.0;
        d = an * d + b;
        if (std::abs(d) < FPMIN) d = FPMIN;
        c = b + an / c;
        if (std::abs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) < 1e-15) break;
    }
    const double lp = -x + a * std::log(x) - lgamma_exact(a) + std::log(std::max(h, FPMIN));
    return (lp < -745.0) ? 0.0 : std::clamp(std::exp(lp), 0.0, 1.0);
}

inline double gammainc_p(double a, double x) {
    if (x <= 0.0) return 0.0;
    if (x < a + 1.0) return gammainc_series(a, x);
    return 1.0 - gammaincc_cf(a, x);
}

inline double gammaincc_q(double a, double x) {
    if (x <= 0.0) return 1.0;
    if (x < a + 1.0) return 1.0 - gammainc_series(a, x);
    return gammaincc_cf(a, x);
}

inline double digamma_exact(double x) {
    if (x <= 0.0) return -std::numeric_limits<double>::infinity();
    double res = 0.0;
    while (x < 16.0) {
        res -= 1.0 / x;
        x += 1.0;
    }
    const double inv = 1.0 / x;
    const double inv2 = inv * inv;
    return res + std::log(x) - 0.5 * inv -
           inv2 * ((1.0 / 12.0) - inv2 * ((1.0 / 120.0) - inv2 * ((1.0 / 252.0) - inv2 * (1.0 / 240.0))));
}

inline double trigamma_exact(double x) {
    if (x <= 0.0) return std::numeric_limits<double>::infinity();
    double res = 0.0;
    while (x < 16.0) {
        res += 1.0 / (x * x);
        x += 1.0;
    }
    const double inv = 1.0 / x;
    const double inv2 = inv * inv;
    return res + inv + 0.5 * inv2 +
           inv * inv2 *
               ((1.0 / 6.0) +
                inv2 * (-(1.0 / 30.0) + inv2 * ((1.0 / 42.0) + inv2 * (-(1.0 / 30.0) + inv2 * (5.0 / 66.0)))));
}

inline double student_t_two_sided_p(double t_val, double df) {
    if (!std::isfinite(t_val) || !std::isfinite(df) || df <= 0.0) return 1.0;
    const double t2 = t_val * t_val;
    if (t2 == 0.0) return 1.0;
    const double denom = df + t2;
    return betainc_pair(0.5 * df, 0.5, df / denom, t2 / denom);
}

static constexpr double SMALL_K_INV[13] = {
    0.0,
    1.0,
    1.0 / 2.0,
    1.0 / 3.0,
    1.0 / 4.0,
    1.0 / 5.0,
    1.0 / 6.0,
    1.0 / 7.0,
    1.0 / 8.0,
    1.0 / 9.0,
    1.0 / 10.0,
    1.0 / 11.0,
    1.0 / 12.0,
};

inline double nb_log_p0_exact(double mu, double inv_phi, double pm) {
    return (pm > 1e-8)
        ? (-std::log1p(pm) * inv_phi)
        : (-mu * (1.0 - pm * (0.5 - pm * (1.0 / 3.0 - 0.25 * pm))));
}

inline void nb_p0_and_comp(double log_p0, double& p0, double& om_p0) {
    if (log_p0 >= -0.25) {
        om_p0 = std::clamp(-std::expm1(log_p0), 0.0, 1.0);
        p0 = 1.0 - om_p0;
    } else {
        p0 = std::exp(log_p0);
        om_p0 = std::clamp(1.0 - p0, 0.0, 1.0);
    }
}

#if QUICKMAFFS_HAS_AVX512_INTRINSICS
static constexpr double LN2_HI = 6.93147180369123816490e-01;
static constexpr double LN2_LO = 1.90821492927058770002e-10;
static constexpr double INV_LN2 = 1.44269504088896340736;

alignas(64) static constexpr double LOG16_INV_C[16] = {
    1.00000000000000000e+00, 9.14285714285714257e-01, 8.64864864864864913e-01, 8.20512820512820484e-01,
    7.80487804878048808e-01, 7.44186046511627897e-01, 7.11111111111111138e-01, 6.80851063829787218e-01,
    6.53061224489795866e-01, 6.27450980392156854e-01, 6.03773584905660354e-01, 5.81818181818181790e-01,
    5.61403508771929793e-01, 5.42372881355932202e-01, 5.24590163934426257e-01, 5.07936507936507908e-01,
};
alignas(64) static constexpr double LOG16_HI[16] = {
    0.00000000000000000e+00, 8.96121586896871658e-02, 1.45182009844497834e-01, 1.97825743329919923e-01,
    2.47836163904581214e-01, 2.95464212893835898e-01, 3.40926586970593193e-01, 3.84411698910332056e-01,
    4.26084395310900144e-01, 4.66089729924599239e-01, 5.04556010752395312e-01, 5.41597282432744409e-01,
    5.77315365034823613e-01, 6.11801541105992941e-01, 6.45137961373584701e-01, 6.77398823591806143e-01,
};
alignas(64) static constexpr double LOG16_LO[16] = {
    0.00000000000000000e+00, -1.95736598171109935e-18, 8.24241878302247693e-18, -7.99548733874154321e-18,
    8.38447213301916195e-18, -7.76832079624544291e-18, -2.06967800279450090e-17, 8.16463165602857166e-18,
    -7.05639101799359256e-19, -2.38735432089949121e-19, 1.32753975978918512e-17, 1.10846148660942101e-17,
    4.66075593842838170e-17, -3.39283124967723872e-17, -5.11070081872921203e-17, 5.34133328429926288e-17,
};

// Exact (<= 1 ULP) zero-divider 8-wide AVX-512 reciprocal 1/a for normal positive doubles.
QUICKMAFFS_TARGET_AVX512DQ_INLINE __m512d avx512_rcp_exact(__m512d a) {
    const __m512d v1 = _mm512_set1_pd(1.0);
    __m512d y = _mm512_rcp14_pd(a);
    y = _mm512_fmadd_pd(y, _mm512_fnmadd_pd(a, y, v1), y);
    y = _mm512_fmadd_pd(y, _mm512_fnmadd_pd(a, y, v1), y);
    return y;
}

// Exact (<= 2 ULP) zero-divider 8-wide AVX-512 inverse square root 1/sqrt(a) for normal positive doubles.
QUICKMAFFS_TARGET_AVX512DQ_INLINE __m512d avx512_rsqrt_exact(__m512d a) {
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vh = _mm512_set1_pd(0.5);
    __m512d y = _mm512_rsqrt14_pd(a);
    y = _mm512_fmadd_pd(_mm512_mul_pd(vh, y), _mm512_fnmadd_pd(a, _mm512_mul_pd(y, y), v1), y);
    y = _mm512_fmadd_pd(_mm512_mul_pd(vh, y), _mm512_fnmadd_pd(a, _mm512_mul_pd(y, y), v1), y);
    return y;
}

// Exact (<= 1 ULP) zero-division 8-wide AVX-512 log1p(x) for x >= 0 via 16-entry register table + Estrin series.
QUICKMAFFS_TARGET_AVX512DQ_INLINE __m512d avx512_log1p_exact(__m512d x, __m512d inv_u) {
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d u = _mm512_add_pd(v1, x);
    const __m512d dx = _mm512_sub_pd(x, _mm512_sub_pd(u, v1));
    const __m512i bits = _mm512_castpd_si512(u);
    const __m512i e_i = _mm512_sub_epi64(
        _mm512_and_si512(_mm512_srli_epi64(bits, 52), _mm512_set1_epi64(0x7ffLL)),
        _mm512_set1_epi64(1023LL));
    const __m512i idx = _mm512_and_si512(_mm512_srli_epi64(bits, 48), _mm512_set1_epi64(15LL));
    const __m512d m = _mm512_castsi512_pd(_mm512_or_si512(
        _mm512_and_si512(bits, _mm512_set1_epi64(0x000fffffffffffffLL)),
        _mm512_set1_epi64(0x3ff0000000000000LL)));
    const __m512d ef = _mm512_cvtepi64_pd(e_i);

    const __m512d ic = _mm512_permutex2var_pd(_mm512_load_pd(LOG16_INV_C), idx, _mm512_load_pd(LOG16_INV_C + 8));
    const __m512d lhi = _mm512_permutex2var_pd(_mm512_load_pd(LOG16_HI), idx, _mm512_load_pd(LOG16_HI + 8));
    const __m512d llo = _mm512_permutex2var_pd(_mm512_load_pd(LOG16_LO), idx, _mm512_load_pd(LOG16_LO + 8));

    const __m512d r = _mm512_fmsub_pd(m, ic, v1);
    const __m512d r2 = _mm512_mul_pd(r, r);
    const __m512d r4 = _mm512_mul_pd(r2, r2);
    const __m512d r8 = _mm512_mul_pd(r4, r4);

    const __m512d p01 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 3.0), _mm512_set1_pd(-0.5));
    const __m512d p23 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 5.0), _mm512_set1_pd(-0.25));
    const __m512d p45 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 7.0), _mm512_set1_pd(-1.0 / 6.0));
    const __m512d p67 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 9.0), _mm512_set1_pd(-1.0 / 8.0));
    const __m512d p89 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 11.0), _mm512_set1_pd(-1.0 / 10.0));
    const __m512d p1011 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 13.0), _mm512_set1_pd(-1.0 / 12.0));

    const __m512d q0 = _mm512_fmadd_pd(r2, p23, p01);
    const __m512d q1 = _mm512_fmadd_pd(r2, p67, p45);
    const __m512d q2 = _mm512_fmadd_pd(r2, p1011, p89);
    const __m512d poly = _mm512_mul_pd(r2, _mm512_fmadd_pd(r8, q2, _mm512_fmadd_pd(r4, q1, q0)));

    const __m512d hi = _mm512_fmadd_pd(ef, _mm512_set1_pd(LN2_HI), lhi);
    const __m512d lo = _mm512_fmadd_pd(dx, inv_u, _mm512_add_pd(_mm512_fmadd_pd(ef, _mm512_set1_pd(LN2_LO), llo), poly));
    return _mm512_add_pd(hi, _mm512_add_pd(r, lo));
}

QUICKMAFFS_TARGET_AVX512DQ_INLINE __m512d avx512_log1p_near0(__m512d t) {
    const __m512d t2 = _mm512_mul_pd(t, t);
    const __m512d t4 = _mm512_mul_pd(t2, t2);
    const __m512d t8 = _mm512_mul_pd(t4, t4);
    const __m512d c01 = _mm512_fmadd_pd(t, _mm512_set1_pd(1.0 / 3.0), _mm512_set1_pd(-0.5));
    const __m512d c23 = _mm512_fmadd_pd(t, _mm512_set1_pd(1.0 / 5.0), _mm512_set1_pd(-0.25));
    const __m512d c45 = _mm512_fmadd_pd(t, _mm512_set1_pd(1.0 / 7.0), _mm512_set1_pd(-1.0 / 6.0));
    const __m512d c67 = _mm512_fmadd_pd(t, _mm512_set1_pd(1.0 / 9.0), _mm512_set1_pd(-1.0 / 8.0));
    const __m512d c89 = _mm512_fmadd_pd(t, _mm512_set1_pd(1.0 / 11.0), _mm512_set1_pd(-1.0 / 10.0));
    const __m512d c1011 = _mm512_fmadd_pd(t, _mm512_set1_pd(1.0 / 13.0), _mm512_set1_pd(-1.0 / 12.0));
    const __m512d q0 = _mm512_fmadd_pd(t2, c23, c01);
    const __m512d q1 = _mm512_fmadd_pd(t2, c67, c45);
    const __m512d q2 = _mm512_fmadd_pd(t2, c1011, c89);
    return _mm512_fmadd_pd(t2, _mm512_fmadd_pd(t8, q2, _mm512_fmadd_pd(t4, q1, q0)), t);
}

// Exact (<= 1.5 ULP everywhere, including near x = 1) zero-division 8-wide AVX-512 log(x) for normal positive doubles.
QUICKMAFFS_TARGET_AVX512DQ_INLINE __m512d avx512_log_exact(__m512d x) {
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vabs_mask = _mm512_castsi512_pd(_mm512_set1_epi64(0x7fffffffffffffffLL));
    const __m512d vt = _mm512_sub_pd(x, v1);
    const __mmask8 near1 = _mm512_cmp_pd_mask(_mm512_and_pd(vt, vabs_mask), _mm512_set1_pd(0.05), _CMP_LE_OQ);
    if (__builtin_expect(near1 == 0xFF, 1)) {
        return avx512_log1p_near0(vt);
    }
    const __m512i bits = _mm512_castpd_si512(x);
    const __m512i e_i = _mm512_sub_epi64(
        _mm512_and_si512(_mm512_srli_epi64(bits, 52), _mm512_set1_epi64(0x7ffLL)),
        _mm512_set1_epi64(1023LL));
    const __m512i idx = _mm512_and_si512(_mm512_srli_epi64(bits, 48), _mm512_set1_epi64(15LL));
    const __m512d m = _mm512_castsi512_pd(_mm512_or_si512(
        _mm512_and_si512(bits, _mm512_set1_epi64(0x000fffffffffffffLL)),
        _mm512_set1_epi64(0x3ff0000000000000LL)));
    const __m512d ef = _mm512_cvtepi64_pd(e_i);

    const __m512d ic = _mm512_permutex2var_pd(_mm512_load_pd(LOG16_INV_C), idx, _mm512_load_pd(LOG16_INV_C + 8));
    const __m512d lhi = _mm512_permutex2var_pd(_mm512_load_pd(LOG16_HI), idx, _mm512_load_pd(LOG16_HI + 8));
    const __m512d llo = _mm512_permutex2var_pd(_mm512_load_pd(LOG16_LO), idx, _mm512_load_pd(LOG16_LO + 8));

    const __m512d r = _mm512_fmsub_pd(m, ic, v1);
    const __m512d r2 = _mm512_mul_pd(r, r);
    const __m512d r4 = _mm512_mul_pd(r2, r2);
    const __m512d r8 = _mm512_mul_pd(r4, r4);

    const __m512d p01 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 3.0), _mm512_set1_pd(-0.5));
    const __m512d p23 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 5.0), _mm512_set1_pd(-0.25));
    const __m512d p45 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 7.0), _mm512_set1_pd(-1.0 / 6.0));
    const __m512d p67 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 9.0), _mm512_set1_pd(-1.0 / 8.0));
    const __m512d p89 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 11.0), _mm512_set1_pd(-1.0 / 10.0));
    const __m512d p1011 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 13.0), _mm512_set1_pd(-1.0 / 12.0));

    const __m512d q0 = _mm512_fmadd_pd(r2, p23, p01);
    const __m512d q1 = _mm512_fmadd_pd(r2, p67, p45);
    const __m512d q2 = _mm512_fmadd_pd(r2, p1011, p89);
    const __m512d poly = _mm512_mul_pd(r2, _mm512_fmadd_pd(r8, q2, _mm512_fmadd_pd(r4, q1, q0)));

    const __m512d hi = _mm512_fmadd_pd(ef, _mm512_set1_pd(LN2_HI), lhi);
    const __m512d lo = _mm512_add_pd(_mm512_fmadd_pd(ef, _mm512_set1_pd(LN2_LO), llo), poly);
    const __m512d gen = _mm512_add_pd(hi, _mm512_add_pd(r, lo));
    if (__builtin_expect(near1 == 0, 1)) return gen;
    return _mm512_mask_blend_pd(near1, gen, avx512_log1p_near0(vt));
}

// Mask of lanes strictly inside exact small-k domain (lo <= -1e-12, hi < 13) AND away from integer
// clipping boundaries (|hi - round(hi)| > 1e-12) so 1-2 ULP rsqrt rounding can never flip a discrete k1/k2 cutoff.
QUICKMAFFS_TARGET_AVX512DQ_INLINE __mmask8 avx512_small_k_safe_mask(__m512d vlo, __m512d vhi) {
    const __m512d vneg_eps = _mm512_set1_pd(-1e-12);
    const __m512d veps = _mm512_set1_pd(1e-12);
    const __m512d v13 = _mm512_set1_pd(13.0);
    const __m512d vabs_mask = _mm512_castsi512_pd(_mm512_set1_epi64(0x7fffffffffffffffLL));
    const __m512d vhi_rnd = _mm512_roundscale_pd(vhi, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512d vhi_dist = _mm512_and_pd(_mm512_sub_pd(vhi, vhi_rnd), vabs_mask);
    return _mm512_cmp_pd_mask(vlo, vneg_eps, _CMP_LE_OQ)
         & _mm512_cmp_pd_mask(vhi, v13, _CMP_LT_OQ)
         & _mm512_cmp_pd_mask(vhi_dist, veps, _CMP_GT_OQ);
}

// Exact (<= 2 ULP) 8-wide AVX-512 NB log(p_0) = -log1p(pm)/phi with fast small-pm (<= 0.05) Estrin path.
QUICKMAFFS_TARGET_AVX512DQ_INLINE __m512d avx512_nb_log_p0_exact(__m512d vm, __m512d vinv_phi, __m512d vpm, __m512d viden) {
    // Fast exact path for pm <= 0.05 (covers >60% of scRNA-seq evaluations, smooth down to pm=0, < 2 ULP)
    if (__builtin_expect(_mm512_cmp_pd_mask(vpm, _mm512_set1_pd(0.05), _CMP_LE_OQ) == 0xFF, 1)) {
        const __m512d p2 = _mm512_mul_pd(vpm, vpm);
        const __m512d p4 = _mm512_mul_pd(p2, p2);
        const __m512d p8 = _mm512_mul_pd(p4, p4);
        const __m512d c01 = _mm512_fmadd_pd(vpm, _mm512_set1_pd(-0.5), _mm512_set1_pd(1.0));
        const __m512d c23 = _mm512_fmadd_pd(vpm, _mm512_set1_pd(-0.25), _mm512_set1_pd(1.0 / 3.0));
        const __m512d c45 = _mm512_fmadd_pd(vpm, _mm512_set1_pd(-1.0 / 6.0), _mm512_set1_pd(1.0 / 5.0));
        const __m512d c67 = _mm512_fmadd_pd(vpm, _mm512_set1_pd(-1.0 / 8.0), _mm512_set1_pd(1.0 / 7.0));
        const __m512d c89 = _mm512_fmadd_pd(vpm, _mm512_set1_pd(-1.0 / 10.0), _mm512_set1_pd(1.0 / 9.0));
        const __m512d c1011 = _mm512_fmadd_pd(vpm, _mm512_set1_pd(-1.0 / 12.0), _mm512_set1_pd(1.0 / 11.0));
        const __m512d q0 = _mm512_fmadd_pd(p2, c23, c01);
        const __m512d q1 = _mm512_fmadd_pd(p2, c67, c45);
        const __m512d q2 = _mm512_fmadd_pd(p2, c1011, c89);
        const __m512d poly = _mm512_fmadd_pd(p8, q2, _mm512_fmadd_pd(p4, q1, q0));
        return _mm512_mul_pd(_mm512_sub_pd(_mm512_setzero_pd(), vm), poly);
    }
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d gen = _mm512_mul_pd(_mm512_sub_pd(_mm512_setzero_pd(), avx512_log1p_exact(vpm, viden)), vinv_phi);
    const __mmask8 small_pm = _mm512_cmp_pd_mask(vpm, _mm512_set1_pd(1e-8), _CMP_LE_OQ);
    if (__builtin_expect(small_pm == 0, 1)) return gen;
    const __m512d t1 = _mm512_fnmadd_pd(vpm, _mm512_set1_pd(0.25), _mm512_set1_pd(1.0 / 3.0));
    const __m512d t2 = _mm512_fnmadd_pd(vpm, t1, _mm512_set1_pd(0.5));
    const __m512d t3 = _mm512_fnmadd_pd(vpm, t2, v1);
    const __m512d tay = _mm512_mul_pd(_mm512_sub_pd(_mm512_setzero_pd(), vm), t3);
    return _mm512_mask_blend_pd(small_pm, gen, tay);
}

// Exact (<= 2 ULP) 8-wide AVX-512 (p0 = exp(x), om_p0 = 1 - exp(x)) for x <= 0 via Estrin polynomial.
QUICKMAFFS_TARGET_AVX512DQ_INLINE void avx512_exp_pair_exact(__m512d x, __m512d& p0, __m512d& om_p0) {
    const __m512d v0 = _mm512_setzero_pd();
    const __m512d v1 = _mm512_set1_pd(1.0);
    // Fast k==0 path for -0.3465 <= x <= 0 (covers >80% of scRNA-seq cells, zero range reduction!)
    if (__builtin_expect(_mm512_cmp_pd_mask(x, _mm512_set1_pd(-0.3465), _CMP_GE_OQ) == 0xFF, 1)) {
        const __m512d r2 = _mm512_mul_pd(x, x);
        const __m512d r4 = _mm512_mul_pd(r2, r2);
        const __m512d r8 = _mm512_mul_pd(r4, r4);
        const __m512d c01 = _mm512_fmadd_pd(x, _mm512_set1_pd(1.0 / 6.0), _mm512_set1_pd(0.5));
        const __m512d c23 = _mm512_fmadd_pd(x, _mm512_set1_pd(1.0 / 120.0), _mm512_set1_pd(1.0 / 24.0));
        const __m512d c45 = _mm512_fmadd_pd(x, _mm512_set1_pd(1.0 / 5040.0), _mm512_set1_pd(1.0 / 720.0));
        const __m512d c67 = _mm512_fmadd_pd(x, _mm512_set1_pd(1.0 / 362880.0), _mm512_set1_pd(1.0 / 40320.0));
        const __m512d c89 = _mm512_fmadd_pd(x, _mm512_set1_pd(1.0 / 39916800.0), _mm512_set1_pd(1.0 / 3628800.0));
        const __m512d c1011 = _mm512_fmadd_pd(x, _mm512_set1_pd(1.0 / 6227020800.0), _mm512_set1_pd(1.0 / 479001600.0));
        const __m512d p01 = _mm512_fmadd_pd(r2, c23, c01);
        const __m512d p23 = _mm512_fmadd_pd(r2, c67, c45);
        const __m512d p45 = _mm512_fmadd_pd(r2, c1011, c89);
        const __m512d em1 = _mm512_fmadd_pd(r2, _mm512_fmadd_pd(r8, p45, _mm512_fmadd_pd(r4, p23, p01)), x);
        om_p0 = _mm512_min_pd(_mm512_max_pd(_mm512_sub_pd(v0, em1), v0), v1);
        p0 = _mm512_sub_pd(v1, om_p0);
        return;
    }
    const __m512d xc = _mm512_max_pd(x, _mm512_set1_pd(-745.0));
    const __m512d kf = _mm512_roundscale_pd(
        _mm512_mul_pd(xc, _mm512_set1_pd(INV_LN2)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i k = _mm512_cvtpd_epi64(kf);
    const __m512d r = _mm512_fnmadd_pd(
        kf, _mm512_set1_pd(LN2_LO), _mm512_fnmadd_pd(kf, _mm512_set1_pd(LN2_HI), xc));

    const __m512d r2 = _mm512_mul_pd(r, r);
    const __m512d r4 = _mm512_mul_pd(r2, r2);
    const __m512d r8 = _mm512_mul_pd(r4, r4);

    const __m512d c01 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 6.0), _mm512_set1_pd(0.5));
    const __m512d c23 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 120.0), _mm512_set1_pd(1.0 / 24.0));
    const __m512d c45 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 5040.0), _mm512_set1_pd(1.0 / 720.0));
    const __m512d c67 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 362880.0), _mm512_set1_pd(1.0 / 40320.0));
    const __m512d c89 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 39916800.0), _mm512_set1_pd(1.0 / 3628800.0));
    const __m512d c1011 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 6227020800.0), _mm512_set1_pd(1.0 / 479001600.0));

    const __m512d p01 = _mm512_fmadd_pd(r2, c23, c01);
    const __m512d p23 = _mm512_fmadd_pd(r2, c67, c45);
    const __m512d p45 = _mm512_fmadd_pd(r2, c1011, c89);
    const __m512d em1 = _mm512_fmadd_pd(r2, _mm512_fmadd_pd(r8, p45, _mm512_fmadd_pd(r4, p23, p01)), r);

    const __m512i k_cl = _mm512_max_epi64(k, _mm512_set1_epi64(-1022));
    const __m512i sbits = _mm512_slli_epi64(_mm512_add_epi64(k_cl, _mm512_set1_epi64(1023)), 52);
    const __m512d scale = _mm512_castsi512_pd(sbits);
    const __mmask8 under = _mm512_cmp_pd_mask(xc, _mm512_set1_pd(-709.0), _CMP_LE_OQ);
    const __m512d p_sc = _mm512_mask_blend_pd(under, _mm512_mul_pd(_mm512_add_pd(v1, em1), scale), v0);

    const __mmask8 is_k0 = _mm512_cmpeq_epi64_mask(k, _mm512_setzero_si512());
    const __m512d om_k0 = _mm512_min_pd(_mm512_max_pd(_mm512_sub_pd(v0, em1), v0), v1);
    const __m512d om_gen = _mm512_min_pd(_mm512_max_pd(_mm512_sub_pd(v1, p_sc), v0), v1);
    om_p0 = _mm512_mask_blend_pd(is_k0, om_gen, om_k0);
    p0 = _mm512_mask_blend_pd(is_k0, p_sc, _mm512_sub_pd(v1, om_k0));
}

// Exact (<= 1 ULP) 8-wide AVX-512 exp(x) for x in [-20, 40] (clamped IRLS linear predictor) via Estrin polynomial.
QUICKMAFFS_TARGET_AVX512DQ_INLINE __m512d avx512_exp_clamped_exact(__m512d x) {
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d kf = _mm512_roundscale_pd(
        _mm512_mul_pd(x, _mm512_set1_pd(INV_LN2)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i k = _mm512_cvtpd_epi64(kf);
    const __m512d r = _mm512_fnmadd_pd(
        kf, _mm512_set1_pd(LN2_LO), _mm512_fnmadd_pd(kf, _mm512_set1_pd(LN2_HI), x));
    const __m512d r2 = _mm512_mul_pd(r, r);
    const __m512d r4 = _mm512_mul_pd(r2, r2);
    const __m512d r8 = _mm512_mul_pd(r4, r4);

    const __m512d c01 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 6.0), _mm512_set1_pd(0.5));
    const __m512d c23 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 120.0), _mm512_set1_pd(1.0 / 24.0));
    const __m512d c45 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 5040.0), _mm512_set1_pd(1.0 / 720.0));
    const __m512d c67 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 362880.0), _mm512_set1_pd(1.0 / 40320.0));
    const __m512d c89 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 39916800.0), _mm512_set1_pd(1.0 / 3628800.0));
    const __m512d c1011 = _mm512_fmadd_pd(r, _mm512_set1_pd(1.0 / 6227020800.0), _mm512_set1_pd(1.0 / 479001600.0));

    const __m512d p01 = _mm512_fmadd_pd(r2, c23, c01);
    const __m512d p23 = _mm512_fmadd_pd(r2, c67, c45);
    const __m512d p45 = _mm512_fmadd_pd(r2, c1011, c89);
    const __m512d em1 = _mm512_fmadd_pd(r2, _mm512_fmadd_pd(r8, p45, _mm512_fmadd_pd(r4, p23, p01)), r);

    const __m512i sbits = _mm512_slli_epi64(_mm512_add_epi64(k, _mm512_set1_epi64(1023)), 52);
    return _mm512_mul_pd(_mm512_add_pd(v1, em1), _mm512_castsi512_pd(sbits));
}

// 8-wide exact small-k (a, m) for all lanes satisfying lo <= 0 && hi < 13.
QUICKMAFFS_TARGET_AVX512DQ_INLINE void avx512_nb_huber_am_small_k(
    __m512d vm, __m512d vphi, __m512d vinv_phi, __m512d vpm, __m512d viden,
    __m512d visd, __m512d vhi, __m512d vc, __m512d vm_cap, __m512d vm_floor,
    __m512d& out_a, __m512d& out_m
) {
    const __m512d v0 = _mm512_setzero_pd();
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vsb = _mm512_mul_pd(vm, viden);
    const __m512d vmu_isd = _mm512_mul_pd(vm, visd);
    const __m512d vlp0 = avx512_nb_log_p0_exact(vm, vinv_phi, vpm, viden);
    __m512d vpmf, vpu;
    avx512_exp_pair_exact(vlp0, vpmf, vpu);

    if (__builtin_expect(_mm512_cmp_pd_mask(vhi, v1, _CMP_LT_OQ) == 0xFF, 1)) {
        const __m512d vmuB = _mm512_mul_pd(vmu_isd, vpmf);
        out_a = _mm512_fmsub_pd(vc, vpu, vmuB);
        const __m512d vm_raw = _mm512_fmadd_pd(vc, vmuB, _mm512_mul_pd(vsb, vpmf));
        out_m = _mm512_max_pd(_mm512_min_pd(vm_raw, vm_cap), vm_floor);
        return;
    }

    const __m512d vk2f = _mm512_roundscale_pd(vhi, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const int max_k2 = static_cast<int>(_mm512_reduce_max_pd(vk2f));
    __m512d vr2n = _mm512_mul_pd(_mm512_mul_pd(vm, vm), vpmf);
    for (int kk = 1; kk <= max_k2; ++kk) {
        const __m512d vkf = _mm512_set1_pd(static_cast<double>(kk));
        const __mmask8 act = _mm512_cmp_pd_mask(vkf, vk2f, _CMP_LE_OQ);
        const __m512d vfac = _mm512_mul_pd(
            _mm512_fmadd_pd(vphi, _mm512_set1_pd(static_cast<double>(kk - 1)), v1),
            _mm512_set1_pd(SMALL_K_INV[kk]));
        vpmf = _mm512_mask_mul_pd(vpmf, act, vpmf, _mm512_mul_pd(vfac, vsb));
        vpu = _mm512_mask_sub_pd(vpu, act, vpu, vpmf);
        const __m512d vdk = _mm512_sub_pd(vkf, vm);
        vr2n = _mm512_mask3_fmadd_pd(_mm512_mul_pd(vdk, vdk), vpmf, vr2n, act);
    }
    vpu = _mm512_min_pd(_mm512_max_pd(vpu, v0), v1);
    const __m512d vB2 = _mm512_mul_pd(_mm512_fmadd_pd(vphi, vk2f, v1), vpmf);
    const __m512d vmuB = _mm512_mul_pd(vmu_isd, vB2);
    out_a = _mm512_fmsub_pd(vc, vpu, vmuB);
    const __m512d vm_raw = _mm512_fmadd_pd(vc, vmuB, _mm512_mul_pd(vr2n, _mm512_mul_pd(visd, visd)));
    out_m = _mm512_max_pd(_mm512_min_pd(vm_raw, vm_cap), vm_floor);
}

// 8-wide exact small-k m-only for all lanes satisfying lo <= 0 && hi < 13.
QUICKMAFFS_TARGET_AVX512DQ_INLINE __m512d avx512_nb_huber_m_small_k(
    __m512d vm, __m512d vphi, __m512d vinv_phi, __m512d vpm, __m512d viden,
    __m512d visd, __m512d vhi, __m512d vc, __m512d vm_cap, __m512d vm_floor
) {
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vsb = _mm512_mul_pd(vm, viden);
    const __m512d vmu_isd = _mm512_mul_pd(vm, visd);
    const __m512d vlp0 = avx512_nb_log_p0_exact(vm, vinv_phi, vpm, viden);
    __m512d vpmf, vpu;
    avx512_exp_pair_exact(vlp0, vpmf, vpu);

    if (__builtin_expect(_mm512_cmp_pd_mask(vhi, v1, _CMP_LT_OQ) == 0xFF, 1)) {
        const __m512d vmuB = _mm512_mul_pd(vmu_isd, vpmf);
        const __m512d vm_raw = _mm512_fmadd_pd(vc, vmuB, _mm512_mul_pd(vsb, vpmf));
        return _mm512_max_pd(_mm512_min_pd(vm_raw, vm_cap), vm_floor);
    }

    const __m512d vk2f = _mm512_roundscale_pd(vhi, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const int max_k2 = static_cast<int>(_mm512_reduce_max_pd(vk2f));
    __m512d vr2n = _mm512_mul_pd(_mm512_mul_pd(vm, vm), vpmf);
    for (int kk = 1; kk <= max_k2; ++kk) {
        const __m512d vkf = _mm512_set1_pd(static_cast<double>(kk));
        const __mmask8 act = _mm512_cmp_pd_mask(vkf, vk2f, _CMP_LE_OQ);
        const __m512d vfac = _mm512_mul_pd(
            _mm512_fmadd_pd(vphi, _mm512_set1_pd(static_cast<double>(kk - 1)), v1),
            _mm512_set1_pd(SMALL_K_INV[kk]));
        vpmf = _mm512_mask_mul_pd(vpmf, act, vpmf, _mm512_mul_pd(vfac, vsb));
        const __m512d vdk = _mm512_sub_pd(vkf, vm);
        vr2n = _mm512_mask3_fmadd_pd(_mm512_mul_pd(vdk, vdk), vpmf, vr2n, act);
    }
    const __m512d vB2 = _mm512_mul_pd(_mm512_fmadd_pd(vphi, vk2f, v1), vpmf);
    const __m512d vmuB = _mm512_mul_pd(vmu_isd, vB2);
    const __m512d vm_raw = _mm512_fmadd_pd(vc, vmuB, _mm512_mul_pd(vr2n, _mm512_mul_pd(visd, visd)));
    return _mm512_max_pd(_mm512_min_pd(vm_raw, vm_cap), vm_floor);
}

// 8-wide exact small-k a-only for all lanes satisfying lo <= 0 && hi < 13.
QUICKMAFFS_TARGET_AVX512DQ_INLINE __m512d avx512_nb_huber_a_small_k(
    __m512d vm, __m512d vphi, __m512d vinv_phi, __m512d vpm, __m512d viden,
    __m512d visd, __m512d vhi, __m512d vc
) {
    const __m512d v0 = _mm512_setzero_pd();
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vsb = _mm512_mul_pd(vm, viden);
    const __m512d vmu_isd = _mm512_mul_pd(vm, visd);
    const __m512d vlp0 = avx512_nb_log_p0_exact(vm, vinv_phi, vpm, viden);
    __m512d vpmf, vpu;
    avx512_exp_pair_exact(vlp0, vpmf, vpu);

    if (__builtin_expect(_mm512_cmp_pd_mask(vhi, v1, _CMP_LT_OQ) == 0xFF, 1)) {
        return _mm512_fmsub_pd(vc, vpu, _mm512_mul_pd(vmu_isd, vpmf));
    }

    const __m512d vk2f = _mm512_roundscale_pd(vhi, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const int max_k2 = static_cast<int>(_mm512_reduce_max_pd(vk2f));
    for (int kk = 1; kk <= max_k2; ++kk) {
        const __m512d vkf = _mm512_set1_pd(static_cast<double>(kk));
        const __mmask8 act = _mm512_cmp_pd_mask(vkf, vk2f, _CMP_LE_OQ);
        const __m512d vfac = _mm512_mul_pd(
            _mm512_fmadd_pd(vphi, _mm512_set1_pd(static_cast<double>(kk - 1)), v1),
            _mm512_set1_pd(SMALL_K_INV[kk]));
        vpmf = _mm512_mask_mul_pd(vpmf, act, vpmf, _mm512_mul_pd(vfac, vsb));
        vpu = _mm512_mask_sub_pd(vpu, act, vpu, vpmf);
    }
    vpu = _mm512_min_pd(_mm512_max_pd(vpu, v0), v1);
    const __m512d vB2 = _mm512_mul_pd(_mm512_fmadd_pd(vphi, vk2f, v1), vpmf);
    return _mm512_fmsub_pd(vc, vpu, _mm512_mul_pd(vmu_isd, vB2));
}

// 8-wide exact small-k q2-only for scalar phi_val and all lanes satisfying lo <= 0 && hi < 13.
QUICKMAFFS_TARGET_AVX512DQ_INLINE __m512d avx512_nb_huber_q2_small_k_sphi(
    __m512d vm, double phi_val, __m512d vinv_phi, __m512d vpm, __m512d viden,
    __m512d viv, __m512d vhi, __m512d vc2
) {
    const __m512d v0 = _mm512_setzero_pd();
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d v2 = _mm512_set1_pd(2.0);
    const __m512d v3 = _mm512_set1_pd(3.0);
    const __m512d vsb = _mm512_mul_pd(vm, viden);
    const __m512d vlp0 = avx512_nb_log_p0_exact(vm, vinv_phi, vpm, viden);
    __m512d vpmf, vpu;
    avx512_exp_pair_exact(vlp0, vpmf, vpu);

    // Fast unrolled k2 == 2 path (2.0 <= hi < 3.0): hits >80% of all scRNA-seq dispersion cells!
    const __mmask8 is_k2 = _mm512_cmp_pd_mask(vhi, v3, _CMP_LT_OQ)
                         & _mm512_cmp_pd_mask(vhi, v2, _CMP_GE_OQ);
    if (__builtin_expect(is_k2 == 0xFF, 1)) {
        const __m512d vp1 = _mm512_mul_pd(vpmf, vsb);
        const __m512d vp2 = _mm512_mul_pd(vp1, _mm512_mul_pd(_mm512_set1_pd(0.5 * (1.0 + phi_val)), vsb));
        vpu = _mm512_min_pd(_mm512_max_pd(_mm512_sub_pd(_mm512_sub_pd(vpu, vp1), vp2), v0), v1);
        const __m512d d1 = _mm512_sub_pd(v1, vm);
        const __m512d d2 = _mm512_sub_pd(v2, vm);
        __m512d vr2n = _mm512_mul_pd(_mm512_mul_pd(vm, vm), vpmf);
        vr2n = _mm512_fmadd_pd(_mm512_mul_pd(d1, d1), vp1, vr2n);
        vr2n = _mm512_fmadd_pd(_mm512_mul_pd(d2, d2), vp2, vr2n);
        return _mm512_min_pd(
            _mm512_max_pd(_mm512_fmadd_pd(vc2, vpu, _mm512_mul_pd(vr2n, viv)), v0),
            _mm512_min_pd(v1, vc2));
    }

    const __m512d vk2f = _mm512_roundscale_pd(vhi, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const int max_k2 = static_cast<int>(_mm512_reduce_max_pd(vk2f));
    __m512d vr2n = _mm512_mul_pd(_mm512_mul_pd(vm, vm), vpmf);
    for (int kk = 1; kk <= max_k2; ++kk) {
        const __m512d vkf = _mm512_set1_pd(static_cast<double>(kk));
        const __mmask8 act = _mm512_cmp_pd_mask(vkf, vk2f, _CMP_LE_OQ);
        const __m512d vfac = _mm512_set1_pd(
            (1.0 + phi_val * static_cast<double>(kk - 1)) * SMALL_K_INV[kk]);
        vpmf = _mm512_mask_mul_pd(vpmf, act, vpmf, _mm512_mul_pd(vfac, vsb));
        vpu = _mm512_mask_sub_pd(vpu, act, vpu, vpmf);
        const __m512d vdk = _mm512_sub_pd(vkf, vm);
        vr2n = _mm512_mask3_fmadd_pd(_mm512_mul_pd(vdk, vdk), vpmf, vr2n, act);
    }
    vpu = _mm512_min_pd(_mm512_max_pd(vpu, v0), v1);
    return _mm512_min_pd(
        _mm512_max_pd(_mm512_fmadd_pd(vc2, vpu, _mm512_mul_pd(vr2n, viv)), v0),
        _mm512_min_pd(v1, vc2));
}

// 8-wide exact small-k (a, m, q2, r1m) for PASS 4 main loop where lo <= 0 && hi < 13.
QUICKMAFFS_TARGET_AVX512DQ_INLINE void avx512_nb_huber_ext4_small_k(
    __m512d vm, __m512d vphi, __m512d vinv_phi, __m512d vpm, __m512d viden,
    __m512d visd, __m512d vhi, __m512d vc, __m512d vc2, __m512d vm_cap, __m512d vq2_cap,
    __m512d& out_a, __m512d& out_m, __m512d& out_q2, __m512d& out_r1m
) {
    const __m512d v0 = _mm512_setzero_pd();
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vsb = _mm512_mul_pd(vm, viden);
    const __m512d vmu_isd = _mm512_mul_pd(vm, visd);
    const __m512d vlp0 = avx512_nb_log_p0_exact(vm, vinv_phi, vpm, viden);
    __m512d vpmf, vpu;
    avx512_exp_pair_exact(vlp0, vpmf, vpu);

    if (__builtin_expect(_mm512_cmp_pd_mask(vhi, v1, _CMP_LT_OQ) == 0xFF, 1)) {
        const __m512d vmuB = _mm512_mul_pd(vmu_isd, vpmf);
        const __m512d vr2m = _mm512_mul_pd(vsb, vpmf);
        out_r1m = _mm512_sub_pd(v0, vmuB);
        out_a = _mm512_fmsub_pd(vc, vpu, vmuB);
        out_q2 = _mm512_min_pd(_mm512_max_pd(_mm512_fmadd_pd(vc2, vpu, vr2m), v0), vq2_cap);
        out_m = _mm512_min_pd(_mm512_max_pd(_mm512_fmadd_pd(vc, vmuB, vr2m), v0), vm_cap);
        return;
    }

    const __m512d vk2f = _mm512_roundscale_pd(vhi, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const int max_k2 = static_cast<int>(_mm512_reduce_max_pd(vk2f));
    __m512d vr2n = _mm512_mul_pd(_mm512_mul_pd(vm, vm), vpmf);
    for (int kk = 1; kk <= max_k2; ++kk) {
        const __m512d vkf = _mm512_set1_pd(static_cast<double>(kk));
        const __mmask8 act = _mm512_cmp_pd_mask(vkf, vk2f, _CMP_LE_OQ);
        const __m512d vfac = _mm512_mul_pd(
            _mm512_fmadd_pd(vphi, _mm512_set1_pd(static_cast<double>(kk - 1)), v1),
            _mm512_set1_pd(SMALL_K_INV[kk]));
        vpmf = _mm512_mask_mul_pd(vpmf, act, vpmf, _mm512_mul_pd(vfac, vsb));
        vpu = _mm512_mask_sub_pd(vpu, act, vpu, vpmf);
        const __m512d vdk = _mm512_sub_pd(vkf, vm);
        vr2n = _mm512_mask3_fmadd_pd(_mm512_mul_pd(vdk, vdk), vpmf, vr2n, act);
    }
    vpu = _mm512_min_pd(_mm512_max_pd(vpu, v0), v1);
    const __m512d vB2 = _mm512_mul_pd(_mm512_fmadd_pd(vphi, vk2f, v1), vpmf);
    const __m512d vmuB = _mm512_mul_pd(vmu_isd, vB2);
    const __m512d vr2m = _mm512_mul_pd(vr2n, _mm512_mul_pd(visd, visd));
    out_r1m = _mm512_sub_pd(v0, vmuB);
    out_a = _mm512_fmsub_pd(vc, vpu, vmuB);
    out_q2 = _mm512_min_pd(_mm512_max_pd(_mm512_fmadd_pd(vc2, vpu, vr2m), v0), vq2_cap);
    out_m = _mm512_min_pd(_mm512_max_pd(_mm512_fmadd_pd(vc, vmuB, vr2m), v0), vm_cap);
}

// 8-wide exact small-k joint Stefanski-Boos kernel: shares log_p0/p0/pu to compute BOTH
// q2(c) AND (cut_q2, r1m, r2m)(c_cut) where lo_c <= 0 && hi_c < 13 && lo_cut <= 0 && hi_cut < 13.
QUICKMAFFS_TARGET_AVX512DQ_INLINE void avx512_nb_huber_sb_pair_small_k(
    __m512d vm, double phi_val, __m512d vinv_phi, __m512d vpm, __m512d viden,
    __m512d visd, __m512d viv, __m512d vhi_c, __m512d vc2,
    __m512d vhi_cut, __m512d vccut2,
    __m512d& out_q2_c, __m512d& out_cut_q2, __m512d& out_r1m_cut, __m512d& out_r2m_cut
) {
    const __m512d v0 = _mm512_setzero_pd();
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vsb = _mm512_mul_pd(vm, viden);
    const __m512d vmu_isd = _mm512_mul_pd(vm, visd);
    const __m512d vlp0 = avx512_nb_log_p0_exact(vm, vinv_phi, vpm, viden);
    __m512d vp0, vpu0;
    avx512_exp_pair_exact(vlp0, vp0, vpu0);

    const __m512d vk2_c = _mm512_roundscale_pd(vhi_c, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const __m512d vk2_cut = _mm512_roundscale_pd(vhi_cut, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const int max_k2 = static_cast<int>(_mm512_reduce_max_pd(_mm512_max_pd(vk2_c, vk2_cut)));

    __m512d vpmf = vp0;
    __m512d vpmf_cut = vp0;
    __m512d vpu_c = vpu0;
    __m512d vpu_cut = vpu0;
    const __m512d vr2_0 = _mm512_mul_pd(_mm512_mul_pd(vm, vm), vp0);
    __m512d vr2n_c = vr2_0;
    __m512d vr2n_cut = vr2_0;
    for (int kk = 1; kk <= max_k2; ++kk) {
        const __m512d vkf = _mm512_set1_pd(static_cast<double>(kk));
        const __m512d vfac = _mm512_set1_pd(
            (1.0 + phi_val * static_cast<double>(kk - 1)) * SMALL_K_INV[kk]);
        vpmf = _mm512_mul_pd(vpmf, _mm512_mul_pd(vfac, vsb));
        const __m512d vdk = _mm512_sub_pd(vkf, vm);
        const __m512d vdk2 = _mm512_mul_pd(vdk, vdk);

        const __mmask8 act_c = _mm512_cmp_pd_mask(vkf, vk2_c, _CMP_LE_OQ);
        vpu_c = _mm512_mask_sub_pd(vpu_c, act_c, vpu_c, vpmf);
        vr2n_c = _mm512_mask3_fmadd_pd(vdk2, vpmf, vr2n_c, act_c);

        const __mmask8 act_cut = _mm512_cmp_pd_mask(vkf, vk2_cut, _CMP_LE_OQ);
        vpmf_cut = _mm512_mask_blend_pd(act_cut, vpmf_cut, vpmf);
        vpu_cut = _mm512_mask_sub_pd(vpu_cut, act_cut, vpu_cut, vpmf);
        vr2n_cut = _mm512_mask3_fmadd_pd(vdk2, vpmf, vr2n_cut, act_cut);
    }
    vpu_c = _mm512_min_pd(_mm512_max_pd(vpu_c, v0), v1);
    vpu_cut = _mm512_min_pd(_mm512_max_pd(vpu_cut, v0), v1);
    out_q2_c = _mm512_min_pd(
        _mm512_max_pd(_mm512_fmadd_pd(vc2, vpu_c, _mm512_mul_pd(vr2n_c, viv)), v0),
        _mm512_min_pd(v1, vc2));
    out_r2m_cut = _mm512_mul_pd(vr2n_cut, viv);
    out_cut_q2 = _mm512_min_pd(
        _mm512_max_pd(_mm512_fmadd_pd(vccut2, vpu_cut, out_r2m_cut), v0),
        _mm512_min_pd(v1, vccut2));
    const __m512d vB2_cut = _mm512_mul_pd(
        _mm512_fmadd_pd(_mm512_set1_pd(phi_val), vk2_cut, v1), vpmf_cut);
    out_r1m_cut = _mm512_sub_pd(v0, _mm512_mul_pd(vmu_isd, vB2_cut));
}
#endif

inline void nb_boundary_cdf_sf_B(
    int64_t k, double mu, double phi, double& out_f0, double& out_sf0, double& out_B
) {
    if (k < 0) {
        out_f0 = 0.0;
        out_sf0 = 1.0;
        out_B = 0.0;
        return;
    }
    const double kf = static_cast<double>(k);
    if (phi * mu < 1e-8) {
        if (k <= 12 && mu <= 12.0) {
            const double p0 = std::exp(-mu);
            double pmf = p0;
            double f0 = p0;
            for (int64_t j = 1; j <= k; ++j) {
                pmf *= mu / static_cast<double>(j);
                f0 += pmf;
            }
            if (k == 0) {
                out_f0 = p0;
                out_sf0 = std::clamp(-std::expm1(-mu), 0.0, 1.0);
                out_B = p0;
                return;
            }
            if (f0 < 0.75) {
                out_f0 = f0;
                out_sf0 = 1.0 - f0;
                out_B = pmf;
                return;
            }
            double tail = 0.0, term = pmf;
            bool conv = false;
            for (int64_t j = k + 1; j <= k + 28; ++j) {
                term *= mu / static_cast<double>(j);
                tail += term;
                if (term <= 1e-16 * tail) { conv = true; break; }
            }
            if (conv) {
                out_sf0 = std::clamp(tail, 0.0, 1.0);
                out_f0 = std::clamp(1.0 - out_sf0, 0.0, 1.0);
                out_B = pmf;
                return;
            }
        }
        if (mu < kf + 1.0) {
            out_sf0 = gammainc_series(kf + 1.0, mu);
            out_f0 = std::clamp(1.0 - out_sf0, 0.0, 1.0);
        } else {
            out_f0 = gammaincc_cf(kf + 1.0, mu);
            out_sf0 = std::clamp(1.0 - out_f0, 0.0, 1.0);
        }
        const double lpmf = -mu + kf * std::log(mu) - lgamma_exact(kf + 1.0);
        out_B = (lpmf > -740.0) ? std::exp(lpmf) : 0.0;
        return;
    }
    if (k <= 12 && phi >= 1e-6) {
        const double pm = phi * mu;
        const double log_p0 = -std::log1p(pm) / phi;
        if (log_p0 > -20.0) {
            const double p0 = std::exp(log_p0);
            if (k == 0) {
                out_f0 = p0;
                out_sf0 = std::clamp(-std::expm1(log_p0), 0.0, 1.0);
                out_B = p0;
                return;
            }
            const double inv_denom = 1.0 / (1.0 + pm);
            const double scale = mu * inv_denom;
            double pmf = p0;
            double f0 = p0;
            for (int64_t j = 1; j <= k; ++j) {
                pmf *= (scale * (1.0 + phi * static_cast<double>(j - 1))) / static_cast<double>(j);
                f0 += pmf;
            }
            if (f0 < 0.75) {
                out_f0 = f0;
                out_sf0 = 1.0 - f0;
                out_B = (1.0 + phi * kf) * pmf;
                return;
            }
            double tail = 0.0, term = pmf;
            bool conv = false;
            for (int64_t j = k + 1; j <= k + 28; ++j) {
                term *= (scale * (1.0 + phi * static_cast<double>(j - 1))) / static_cast<double>(j);
                tail += term;
                if (term <= 1e-16 * tail) { conv = true; break; }
            }
            if (conv) {
                out_sf0 = std::clamp(tail, 0.0, 1.0);
                out_f0 = std::clamp(1.0 - out_sf0, 0.0, 1.0);
                out_B = (1.0 + phi * kf) * pmf;
                return;
            }
        }
    }
    // Normalize adjacent probabilities around the mode in the near-Poisson
    // regime where even long-double gamma differences lose precision.
    if (phi < 1e-6 && mu <= 1e8) {
        const auto mode = static_cast<int64_t>(std::floor(mu * (1-phi)));
        double total = 1., lower = mode <= k, upper = mode > k, mass = mode == k;
        for (int direction : {-1, 1}) {
            double w = 1.;
            for (int64_t i = mode; direction > 0 || i > 0; ) {
                const int64_t j = direction > 0 ? i : i-1;
                const double ratio = (mu/(j+1)) * ((1+phi*j)/(1+phi*mu));
                w *= direction > 0 ? ratio : 1/ratio;
                i += direction;
                total += w;
                (i <= k ? lower : upper) += w;
                if (i == k) mass = w;
                if (w < 1e-20) break;
            }
        }
        out_f0 = lower/total;
        out_sf0 = upper/total;
        out_B = (1+phi*k)*mass/total;
        return;
    }
    const double theta = 1.0 / phi;
    const double denom = 1.0 + phi * mu;
    if (k <= 16) {
        const double pm = phi * mu;
        const double log_p0 = -std::log1p(pm) * theta;
        if (log_p0 > -40.0) {
            const double p0 = std::exp(log_p0);
            const double om_p0 = -std::expm1(log_p0);
            const double mu_inv_d = mu / denom;
            double pj = p0;
            double sum_pos = 0.0;
            for (int64_t j = 1; j <= k; ++j) {
                pj *= mu_inv_d * ((1.0 + phi * static_cast<double>(j - 1)) / static_cast<double>(j));
                sum_pos += pj;
            }
            const double sf_est = om_p0 - sum_pos;
            if (sf_est >= 1e-2 * om_p0) {
                out_f0 = std::clamp(p0 + sum_pos, 0.0, 1.0);
                out_sf0 = std::clamp(sf_est, 0.0, 1.0);
                out_B = (1.0 + phi * kf) * pj;
                return;
            }
        }
    }
    const double p = 1.0 / denom;
    // Direct q = mu / (theta + mu) = (phi * mu) / (1 + phi * mu) avoids 1 - p cancellation!
    const double q = (phi * mu) / denom;
    betainc_both(theta, kf + 1.0, p, q, out_f0, out_sf0);
    const double log_p = -std::log1p(phi * mu);
    const double log_q = std::log(std::max(q, 1e-300));
    const long double lg =
        lgammal_exact(static_cast<long double>(kf) + static_cast<long double>(theta)) -
        lgammal_exact(static_cast<long double>(kf) + 1.0L) -
        lgammal_exact(static_cast<long double>(theta));
    const double lpmf = static_cast<double>(lg) + theta * log_p + kf * log_q;
    const double pmf = (lpmf > -740.0) ? std::exp(lpmf) : 0.0;
    out_B = (1.0 + phi * kf) * pmf;
}

// Exact cancellation-free NB Huber moments (unfloored mathematical values):
//   out_a   = E[psi_c(r)]
//   out_m   = E[psi_c(r) * r]  in [0, 1]
//   out_q2  = E[psi_c(r)^2]    in [0, 1]
//   out_r1m = E[r * 1_{|r|<=c}]
//   out_r2m = E[r^2 * 1_{|r|<=c}]
//   out_m3  = E[psi_c(r)^2 * r]
inline void nb_huber_moments_ext_scalar(
    double mu_in, double phi_in, double c,
    double& out_a, double& out_m, double& out_q2,
    double& out_r1m, double& out_r2m, double& out_m3,
    bool fast_small_k = false
) {
    if (std::isnan(mu_in) || std::isnan(phi_in) || std::isnan(c)) {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        out_a = out_m = out_q2 = out_r1m = out_r2m = out_m3 = qnan;
        return;
    }
    if (c <= 0.0 || mu_in <= 0.0) {
        out_a = out_m = out_q2 = out_r1m = out_r2m = out_m3 = 0.0;
        return;
    }
    const double mu = std::max(mu_in, 1e-300);
    const double phi = std::max(phi_in, 0.0);
    const double pm = phi * mu;
    const double denom = 1.0 + pm;
    const double v = mu + phi * mu * mu;
    const double sd = std::sqrt(v);

    if (!std::isfinite(c)) {
        out_a = 0.0;
        out_m = 1.0;
        out_q2 = 1.0;
        out_r1m = 0.0;
        out_r2m = 1.0;
        out_m3 = (1.0 + 2.0 * pm) / sd;
        return;
    }

    const double lo_d = mu - c * sd;
    const double hi_d = mu + c * sd;
    const double q2_cap = std::min(1.0, c * c);
    const double m_cap = std::min(1.0, c);

    // Exact closed-form j2 == 0 branch for ultra-low single-cell mu (every positive count Y >= 1 clips!):
    // Zero betainc, zero LUT error amplification, single transcendental via expm1/exp when fast_small_k!
    if (hi_d < 1.0) {
        double p0, p_u;
        if (fast_small_k) {
            const double inv_phi = (pm > 1e-8) ? (1.0 / phi) : 0.0;
            const double log_p0 = nb_log_p0_exact(mu, inv_phi, pm);
            nb_p0_and_comp(log_p0, p0, p_u);
        } else {
            const double log_p0 = (pm > 1e-15) ? (-std::log1p(pm) / phi) : (-mu);
            p0 = std::exp(log_p0);
            p_u = std::clamp(-std::expm1(log_p0), 0.0, 1.0);
        }
        const double r0_abs = mu / sd;
        if (lo_d <= 0.0) {
            const double r0_sq = (mu * mu) / v;
            out_r1m = -p0 * r0_abs;
            out_r2m = p0 * r0_sq;
            out_a = out_r1m + c * p_u;
            out_q2 = std::clamp(out_r2m + (c * c) * p_u, 0.0, q2_cap);
            out_m = std::clamp(out_r2m + c * p0 * r0_abs, 0.0, m_cap);
            out_m3 = (c * c) * r0_abs * p0 - p0 * (r0_sq * r0_abs);
        } else {
            out_r1m = 0.0;
            out_r2m = 0.0;
            out_a = c * (p_u - p0);
            out_q2 = q2_cap;
            out_m = std::clamp(2.0 * c * p0 * r0_abs, 0.0, m_cap);
            out_m3 = 0.0;
        }
        return;
    }

    // Exact direct small-k NB PMF recurrence for lo <= 0 and 1 <= hi <= 12 (covers >95% of scRNA-seq entries!):
    // Zero betainc, zero tail-sum loop, zero divisions in the k-loop, < 7e-14 max error vs 80-bit long double.
    // Enabled when fast_moments=True; preserves 0.00e+00 bit-parity with quickmaffs_core.cpp when fast_moments=False.
    if (fast_small_k && lo_d <= 0.0 && hi_d < 13.0) {
        const int64_t k2 = static_cast<int64_t>(hi_d);
        const double inv_phi = (pm > 1e-8) ? (1.0 / phi) : 0.0;
        const double log_p0 = nb_log_p0_exact(mu, inv_phi, pm);
        double p0, p_u;
        nb_p0_and_comp(log_p0, p0, p_u);
        const double step_base = mu / denom;
        const double inv_sd = 1.0 / sd;
        const double r0 = -mu * inv_sd;
        double pmf = p0;
        double r2m = (r0 * r0) * p0;
        double r3m = (r0 * r0 * r0) * p0;
        for (int64_t k = 1; k <= k2; ++k) {
            pmf *= (1.0 + phi * static_cast<double>(k - 1)) * SMALL_K_INV[k] * step_base;
            p_u -= pmf;
            const double rk = (static_cast<double>(k) - mu) * inv_sd;
            const double r2p = (rk * rk) * pmf;
            r2m += r2p;
            r3m += r2p * rk;
        }
        p_u = std::clamp(p_u, 0.0, 1.0);
        const double B2 = (1.0 + phi * static_cast<double>(k2)) * pmf;
        const double mu_B2_sd = (mu * inv_sd) * B2;
        out_r1m = -mu_B2_sd;
        out_a = c * p_u - mu_B2_sd;
        out_r2m = r2m;
        out_q2 = std::clamp((c * c) * p_u + r2m, 0.0, q2_cap);
        out_m = std::clamp(c * mu_B2_sd + r2m, 0.0, m_cap);
        out_m3 = (c * c) * mu_B2_sd + r3m;
        return;
    }

    const double gam1 = (1.0 + 2.0 * pm) / sd;

    // Guard large finite boundaries exceeding exact int64/f64 integer representability (e.g. c=1e19 or mu=1e16)
    const bool continuum = mu > 1e8;
    if (!std::isfinite(hi_d) || hi_d > 1e15 || continuum) {
        if (mu > 1e12 || continuum) {
            if (phi >= 1e-8) {
                const double th = 1.0 / phi;
                const double sd_g = std::sqrt(phi);
                const double g1 = 2.0 * sd_g;
                const double x1 = std::max(0.0, 1.0 - c * sd_g);
                const double x2 = 1.0 + c * sd_g;
                auto eval_B = [&](double x) -> double {
                    if (!(x > 0.0) || !std::isfinite(x)) return 0.0;
                    const double lp = th * std::log(th) - lgamma_exact(th) + th * std::log(x) - th * x;
                    return (lp > -740.0) ? std::exp(lp) : 0.0;
                };
                const double p_l = (x1 > 0.0) ? gammainc_p(th, th * x1) : 0.0;
                const double p_u = std::isfinite(x2) ? gammaincc_q(th, th * x2) : 0.0;
                const double p_m = std::clamp(1.0 - p_l - p_u, 0.0, 1.0);
                const double B1 = eval_B(x1);
                const double B2 = eval_B(x2);
                out_r1m = sd_g * (B1 - B2);
                out_a = c * (p_u - p_l) + out_r1m;
                out_r2m = std::max(0.0, p_m + (phi + x1 - 1.0) * B1 - (phi + x2 - 1.0) * B2);
                out_q2 = std::clamp((c * c) * (p_l + p_u) + out_r2m, 0.0, q2_cap);
                out_m = std::clamp(c * sd_g * (B1 + B2) + out_r2m, out_q2, m_cap);
                const double t3_1 = (x1 > 0.0)
                    ? ((2.0 * phi * sd_g + ((x1 - 1.0) * (x1 - 1.0)) / sd_g + 2.0 * x1 * sd_g) * B1) : 0.0;
                const double t3_2 = (2.0 * phi * sd_g + ((x2 - 1.0) * (x2 - 1.0)) / sd_g + 2.0 * x2 * sd_g) * B2;
                out_m3 = (c * c) * sd_g * (B2 - B1) + g1 * p_m - t3_2 + t3_1;
                return;
            } else {
                const double inv_s2 = 0.70710678118654752440;
                const double tail = std::erfc(c * inv_s2);
                out_a = 0.0;
                out_r1m = 0.0;
                out_r2m = gammainc_p(1.5, 0.5 * c * c);
                out_q2 = std::clamp(out_r2m + (c * c) * tail, 0.0, q2_cap);
                out_m = std::clamp(std::erf(c * inv_s2), out_q2, m_cap);
                out_m3 = 0.0;
                return;
            }
        }
        if (lo_d <= 0.0 || lo_d > 1e15) {
            out_a = 0.0;
            out_q2 = q2_cap;
            out_m = m_cap;
            out_r1m = 0.0;
            out_r2m = std::min(1.0, q2_cap);
            out_m3 = gam1;
            return;
        }
        const int64_t k1 = static_cast<int64_t>(std::ceil(lo_d)) - 1;
        double f0_1 = 0.0, sf0_1 = 1.0, B1 = 0.0;
        nb_boundary_cdf_sf_B(k1, mu, phi, f0_1, sf0_1, B1);
        const double p_l = f0_1;
        const double p_m = sf0_1;
        out_r1m = (mu / sd) * B1;
        out_a = -c * p_l + out_r1m;
        const double k1f = (k1 >= 0) ? static_cast<double>(k1) : 0.0;
        const double t2_1 = (k1 >= 0) ? ((1.0 + mu * (k1f - mu) / v) * B1) : 0.0;
        out_r2m = std::max(0.0, p_m + t2_1);
        out_q2 = std::clamp((c * c) * p_l + out_r2m, 0.0, q2_cap);
        out_m = std::clamp(c * (mu / sd) * B1 + out_r2m, 0.0, m_cap);
        const double t3_1 = (k1 >= 0) ? ((gam1 + (mu / sd) * (((k1f - mu) * (k1f - mu)) / v) + 2.0 * k1f / sd) * B1) : 0.0;
        out_m3 = -(c * c) * (mu / sd) * B1 + gam1 * p_m + t3_1;
        return;
    }

    const int64_t k2 = static_cast<int64_t>(std::floor(hi_d));
    const int64_t j1 = (lo_d > 0.0) ? static_cast<int64_t>(std::ceil(lo_d)) : 0;
    const int64_t k1 = j1 - 1;

    double f0_2 = 0.0, sf0_2 = 1.0, B2 = 0.0;
    nb_boundary_cdf_sf_B(k2, mu, phi, f0_2, sf0_2, B2);

    double f0_1 = 0.0, sf0_1 = 1.0, B1 = 0.0;
    if (k1 >= 0) {
        nb_boundary_cdf_sf_B(k1, mu, phi, f0_1, sf0_1, B1);
    }

    if (k1 < 0 && sf0_2 == 0.0 && B2 == 0.0) {
        out_a = 0.0;
        out_m = m_cap;
        out_q2 = q2_cap;
        out_r1m = 0.0;
        out_r2m = std::min(1.0, q2_cap);
        out_m3 = gam1;
        return;
    }

    const double p_l = f0_1;
    const double p_u = sf0_2;
    const double p_m = std::clamp(f0_2 - f0_1, 0.0, 1.0);

    out_r1m = (mu / sd) * (B1 - B2);
    out_a = c * (p_u - p_l) + out_r1m;

    const double k2f = static_cast<double>(k2);
    const double k1f = (k1 >= 0) ? static_cast<double>(k1) : 0.0;
    const double t2_2 = (1.0 + mu * (k2f - mu) / v) * B2;
    const double t2_1 = (k1 >= 0) ? ((1.0 + mu * (k1f - mu) / v) * B1) : 0.0;
    out_r2m = std::max(0.0, p_m - t2_2 + t2_1);

    out_q2 = std::clamp((c * c) * (p_l + p_u) + out_r2m, 0.0, q2_cap);
    out_m = std::clamp(c * (mu / sd) * (B1 + B2) + out_r2m, 0.0, m_cap);

    const double t3_2 = (gam1 + (mu / sd) * (((k2f - mu) * (k2f - mu)) / v) + 2.0 * k2f / sd) * B2;
    const double t3_1 = (k1 >= 0) ? ((gam1 + (mu / sd) * (((k1f - mu) * (k1f - mu)) / v) + 2.0 * k1f / sd) * B1) : 0.0;
    out_m3 = (c * c) * (mu / sd) * (B2 - B1) + gam1 * p_m - t3_2 + t3_1;
}

inline void nb_huber_moments_scalar(
    double mu_in, double phi_in, double c, double& out_a, double& out_m, double& out_q2,
    bool fast_small_k = false
) {
    double r1m, r2m, m3;
    nb_huber_moments_ext_scalar(mu_in, phi_in, c, out_a, out_m, out_q2, r1m, r2m, m3, fast_small_k);
}

// Lean exact specialization computing only (a, m) for IRLS with hoisted inv_phi and precomputed v/sd.
inline void nb_huber_am_precomp(
    double mu, double phi, double inv_phi, double c,
    double pm, double inv_denom, double v, double sd, double inv_sd,
    double& out_a, double& out_m
) {
    const double c_sd = c * sd;
    const double lo_d = mu - c_sd;
    const double hi_d = mu + c_sd;
    if (hi_d < 1.0) {
        const double log_p0 = nb_log_p0_exact(mu, inv_phi, pm);
        double p0, p_u;
        nb_p0_and_comp(log_p0, p0, p_u);
        const double r0_abs = mu * inv_sd;
        const double m_cap = std::min(1.0, c);
        if (lo_d <= 0.0) {
            const double r0_sq = (mu * mu) / v;
            out_a = -p0 * r0_abs + c * p_u;
            out_m = std::clamp(p0 * r0_sq + c * p0 * r0_abs, 0.0, m_cap);
        } else {
            out_a = c * (p_u - p0);
            out_m = std::clamp(2.0 * c * p0 * r0_abs, 0.0, m_cap);
        }
        return;
    }
    if (lo_d <= 0.0 && hi_d < 13.0) {
        const int64_t k2 = static_cast<int64_t>(hi_d);
        const double log_p0 = nb_log_p0_exact(mu, inv_phi, pm);
        double p0, p_u;
        nb_p0_and_comp(log_p0, p0, p_u);
        const double step_base = mu * inv_denom;
        double pmf = p0;
        double r2m_num = (mu * mu) * p0;
        for (int64_t k = 1; k <= k2; ++k) {
            pmf *= (1.0 + phi * static_cast<double>(k - 1)) * SMALL_K_INV[k] * step_base;
            p_u -= pmf;
            const double dk = static_cast<double>(k) - mu;
            r2m_num += (dk * dk) * pmf;
        }
        p_u = std::clamp(p_u, 0.0, 1.0);
        const double B2 = (1.0 + phi * static_cast<double>(k2)) * pmf;
        const double mu_B2_sd = (mu * inv_sd) * B2;
        out_a = c * p_u - mu_B2_sd;
        out_m = std::clamp(c * mu_B2_sd + r2m_num / v, 0.0, std::min(1.0, c));
        return;
    }
    double q2_unused;
    nb_huber_moments_scalar(mu, phi, c, out_a, out_m, q2_unused);
}

// Lean exact specialization computing only q2 for dispersion solver eval_u with hoisted inv_phi and precomputed inv_v.
inline double nb_huber_q2_precomp(
    double mu, double phi, double inv_phi, double c, double c2,
    double pm, double inv_denom, double sd, double inv_v
) {
    const double c_sd = c * sd;
    const double lo_d = mu - c_sd;
    const double hi_d = mu + c_sd;
    if (hi_d < 1.0) {
        const double log_p0 = nb_log_p0_exact(mu, inv_phi, pm);
        double p0, p_u;
        nb_p0_and_comp(log_p0, p0, p_u);
        const double q2_cap = std::min(1.0, c2);
        if (lo_d <= 0.0) {
            return std::clamp(p0 * ((mu * mu) * inv_v) + c2 * p_u, 0.0, q2_cap);
        }
        return q2_cap;
    }
    if (lo_d <= 0.0 && hi_d < 13.0) {
        const int64_t k2 = static_cast<int64_t>(hi_d);
        const double log_p0 = nb_log_p0_exact(mu, inv_phi, pm);
        double p0, p_u;
        nb_p0_and_comp(log_p0, p0, p_u);
        const double step_base = mu * inv_denom;
        double pmf = p0;
        double r2m_num = (mu * mu) * p0;
        for (int64_t k = 1; k <= k2; ++k) {
            pmf *= (1.0 + phi * static_cast<double>(k - 1)) * SMALL_K_INV[k] * step_base;
            p_u -= pmf;
            const double dk = static_cast<double>(k) - mu;
            r2m_num += (dk * dk) * pmf;
        }
        p_u = std::clamp(p_u, 0.0, 1.0);
        return std::clamp(c2 * p_u + r2m_num * inv_v, 0.0, std::min(1.0, c2));
    }
    double a_u, m_u, q2_u;
    nb_huber_moments_scalar(mu, phi, c, a_u, m_u, q2_u);
    return q2_u;
}

// Cache-resident 2D bilinear LUT for exact NB Huber moments on mu in [1.5, 8.88e6], phi in [1e-4, 20].
// Falls back to exact betainc (and exact closed-form j2==0 for hi_d < 1) for mu < 1.5 or out-of-range inputs.
struct HuberMomentLut {
    static constexpr size_t NU = 384;
    static constexpr size_t NP = 96;
    static constexpr double MU_MIN_VALID = 1.5;
    static constexpr double LOG_MU_MIN = 0.4054651081081644;  // ln(1.5)
    static constexpr double LOG_MU_MAX = 16.0;                // exp(16) ~= 8,886,110
    static constexpr double MU_MAX_VALID = 8.5e6;
    static constexpr double LOG_PHI_MIN = -9.210340371976184; // ln(1e-4)
    static constexpr double LOG_PHI_MAX = 2.995732273553991;  // ln(20.0)
    static constexpr double INV_DU = static_cast<double>(NU - 1) / (LOG_MU_MAX - LOG_MU_MIN);
    static constexpr double INV_DP = static_cast<double>(NP - 1) / (LOG_PHI_MAX - LOG_PHI_MIN);

    double c_val;
    bool enabled;
    std::vector<double> tab_a;
    std::vector<double> tab_m;
    std::vector<double> tab_q2;
    std::vector<double> tab_r1m;
    std::vector<double> tab_r2m;
    std::vector<double> tab_m3;

    HuberMomentLut(double c, bool enable, [[maybe_unused]] int eff_threads)
        : c_val(c), enabled(enable && std::isfinite(c) && c > 0.0 && c < 1e6) {
        if (!enabled) return;
        tab_a.resize(NU * NP);
        tab_m.resize(NU * NP);
        tab_q2.resize(NU * NP);
        tab_r1m.resize(NU * NP);
        tab_r2m.resize(NU * NP);
        tab_m3.resize(NU * NP);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(eff_threads)
#endif
        for (size_t iu = 0; iu < NU; ++iu) {
            const double lmu = LOG_MU_MIN + static_cast<double>(iu) / INV_DU;
            const double mu = std::exp(lmu);
            for (size_t ip = 0; ip < NP; ++ip) {
                const double lphi = LOG_PHI_MIN + static_cast<double>(ip) / INV_DP;
                const double phi = std::exp(lphi);
                const size_t idx = iu * NP + ip;
                nb_huber_moments_ext_scalar(
                    mu, phi, c_val,
                    tab_a[idx], tab_m[idx], tab_q2[idx],
                    tab_r1m[idx], tab_r2m[idx], tab_m3[idx]);
            }
        }
    }

    inline bool precompute_u(double mu, size_t& iu, double& fu) const {
        if (!enabled || !std::isfinite(mu) || mu < MU_MIN_VALID || mu > MU_MAX_VALID) return false;
        const double u = (std::log(mu) - LOG_MU_MIN) * INV_DU;
        iu = std::min<size_t>(static_cast<size_t>(u), NU - 2);
        fu = u - static_cast<double>(iu);
        return true;
    }

    inline bool precompute_p(double phi, size_t& ip, double& fv) const {
        if (!enabled || !std::isfinite(phi) || phi < 1e-4 || phi > 20.0) return false;
        const double v = (std::log(phi) - LOG_PHI_MIN) * INV_DP;
        ip = std::min<size_t>(static_cast<size_t>(v), NP - 2);
        fv = v - static_cast<double>(ip);
        return true;
    }

    QUICKMAFFS_TARGET_CLONES
    static void build_q2_slice_vec(const double* tq, double om_fv, double fv, double* out_slice) {
        for (size_t iu = 0; iu < NU; ++iu) {
            out_slice[iu] = om_fv * tq[iu * NP] + fv * tq[iu * NP + 1];
        }
    }

    inline void build_q2_slice(size_t ip, double fv, double* out_slice) const {
        build_q2_slice_vec(tab_q2.data() + ip, 1.0 - fv, fv, out_slice);
    }

    inline double eval_q2_slice(const double* slice, size_t iu, double fu) const {
        return (1.0 - fu) * slice[iu] + fu * slice[iu + 1];
    }

    inline double eval_q2_cached(size_t iu, double fu, size_t ip, double fv) const {
        const size_t i00 = iu * NP + ip;
        const size_t i10 = i00 + NP;
        const double om_fu = 1.0 - fu;
        const double om_fv = 1.0 - fv;
        return (om_fu * om_fv) * tab_q2[i00] + (om_fu * fv) * tab_q2[i00 + 1] +
               (fu * om_fv) * tab_q2[i10] + (fu * fv) * tab_q2[i10 + 1];
    }

    inline double eval_m_precomp(
        double mu, double phi, double inv_phi,
        double pm, double inv_denom, double v_nb, double sd_nb, double inv_sd
    ) const {
        if (!enabled || mu > 1e8) {
            double a_u, m_u, q2_u;
            eval(mu, phi, a_u, m_u, q2_u);
            return m_u;
        }
        if (!std::isfinite(mu) || !std::isfinite(phi) ||
            mu < MU_MIN_VALID || mu > MU_MAX_VALID || phi < 1e-4 || phi > 20.0) {
            double a_u, m_u;
            nb_huber_am_precomp(mu, phi, inv_phi, c_val, pm, inv_denom, v_nb, sd_nb, inv_sd, a_u, m_u);
            return m_u;
        }
        const double u = (std::log(mu) - LOG_MU_MIN) * INV_DU;
        const double v = (std::log(phi) - LOG_PHI_MIN) * INV_DP;
        const size_t iu = std::min<size_t>(static_cast<size_t>(u), NU - 2);
        const size_t ip = std::min<size_t>(static_cast<size_t>(v), NP - 2);
        const double fu = u - static_cast<double>(iu);
        const double fv = v - static_cast<double>(ip);
        const double w00 = (1.0 - fu) * (1.0 - fv);
        const double w01 = (1.0 - fu) * fv;
        const double w10 = fu * (1.0 - fv);
        const double w11 = fu * fv;
        const size_t i00 = iu * NP + ip;
        const size_t i10 = i00 + NP;
        return w00 * tab_m[i00] + w01 * tab_m[i00 + 1] + w10 * tab_m[i10] + w11 * tab_m[i10 + 1];
    }

    inline void eval(double mu, double phi, double& a, double& m, double& q2) const {
        if (!enabled || !std::isfinite(mu) || !std::isfinite(phi) ||
            mu < MU_MIN_VALID || mu > MU_MAX_VALID || phi < 1e-4 || phi > 20.0) {
            nb_huber_moments_scalar(mu, mu > 1e8 && phi < 2e-4 ? 0. : phi, c_val, a, m, q2, enabled);
            return;
        }
        const double u = (std::log(mu) - LOG_MU_MIN) * INV_DU;
        const double v = (std::log(phi) - LOG_PHI_MIN) * INV_DP;
        const size_t iu = std::min<size_t>(static_cast<size_t>(u), NU - 2);
        const size_t ip = std::min<size_t>(static_cast<size_t>(v), NP - 2);
        const double fu = u - static_cast<double>(iu);
        const double fv = v - static_cast<double>(ip);
        const double w00 = (1.0 - fu) * (1.0 - fv);
        const double w01 = (1.0 - fu) * fv;
        const double w10 = fu * (1.0 - fv);
        const double w11 = fu * fv;
        const size_t i00 = iu * NP + ip;
        const size_t i01 = i00 + 1;
        const size_t i10 = i00 + NP;
        const size_t i11 = i10 + 1;
        a = w00 * tab_a[i00] + w01 * tab_a[i01] + w10 * tab_a[i10] + w11 * tab_a[i11];
        m = w00 * tab_m[i00] + w01 * tab_m[i01] + w10 * tab_m[i10] + w11 * tab_m[i11];
        q2 = w00 * tab_q2[i00] + w01 * tab_q2[i01] + w10 * tab_q2[i10] + w11 * tab_q2[i11];
    }

    inline void eval_am_precomp(
        double mu, double phi, double inv_phi,
        double pm, double inv_denom, double v_nb, double sd_nb, double inv_sd,
        double& a, double& m
    ) const {
        if (!enabled || mu > 1e8) {
            double q2_unused;
            eval(mu, phi, a, m, q2_unused);
            return;
        }
        if (!std::isfinite(mu) || !std::isfinite(phi) ||
            mu < MU_MIN_VALID || mu > MU_MAX_VALID || phi < 1e-4 || phi > 20.0) {
            nb_huber_am_precomp(mu, phi, inv_phi, c_val, pm, inv_denom, v_nb, sd_nb, inv_sd, a, m);
            return;
        }
        const double u = (std::log(mu) - LOG_MU_MIN) * INV_DU;
        const double v = (std::log(phi) - LOG_PHI_MIN) * INV_DP;
        const size_t iu = std::min<size_t>(static_cast<size_t>(u), NU - 2);
        const size_t ip = std::min<size_t>(static_cast<size_t>(v), NP - 2);
        const double fu = u - static_cast<double>(iu);
        const double fv = v - static_cast<double>(ip);
        const double w00 = (1.0 - fu) * (1.0 - fv);
        const double w01 = (1.0 - fu) * fv;
        const double w10 = fu * (1.0 - fv);
        const double w11 = fu * fv;
        const size_t i00 = iu * NP + ip;
        const size_t i01 = i00 + 1;
        const size_t i10 = i00 + NP;
        const size_t i11 = i10 + 1;
        a = w00 * tab_a[i00] + w01 * tab_a[i01] + w10 * tab_a[i10] + w11 * tab_a[i11];
        m = w00 * tab_m[i00] + w01 * tab_m[i01] + w10 * tab_m[i10] + w11 * tab_m[i11];
    }

    inline void eval_ext(
        double mu, double phi,
        double& a, double& m, double& q2, double& r1m, double& r2m, double& m3
    ) const {
        if (!enabled || !std::isfinite(mu) || !std::isfinite(phi) ||
            mu < MU_MIN_VALID || mu > MU_MAX_VALID || phi < 1e-4 || phi > 20.0) {
            nb_huber_moments_ext_scalar(mu, mu > 1e8 && phi < 2e-4 ? 0. : phi, c_val, a, m, q2, r1m, r2m, m3, enabled);
            return;
        }
        const double u = (std::log(mu) - LOG_MU_MIN) * INV_DU;
        const double v = (std::log(phi) - LOG_PHI_MIN) * INV_DP;
        const size_t iu = std::min<size_t>(static_cast<size_t>(u), NU - 2);
        const size_t ip = std::min<size_t>(static_cast<size_t>(v), NP - 2);
        const double fu = u - static_cast<double>(iu);
        const double fv = v - static_cast<double>(ip);
        const double w00 = (1.0 - fu) * (1.0 - fv);
        const double w01 = (1.0 - fu) * fv;
        const double w10 = fu * (1.0 - fv);
        const double w11 = fu * fv;
        const size_t i00 = iu * NP + ip;
        const size_t i01 = i00 + 1;
        const size_t i10 = i00 + NP;
        const size_t i11 = i10 + 1;
        a = w00 * tab_a[i00] + w01 * tab_a[i01] + w10 * tab_a[i10] + w11 * tab_a[i11];
        m = w00 * tab_m[i00] + w01 * tab_m[i01] + w10 * tab_m[i10] + w11 * tab_m[i11];
        q2 = w00 * tab_q2[i00] + w01 * tab_q2[i01] + w10 * tab_q2[i10] + w11 * tab_q2[i11];
        r1m = w00 * tab_r1m[i00] + w01 * tab_r1m[i01] + w10 * tab_r1m[i10] + w11 * tab_r1m[i11];
        r2m = w00 * tab_r2m[i00] + w01 * tab_r2m[i01] + w10 * tab_r2m[i10] + w11 * tab_r2m[i11];
        m3 = w00 * tab_m3[i00] + w01 * tab_m3[i01] + w10 * tab_m3[i10] + w11 * tab_m3[i11];
    }
};

inline double median_vec(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    const size_t n = v.size();
    const size_t mid = n / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    const double hi = v[mid];
    if (n % 2 == 1) return hi;
    const double lo = *std::max_element(v.begin(), v.begin() + mid);
    return 0.5 * (lo + hi);
}

void solve_spd_with_ridge(
    const double* a, const double* b, size_t f, double ridge,
    std::vector<double>& l, std::vector<double>& y, std::vector<double>& x_out
) {
    double reg = ridge;
    for (int attempt = 0; attempt < 8; ++attempt) {
        std::fill(l.begin(), l.end(), 0.0);
        bool ok = true;
        for (size_t i = 0; i < f; ++i) {
            for (size_t j = 0; j <= i; ++j) {
                double sum = a[i * f + j] + (i == j ? reg : 0.0);
                for (size_t k = 0; k < j; ++k) sum -= l[i * f + k] * l[j * f + k];
                if (i == j) {
                    if (sum <= 1e-15 || !std::isfinite(sum)) {
                        ok = false;
                        break;
                    }
                    l[i * f + j] = std::sqrt(sum);
                } else {
                    l[i * f + j] = sum / l[j * f + j];
                }
            }
            if (!ok) break;
        }
        if (ok) {
            for (size_t i = 0; i < f; ++i) {
                double sum = b[i];
                for (size_t k = 0; k < i; ++k) sum -= l[i * f + k] * y[k];
                y[i] = sum / l[i * f + i];
            }
            for (size_t ii = f; ii-- > 0;) {
                double sum = y[ii];
                for (size_t k = ii + 1; k < f; ++k) sum -= l[k * f + ii] * x_out[k];
                x_out[ii] = sum / l[ii * f + ii];
            }
            return;
        }
        reg = (reg <= 0.0) ? 1e-8 : reg * 100.0;
    }
    std::fill(x_out.begin(), x_out.end(), 0.0);
}

#include "quickmaffs_eb.hpp"

void invert_spd_with_ridge(
    const double* a, size_t f, double ridge,
    std::vector<double>& l, std::vector<double>& linv, std::vector<double>& inv_out
) {
    double reg = ridge;
    for (int attempt = 0; attempt < 8; ++attempt) {
        std::fill(l.begin(), l.end(), 0.0);
        bool ok = true;
        for (size_t i = 0; i < f; ++i) {
            for (size_t j = 0; j <= i; ++j) {
                double sum = a[i * f + j] + (i == j ? reg : 0.0);
                for (size_t k = 0; k < j; ++k) sum -= l[i * f + k] * l[j * f + k];
                if (i == j) {
                    if (sum <= 1e-15 || !std::isfinite(sum)) {
                        ok = false;
                        break;
                    }
                    l[i * f + j] = std::sqrt(sum);
                } else {
                    l[i * f + j] = sum / l[j * f + j];
                }
            }
            if (!ok) break;
        }
        if (ok) {
            std::fill(linv.begin(), linv.end(), 0.0);
            for (size_t i = 0; i < f; ++i) {
                linv[i * f + i] = 1.0 / l[i * f + i];
                for (size_t j = i + 1; j < f; ++j) {
                    double sum = 0.0;
                    for (size_t k = i; k < j; ++k) sum -= l[j * f + k] * linv[k * f + i];
                    linv[j * f + i] = sum / l[j * f + j];
                }
            }
            for (size_t i = 0; i < f; ++i) {
                for (size_t j = 0; j <= i; ++j) {
                    double sum = 0.0;
                    for (size_t k = i; k < f; ++k) sum += linv[k * f + i] * linv[k * f + j];
                    inv_out[i * f + j] = sum;
                    inv_out[j * f + i] = sum;
                }
            }
            return;
        }
        reg = (reg <= 0.0) ? 1e-8 : reg * 100.0;
    }
    std::fill(inv_out.begin(), inv_out.end(), 0.0);
    for (size_t i = 0; i < f; ++i) inv_out[i * f + i] = 1.0;
}

bool solve_linear_pp(
    const double* mat, const double* rhs, size_t f,
    std::vector<double>& aug_m, std::vector<double>& aug_b, std::vector<double>& x_out
) {
    aug_m.assign(mat, mat + f * f);
    aug_b.assign(rhs, rhs + f);
    double max_entry = 0.0;
    for (double val : aug_m) {
        if (!std::isfinite(val)) return false;
        max_entry = std::max(max_entry, std::abs(val));
    }
    if (max_entry <= 1e-30) return false;
    const double piv_tol = 1e-12 * max_entry;

    for (size_t k = 0; k < f; ++k) {
        size_t piv_row = k;
        double piv_abs = std::abs(aug_m[k * f + k]);
        for (size_t r = k + 1; r < f; ++r) {
            const double v = std::abs(aug_m[r * f + k]);
            if (v > piv_abs) {
                piv_abs = v;
                piv_row = r;
            }
        }
        if (piv_abs <= piv_tol || !std::isfinite(piv_abs)) return false;
        if (piv_row != k) {
            for (size_t c = k; c < f; ++c) {
                std::swap(aug_m[k * f + c], aug_m[piv_row * f + c]);
            }
            std::swap(aug_b[k], aug_b[piv_row]);
        }
        const double inv_piv = 1.0 / aug_m[k * f + k];
        for (size_t r = k + 1; r < f; ++r) {
            const double factor = aug_m[r * f + k] * inv_piv;
            aug_m[r * f + k] = 0.0;
            for (size_t c = k + 1; c < f; ++c) {
                aug_m[r * f + c] -= factor * aug_m[k * f + c];
            }
            aug_b[r] -= factor * aug_b[k];
        }
    }
    x_out.resize(f);
    for (size_t ii = f; ii-- > 0;) {
        double sum = aug_b[ii];
        for (size_t c = ii + 1; c < f; ++c) sum -= aug_m[ii * f + c] * x_out[c];
        const double xi = sum / aug_m[ii * f + ii];
        if (!std::isfinite(xi)) return false;
        x_out[ii] = xi;
    }
    return true;
}

// Exact eigendecomposition of an F x F symmetric matrix A = Q diag(eig) Q^T.
// Q is stored row-major (Q[r * f + c] = row r of eigenvector c). Scale-invariant cyclic Jacobi.
inline void symmetric_eigh(
    const double* mat, size_t f,
    std::vector<double>& work, std::vector<double>& eig, std::vector<double>& q_mat
) {
    eig.resize(f);
    q_mat.assign(f * f, 0.0);
    for (size_t i = 0; i < f; ++i) q_mat[i * f + i] = 1.0;
    if (f == 0) return;
    if (f == 1) {
        eig[0] = mat[0];
        return;
    }
    if (f == 2) {
        const double a = mat[0];
        const double b = 0.5 * (mat[1] + mat[2]);
        const double d = mat[3];
        if (std::abs(b) <= 1e-15 * std::max(std::abs(a) + std::abs(d), 1e-300)) {
            eig[0] = a;
            eig[1] = d;
            return;
        }
        const double tau = (d - a) / (2.0 * b);
        const double t = (tau >= 0.0)
            ? (1.0 / (tau + std::hypot(1.0, tau)))
            : (-1.0 / (-tau + std::hypot(1.0, tau)));
        const double c = 1.0 / std::hypot(1.0, t);
        const double s = t * c;
        eig[0] = a - t * b;
        eig[1] = d + t * b;
        q_mat[0] = c;  q_mat[1] = s;
        q_mat[2] = -s; q_mat[3] = c;
        return;
    }
    double scale = 0.0;
    for (size_t i = 0; i < f * f; ++i) scale = std::max(scale, std::abs(mat[i]));
    if (!(scale > 0.0) || !std::isfinite(scale)) {
        std::fill(eig.begin(), eig.end(), 0.0);
        return;
    }
    const double inv_scale = 1.0 / scale;
    work.resize(f * f);
    for (size_t r = 0; r < f; ++r) {
        work[r * f + r] = mat[r * f + r] * inv_scale;
        for (size_t c = r + 1; c < f; ++c) {
            const double v = 0.5 * (mat[r * f + c] + mat[c * f + r]) * inv_scale;
            work[r * f + c] = v;
            work[c * f + r] = v;
        }
    }
    for (int sweep = 0; sweep < 60; ++sweep) {
        double max_off = 0.0;
        for (size_t p = 0; p < f; ++p) {
            for (size_t q = p + 1; q < f; ++q) {
                const double apq = work[p * f + q];
                max_off = std::max(max_off, std::abs(apq));
                if (std::abs(apq) <= 1e-15) continue;
                const double app = work[p * f + p];
                const double aqq = work[q * f + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::hypot(1.0, tau)))
                    : (-1.0 / (-tau + std::hypot(1.0, tau)));
                const double c = 1.0 / std::hypot(1.0, t);
                const double s = t * c;
                work[p * f + p] = app - t * apq;
                work[q * f + q] = aqq + t * apq;
                work[p * f + q] = 0.0;
                work[q * f + p] = 0.0;
                for (size_t r = 0; r < f; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = work[r * f + p];
                    const double arq = work[r * f + q];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    work[r * f + p] = nrp;
                    work[p * f + r] = nrp;
                    work[r * f + q] = nrq;
                    work[q * f + r] = nrq;
                }
                for (size_t r = 0; r < f; ++r) {
                    const double qrp = q_mat[r * f + p];
                    const double qrq = q_mat[r * f + q];
                    q_mat[r * f + p] = c * qrp - s * qrq;
                    q_mat[r * f + q] = s * qrp + c * qrq;
                }
            }
        }
        if (max_off <= 1e-15) break;
    }
    for (size_t i = 0; i < f; ++i) eig[i] = work[i * f + i] * scale;
}

void smyth_eb_fit(
    const std::vector<double>& ratio_sm,
    const std::vector<double>& df_eff,
    const std::vector<uint8_t>& use_mask,
    double prior_lo,
    double prior_hi,
    double& out_d0,
    double& out_prior_ratio,
    bool& out_d0_inf
) {
    size_t n_use = 0;
    double sum_e = 0.0;
    double sum_trig = 0.0;
    std::vector<double> e_vals;
    e_vals.reserve(ratio_sm.size());
    for (size_t g = 0; g < ratio_sm.size(); ++g) {
        if (!use_mask[g]) continue;
        const double half_d = 0.5 * std::max(df_eff[g], 1.0);
        const double eg = std::log(ratio_sm[g]) - digamma_exact(half_d) + std::log(half_d);
        e_vals.push_back(eg);
        sum_e += eg;
        sum_trig += trigamma_exact(half_d);
        ++n_use;
    }
    if (n_use < 2) {
        out_d0 = 1e6;
        out_prior_ratio = 1.0;
        out_d0_inf = true;
        return;
    }
    const double inv_nv = 1.0 / static_cast<double>(n_use);
    const double mean_e = sum_e * inv_nv;
    double sum_sq = 0.0;
    for (double eg : e_vals) {
        const double d = eg - mean_e;
        sum_sq += d * d;
    }
    const double var_e = sum_sq / static_cast<double>(n_use - 1);
    const double exp_var = sum_trig * inv_nv;
    const double excess_var = var_e - exp_var;

    if (excess_var <= 2e-6) {
        out_d0_inf = true;
        out_d0 = 1e6;
        out_prior_ratio = std::clamp(std::exp(mean_e), prior_lo, prior_hi);
        return;
    }

    out_d0_inf = false;
    constexpr double D0_MIN = 1e-3;
    constexpr double D0_MAX = 1e6;
    if (trigamma_exact(0.5 * D0_MIN) <= excess_var) {
        out_d0 = D0_MIN;
    } else if (trigamma_exact(0.5 * D0_MAX) >= excess_var) {
        out_d0 = D0_MAX;
    } else {
        double lo_l = std::log(D0_MIN);
        double hi_l = std::log(D0_MAX);
        for (int bi = 0; bi < 48; ++bi) {
            const double mid_l = 0.5 * (lo_l + hi_l);
            const double mid_d = std::exp(mid_l);
            if (trigamma_exact(0.5 * mid_d) > excess_var) {
                lo_l = mid_l;
            } else {
                hi_l = mid_l;
            }
        }
        out_d0 = std::exp(0.5 * (lo_l + hi_l));
    }
    const double half_d0 = 0.5 * out_d0;
    const double log_s0 = mean_e + digamma_exact(half_d0) - std::log(half_d0);
    out_prior_ratio = std::clamp(std::exp(log_s0), prior_lo, prior_hi);
}

std::vector<double> mallows_leverage_weights(const double* x, size_t n, size_t f, size_t& rank,
                                              std::vector<std::vector<double>>& q_cols) {
    q_cols.reserve(f);
    for (size_t col = 0; col < f; ++col) {
        std::vector<double> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = x[i * f + col];
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& q : q_cols) {
                double dot = 0.0;
                for (size_t i = 0; i < n; ++i) dot += q[i] * v[i];
                for (size_t i = 0; i < n; ++i) v[i] -= dot * q[i];
            }
        }
        double norm2 = 0.0;
        for (double val : v) norm2 += val * val;
        if (norm2 > 1e-24) {
            const double inv_norm = 1.0 / std::sqrt(norm2);
            for (double& val : v) val *= inv_norm;
            q_cols.push_back(std::move(v));
        }
    }
    rank = q_cols.size();
    const double thresh =
        std::min(0.5, std::max(3.0 * static_cast<double>(rank) / static_cast<double>(std::max<size_t>(n, 1)), 0.025));
    std::vector<double> h_w(n, 1.0);
    for (size_t i = 0; i < n; ++i) {
        double hii = 0.0;
        for (const auto& q : q_cols) hii += q[i] * q[i];
        if (hii > thresh) h_w[i] = std::sqrt(thresh / std::max(hii, 1e-12));
    }
    return h_w;
}

inline void scatter_csr_row(
    const int64_t* indptr, const int32_t* indices, const double* data,
    size_t g, size_t n, double* y_row, uint8_t* seen, std::vector<int32_t>& touched
) {
    touched.clear();
    const int64_t start = indptr[g];
    const int64_t end = indptr[g + 1];
    for (int64_t p = start; p < end; ++p) {
        const int32_t col = indices[p];
        if (col >= 0 && static_cast<size_t>(col) < n) {
            const size_t c = static_cast<size_t>(col);
            if (!seen[c]) {
                seen[c] = 1;
                touched.push_back(col);
            }
            y_row[c] += data[p];
        }
    }
}

inline void scatter_csr_row_perm(
    const int64_t* indptr, const int32_t* indices, const double* data,
    size_t g, size_t n, const uint32_t* inv_perm,
    double* y_row, uint8_t* seen, std::vector<int32_t>& touched
) {
    if (!inv_perm) {
        scatter_csr_row(indptr, indices, data, g, n, y_row, seen, touched);
        return;
    }
    touched.clear();
    const int64_t start = indptr[g];
    const int64_t end = indptr[g + 1];
    for (int64_t p = start; p < end; ++p) {
        const int32_t col = indices[p];
        if (col >= 0 && static_cast<size_t>(col) < n) {
            const size_t c = static_cast<size_t>(inv_perm[static_cast<size_t>(col)]);
            if (!seen[c]) {
                seen[c] = 1;
                touched.push_back(static_cast<int32_t>(c));
            }
            y_row[c] += data[p];
        }
    }
}

inline void clear_csr_row(double* y_row, uint8_t* seen, const std::vector<int32_t>& touched) {
    for (int32_t col : touched) {
        const size_t c = static_cast<size_t>(col);
        y_row[c] = 0.0;
        seen[c] = 0;
    }
}

inline double disp_c_eff(double mui, double c_disp) {
    // Ensures Y in {0, 1, 2} are unclipped at low single-cell mu so dU_phi/dphi < 0 everywhere!
    return std::max(c_disp, (2.5 - mui) / std::sqrt(mui));
}

struct PhiScratch {
    // Unpartitioned arrays (exact bit-parity path when fast_moments=False)
    std::vector<double> y_loc;
    std::vector<double> mu_loc;
    std::vector<double> c_loc;
    std::vector<double> stud_loc;
    // Partitioned contiguous SoA arrays (fast_moments=True: LUT cells vs AVX-512 exact small-k cells)
    std::vector<double> lut_num2;
    std::vector<double> lut_mu;
    std::vector<double> lut_inv_mu;
    std::vector<double> lut_c2;
    std::vector<size_t> lut_iu;
    std::vector<double> lut_fu;
    std::vector<double> ex_num2;
    std::vector<double> ex_mu;
    std::vector<double> ex_inv_mu;
    std::vector<double> ex_c;
    std::vector<double> ex_c2;
    // Per-observation normalized group weights (only populated when obs_weights != nullptr)
    std::vector<double> w_loc;
    std::vector<double> lut_w;
    std::vector<double> ex_w;
    double q2_slice[HuberMomentLut::NU];
};

#if QUICKMAFFS_HAS_AVX512_INTRINSICS
QUICKMAFFS_TARGET_AVX512DQ_INLINE void avx512_sparse_phi_eval_ex8(
    const double* em, const double* eim, const double* en2,
    const double* ec, const double* ec2,
    size_t off, double phi_val, double inv_phi,
    __m512d vphi, __m512d vinv_phi, __m512d v1, __m512d& vsum_acc, double& sum_u
) {
    const __m512d vm = _mm512_loadu_pd(em + off);
    const __m512d vim = _mm512_loadu_pd(eim + off);
    const __m512d vc_sm = _mm512_loadu_pd(ec + off);
    const __m512d vc2 = _mm512_loadu_pd(ec2 + off);
    const __m512d vn2 = _mm512_loadu_pd(en2 + off);
    const __m512d vpm = _mm512_mul_pd(vphi, vm);
    const __m512d vden = _mm512_add_pd(v1, vpm);
    const __m512d virs = avx512_rsqrt_exact(vden);
    const __m512d viden = _mm512_mul_pd(virs, virs);
    const __m512d viv = _mm512_mul_pd(viden, vim);
    const __m512d vcsd = _mm512_mul_pd(vc_sm, _mm512_mul_pd(vden, virs));
    const __m512d vhi = _mm512_add_pd(vm, vcsd);
    const __m512d vlo = _mm512_sub_pd(vm, vcsd);
    const __mmask8 ok = avx512_small_k_safe_mask(vlo, vhi);
    if (__builtin_expect(ok == 0xFF, 1)) {
        const __m512d vq2 = avx512_nb_huber_q2_small_k_sphi(
            vm, phi_val, vinv_phi, vpm, viden, viv, vhi, vc2);
        const __m512d vr2c = _mm512_min_pd(_mm512_mul_pd(vn2, viv), vc2);
        vsum_acc = _mm512_add_pd(vsum_acc, _mm512_sub_pd(vr2c, vq2));
    } else {
        for (size_t j = 0; j < 8; ++j) {
            const size_t idx = off + j;
            const double mui = em[idx];
            const double pm = phi_val * mui;
            const double denom = 1.0 + pm;
            const double inv_denom = 1.0 / denom;
            const double inv_v = inv_denom * eim[idx];
            const double r2_clip = std::min(en2[idx] * inv_v, ec2[idx]);
            const double sd = std::sqrt(mui * denom);
            const double ci = ec[idx] / std::sqrt(mui);
            const double q2_t = nb_huber_q2_precomp(
                mui, phi_val, inv_phi, ci, ec2[idx], pm, inv_denom, sd, inv_v);
            sum_u += r2_clip - q2_t;
        }
    }
}

[[maybe_unused]] QUICKMAFFS_TARGET_AVX512DQ QUICKMAFFS_NOINLINE
static double sparse_phi_eval_u_ex_kernel_avx512(
    size_t n_ex, const double* em, const double* eim, const double* en2,
    const double* ec, const double* ec2, double phi_val, double inv_phi
) {
    double sum_u = 0.0;
    size_t t = 0;
    if (n_ex >= 8) {
        const __m512d vphi = _mm512_set1_pd(phi_val);
        const __m512d vinv_phi = _mm512_set1_pd(inv_phi);
        const __m512d v1 = _mm512_set1_pd(1.0);
        __m512d vsum0 = _mm512_setzero_pd();
        __m512d vsum1 = _mm512_setzero_pd();
        for (; t + 16 <= n_ex; t += 16) {
            avx512_sparse_phi_eval_ex8(em, eim, en2, ec, ec2, t, phi_val, inv_phi, vphi, vinv_phi, v1, vsum0, sum_u);
            avx512_sparse_phi_eval_ex8(em, eim, en2, ec, ec2, t + 8, phi_val, inv_phi, vphi, vinv_phi, v1, vsum1, sum_u);
        }
        for (; t + 8 <= n_ex; t += 8) {
            avx512_sparse_phi_eval_ex8(em, eim, en2, ec, ec2, t, phi_val, inv_phi, vphi, vinv_phi, v1, vsum0, sum_u);
        }
        sum_u += _mm512_reduce_add_pd(_mm512_add_pd(vsum0, vsum1));
    }
    for (; t < n_ex; ++t) {
        const double mui = em[t];
        const double pm = phi_val * mui;
        const double denom = 1.0 + pm;
        const double inv_denom = 1.0 / denom;
        const double inv_v = inv_denom * eim[t];
        const double r2_clip = std::min(en2[t] * inv_v, ec2[t]);
        const double sd = std::sqrt(mui * denom);
        const double ci = ec[t] / std::sqrt(mui);
        const double q2_t = nb_huber_q2_precomp(
            mui, phi_val, inv_phi, ci, ec2[t], pm, inv_denom, sd, inv_v);
        sum_u += r2_clip - q2_t;
    }
    return sum_u;
}
#endif

[[maybe_unused]] static inline double sparse_phi_eval_u_ex_scalar_body(
    size_t n_ex, const double* em, const double* eim, const double* en2,
    const double* ec, const double* ec2, double phi_val, double inv_phi
) {
    double sum_u = 0.0;
    for (size_t t = 0; t < n_ex; ++t) {
        const double mui = em[t];
        const double pm = phi_val * mui;
        const double denom = 1.0 + pm;
        const double inv_denom = 1.0 / denom;
        const double inv_v = inv_denom * eim[t];
        const double r2_clip = std::min(en2[t] * inv_v, ec2[t]);
        const double sd = std::sqrt(mui * denom);
        const double ci = ec[t] / std::sqrt(mui);
        const double q2_t = nb_huber_q2_precomp(
            mui, phi_val, inv_phi, ci, ec2[t], pm, inv_denom, sd, inv_v);
        sum_u += r2_clip - q2_t;
    }
    return sum_u;
}

#if QUICKMAFFS_HAS_RUNTIME_ISA
[[maybe_unused]] QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static double sparse_phi_eval_u_ex_kernel_avx2(
    size_t n_ex, const double* em, const double* eim, const double* en2,
    const double* ec, const double* ec2, double phi_val, double inv_phi
) {
    return sparse_phi_eval_u_ex_scalar_body(n_ex, em, eim, en2, ec, ec2, phi_val, inv_phi);
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA || !QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_NOINLINE
static double sparse_phi_eval_u_ex_kernel_default(
    size_t n_ex, const double* em, const double* eim, const double* en2,
    const double* ec, const double* ec2, double phi_val, double inv_phi
) {
    return sparse_phi_eval_u_ex_scalar_body(n_ex, em, eim, en2, ec, ec2, phi_val, inv_phi);
}
#endif

static inline double sparse_phi_eval_u_ex_kernel(
    size_t n_ex, const double* em, const double* eim, const double* en2,
    const double* ec, const double* ec2, double phi_val, double inv_phi
) {
#if QUICKMAFFS_HAS_RUNTIME_ISA
    const int tier = quickmaffs_runtime_isa_tier();
    if (tier >= 2) return sparse_phi_eval_u_ex_kernel_avx512(n_ex, em, eim, en2, ec, ec2, phi_val, inv_phi);
    if (tier == 1) return sparse_phi_eval_u_ex_kernel_avx2(n_ex, em, eim, en2, ec, ec2, phi_val, inv_phi);
    return sparse_phi_eval_u_ex_kernel_default(n_ex, em, eim, en2, ec, ec2, phi_val, inv_phi);
#elif QUICKMAFFS_HAS_AVX512_INTRINSICS
    return sparse_phi_eval_u_ex_kernel_avx512(n_ex, em, eim, en2, ec, ec2, phi_val, inv_phi);
#else
    return sparse_phi_eval_u_ex_kernel_default(n_ex, em, eim, en2, ec, ec2, phi_val, inv_phi);
#endif
}

#if QUICKMAFFS_HAS_AVX512_INTRINSICS
QUICKMAFFS_TARGET_AVX512DQ_INLINE void avx512_sparse_phi_eval_ex8_w(
    const double* em, const double* eim, const double* en2,
    const double* ec, const double* ec2, const double* ew,
    size_t off, double phi_val, double inv_phi,
    __m512d vphi, __m512d vinv_phi, __m512d v1, __m512d& vsum_acc, double& sum_u
) {
    const __m512d vm = _mm512_loadu_pd(em + off);
    const __m512d vim = _mm512_loadu_pd(eim + off);
    const __m512d vc_sm = _mm512_loadu_pd(ec + off);
    const __m512d vc2 = _mm512_loadu_pd(ec2 + off);
    const __m512d vn2 = _mm512_loadu_pd(en2 + off);
    const __m512d vw = _mm512_loadu_pd(ew + off);
    const __m512d vpm = _mm512_mul_pd(vphi, vm);
    const __m512d vden = _mm512_add_pd(v1, vpm);
    const __m512d virs = avx512_rsqrt_exact(vden);
    const __m512d viden = _mm512_mul_pd(virs, virs);
    const __m512d viv = _mm512_mul_pd(viden, vim);
    const __m512d vcsd = _mm512_mul_pd(vc_sm, _mm512_mul_pd(vden, virs));
    const __m512d vhi = _mm512_add_pd(vm, vcsd);
    const __m512d vlo = _mm512_sub_pd(vm, vcsd);
    const __mmask8 ok = avx512_small_k_safe_mask(vlo, vhi);
    if (__builtin_expect(ok == 0xFF, 1)) {
        const __m512d vq2 = avx512_nb_huber_q2_small_k_sphi(
            vm, phi_val, vinv_phi, vpm, viden, viv, vhi, vc2);
        const __m512d vr2c = _mm512_min_pd(_mm512_mul_pd(vn2, viv), vc2);
        vsum_acc = _mm512_add_pd(vsum_acc, _mm512_mul_pd(vw, _mm512_sub_pd(vr2c, vq2)));
    } else {
        for (size_t j = 0; j < 8; ++j) {
            const size_t idx = off + j;
            const double mui = em[idx];
            const double pm = phi_val * mui;
            const double denom = 1.0 + pm;
            const double inv_denom = 1.0 / denom;
            const double inv_v = inv_denom * eim[idx];
            const double r2_clip = std::min(en2[idx] * inv_v, ec2[idx]);
            const double sd = std::sqrt(mui * denom);
            const double ci = ec[idx] / std::sqrt(mui);
            const double q2_t = nb_huber_q2_precomp(
                mui, phi_val, inv_phi, ci, ec2[idx], pm, inv_denom, sd, inv_v);
            sum_u += ew[idx] * (r2_clip - q2_t);
        }
    }
}

[[maybe_unused]] QUICKMAFFS_TARGET_AVX512DQ QUICKMAFFS_NOINLINE
static double sparse_phi_eval_u_ex_w_kernel_avx512(
    size_t n_ex, const double* em, const double* eim, const double* en2,
    const double* ec, const double* ec2, const double* ew, double phi_val, double inv_phi
) {
    double sum_u = 0.0;
    size_t t = 0;
    if (n_ex >= 8) {
        const __m512d vphi = _mm512_set1_pd(phi_val);
        const __m512d vinv_phi = _mm512_set1_pd(inv_phi);
        const __m512d v1 = _mm512_set1_pd(1.0);
        __m512d vsum0 = _mm512_setzero_pd();
        __m512d vsum1 = _mm512_setzero_pd();
        for (; t + 16 <= n_ex; t += 16) {
            avx512_sparse_phi_eval_ex8_w(em, eim, en2, ec, ec2, ew, t, phi_val, inv_phi, vphi, vinv_phi, v1, vsum0, sum_u);
            avx512_sparse_phi_eval_ex8_w(em, eim, en2, ec, ec2, ew, t + 8, phi_val, inv_phi, vphi, vinv_phi, v1, vsum1, sum_u);
        }
        for (; t + 8 <= n_ex; t += 8) {
            avx512_sparse_phi_eval_ex8_w(em, eim, en2, ec, ec2, ew, t, phi_val, inv_phi, vphi, vinv_phi, v1, vsum0, sum_u);
        }
        sum_u += _mm512_reduce_add_pd(_mm512_add_pd(vsum0, vsum1));
    }
    for (; t < n_ex; ++t) {
        const double mui = em[t];
        const double pm = phi_val * mui;
        const double denom = 1.0 + pm;
        const double inv_denom = 1.0 / denom;
        const double inv_v = inv_denom * eim[t];
        const double r2_clip = std::min(en2[t] * inv_v, ec2[t]);
        const double sd = std::sqrt(mui * denom);
        const double ci = ec[t] / std::sqrt(mui);
        const double q2_t = nb_huber_q2_precomp(
            mui, phi_val, inv_phi, ci, ec2[t], pm, inv_denom, sd, inv_v);
        sum_u += ew[t] * (r2_clip - q2_t);
    }
    return sum_u;
}
#endif

[[maybe_unused]] static inline double sparse_phi_eval_u_ex_w_scalar_body(
    size_t n_ex, const double* em, const double* eim, const double* en2,
    const double* ec, const double* ec2, const double* ew, double phi_val, double inv_phi
) {
    double sum_u = 0.0;
    for (size_t t = 0; t < n_ex; ++t) {
        const double mui = em[t];
        const double pm = phi_val * mui;
        const double denom = 1.0 + pm;
        const double inv_denom = 1.0 / denom;
        const double inv_v = inv_denom * eim[t];
        const double r2_clip = std::min(en2[t] * inv_v, ec2[t]);
        const double sd = std::sqrt(mui * denom);
        const double ci = ec[t] / std::sqrt(mui);
        const double q2_t = nb_huber_q2_precomp(
            mui, phi_val, inv_phi, ci, ec2[t], pm, inv_denom, sd, inv_v);
        sum_u += ew[t] * (r2_clip - q2_t);
    }
    return sum_u;
}

#if QUICKMAFFS_HAS_RUNTIME_ISA
[[maybe_unused]] QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static double sparse_phi_eval_u_ex_w_kernel_avx2(
    size_t n_ex, const double* em, const double* eim, const double* en2,
    const double* ec, const double* ec2, const double* ew, double phi_val, double inv_phi
) {
    return sparse_phi_eval_u_ex_w_scalar_body(n_ex, em, eim, en2, ec, ec2, ew, phi_val, inv_phi);
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA || !QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_NOINLINE
static double sparse_phi_eval_u_ex_w_kernel_default(
    size_t n_ex, const double* em, const double* eim, const double* en2,
    const double* ec, const double* ec2, const double* ew, double phi_val, double inv_phi
) {
    return sparse_phi_eval_u_ex_w_scalar_body(n_ex, em, eim, en2, ec, ec2, ew, phi_val, inv_phi);
}
#endif

static inline double sparse_phi_eval_u_ex_w_kernel(
    size_t n_ex, const double* em, const double* eim, const double* en2,
    const double* ec, const double* ec2, const double* ew, double phi_val, double inv_phi
) {
#if QUICKMAFFS_HAS_RUNTIME_ISA
    const int tier = quickmaffs_runtime_isa_tier();
    if (tier >= 2) return sparse_phi_eval_u_ex_w_kernel_avx512(n_ex, em, eim, en2, ec, ec2, ew, phi_val, inv_phi);
    if (tier == 1) return sparse_phi_eval_u_ex_w_kernel_avx2(n_ex, em, eim, en2, ec, ec2, ew, phi_val, inv_phi);
    return sparse_phi_eval_u_ex_w_kernel_default(n_ex, em, eim, en2, ec, ec2, ew, phi_val, inv_phi);
#elif QUICKMAFFS_HAS_AVX512_INTRINSICS
    return sparse_phi_eval_u_ex_w_kernel_avx512(n_ex, em, eim, en2, ec, ec2, ew, phi_val, inv_phi);
#else
    return sparse_phi_eval_u_ex_w_kernel_default(n_ex, em, eim, en2, ec, ec2, ew, phi_val, inv_phi);
#endif
}

void estimate_gene_group_phi(
    const double* y_g, const double* mu_g, const double* hat_h,
    const std::vector<std::vector<size_t>>& group_members,
    double c_disp, const HuberMomentLut& lut_disp,
    const double* phi_prev,
    double* out_phi, double* out_mubar, PhiScratch& sc,
    const std::vector<std::vector<double>>* group_wk_norm = nullptr
) {
    constexpr double PHI_MIN = 1e-4;
    constexpr double PHI_MAX = 20.0;
    static constexpr double GRID[12] = {
        1e-4, 5e-4, 3e-3, 1.5e-2, 6e-2, 0.2, 0.6, 1.5, 3.5, 7.0, 12.0, 20.0
    };
    static constexpr double GR = 0.6180339887498949;

    for (size_t k = 0; k < group_members.size(); ++k) {
        const auto& idxs = group_members[k];
        const size_t nk = idxs.size();
        if (nk == 0) {
            out_phi[k] = 0.1;
            out_mubar[k] = 1.0;
            continue;
        }
        const bool has_w_k = (group_wk_norm != nullptr && k < group_wk_norm->size() && !(*group_wk_norm)[k].empty());
        const double* wk_ptr = has_w_k ? (*group_wk_norm)[k].data() : nullptr;

        double sum_mu = 0.0;
        if (lut_disp.enabled) {
            sc.lut_num2.clear(); sc.lut_mu.clear(); sc.lut_inv_mu.clear();
            sc.lut_c2.clear(); sc.lut_iu.clear(); sc.lut_fu.clear();
            sc.ex_num2.clear(); sc.ex_mu.clear(); sc.ex_inv_mu.clear();
            sc.ex_c.clear(); sc.ex_c2.clear();
            if (has_w_k) {
                sc.lut_w.clear();
                sc.ex_w.clear();
                sc.lut_w.reserve(nk);
                sc.ex_w.reserve(nk);
            }
            sc.ex_num2.reserve(nk); sc.ex_mu.reserve(nk); sc.ex_inv_mu.reserve(nk);
            sc.ex_c.reserve(nk); sc.ex_c2.reserve(nk);

            for (size_t t = 0; t < nk; ++t) {
                const size_t i = idxs[t];
                const double yi = std::max(y_g[i], 0.0);
                const double mui = std::max(mu_g[i], 1e-6);
                const double sm = std::sqrt(mui);
                const double c_sm = std::max(c_disp * sm, 2.5 - mui);
                const double inv_mu = 1.0 / mui;
                const double hi = hat_h ? std::clamp(hat_h[i], 0.0, 0.75) : 0.0;
                const double dy = yi - mui;
                const double num2 = (dy * dy) / std::max(1.0 - hi, 0.25);
                if (has_w_k) {
                    sum_mu += wk_ptr[t] * mui;
                } else {
                    sum_mu += mui;
                }
                size_t iu = 0;
                double fu = 0.0;
                if (c_disp * sm >= 2.5 - mui && lut_disp.precompute_u(mui, iu, fu)) {
                    sc.lut_num2.push_back(num2);
                    sc.lut_mu.push_back(mui);
                    sc.lut_inv_mu.push_back(inv_mu);
                    sc.lut_c2.push_back(c_disp * c_disp);
                    sc.lut_iu.push_back(iu);
                    sc.lut_fu.push_back(fu);
                    if (has_w_k) sc.lut_w.push_back(wk_ptr[t]);
                } else {
                    sc.ex_num2.push_back(num2);
                    sc.ex_mu.push_back(mui);
                    sc.ex_inv_mu.push_back(inv_mu);
                    sc.ex_c.push_back(c_sm); // stores c_i * sqrt(mu_i) to eliminate rcp_exact in eval_u
                    sc.ex_c2.push_back((c_sm * c_sm) * inv_mu);
                    if (has_w_k) sc.ex_w.push_back(wk_ptr[t]);
                }
            }
        } else {
            sc.y_loc.resize(nk);
            sc.mu_loc.resize(nk);
            sc.c_loc.resize(nk);
            sc.stud_loc.resize(nk);
            if (has_w_k) sc.w_loc.resize(nk);
            for (size_t t = 0; t < nk; ++t) {
                const size_t i = idxs[t];
                const double yi = std::max(y_g[i], 0.0);
                const double mui = std::max(mu_g[i], 1e-6);
                const double ci = disp_c_eff(mui, c_disp);
                const double hi = hat_h ? std::clamp(hat_h[i], 0.0, 0.75) : 0.0;
                const double diff = yi - mui;
                sc.y_loc[t] = (diff * diff) / std::max(1.0 - hi, 0.25);
                sc.mu_loc[t] = mui;
                sc.c_loc[t] = ci;
                sc.stud_loc[t] = ci * ci;
                if (has_w_k) {
                    sc.w_loc[t] = wk_ptr[t];
                    sum_mu += wk_ptr[t] * mui;
                } else {
                    sum_mu += mui;
                }
            }
        }
        const double inv_nk = 1.0 / static_cast<double>(nk);
        const double mu_bar_k = std::max(has_w_k ? sum_mu : (sum_mu * inv_nk), 1e-4);

        // Exact per-observation studentized Fisher-consistent dispersion score
        auto eval_u = [&](double phi_val) -> double {
            double sum_u = 0.0;
            if (lut_disp.enabled) {
                size_t ip = 0;
                double fv = 0.0;
                const bool p_in_lut = lut_disp.precompute_p(phi_val, ip, fv);
                const double inv_phi = (phi_val > 0.0) ? (1.0 / phi_val) : 0.0;

                // 1. LUT-eligible cells (mu >= 1.5, ci == c_disp) using L1-resident 1D q2 slice
                const size_t n_lut = sc.lut_mu.size();
                if (n_lut > 0) {
                    const double* ln2 = sc.lut_num2.data();
                    const double* lm = sc.lut_mu.data();
                    const double* lim = sc.lut_inv_mu.data();
                    const double* lc2 = sc.lut_c2.data();
                    const size_t* liu = sc.lut_iu.data();
                    const double* lfu = sc.lut_fu.data();
                    if (has_w_k) {
                        const double* lw = sc.lut_w.data();
                        if (p_in_lut) {
                            lut_disp.build_q2_slice(ip, fv, sc.q2_slice);
                            const double* qs = sc.q2_slice;
                            for (size_t t = 0; t < n_lut; ++t) {
                                const double inv_v = lim[t] / (1.0 + phi_val * lm[t]);
                                const double r2_clip = std::min(ln2[t] * inv_v, lc2[t]);
                                sum_u += lw[t] * (r2_clip - lut_disp.eval_q2_slice(qs, liu[t], lfu[t]));
                            }
                        } else {
                            for (size_t t = 0; t < n_lut; ++t) {
                                const double mui = lm[t];
                                const double pm = phi_val * mui;
                                const double denom = 1.0 + pm;
                                const double inv_denom = 1.0 / denom;
                                const double inv_v = inv_denom * lim[t];
                                const double r2_clip = std::min(ln2[t] * inv_v, lc2[t]);
                                const double sd = std::sqrt(mui * denom);
                                const double q2_t = nb_huber_q2_precomp(
                                    mui, phi_val, inv_phi, c_disp, lc2[t], pm, inv_denom, sd, inv_v);
                                sum_u += lw[t] * (r2_clip - q2_t);
                            }
                        }
                    } else if (p_in_lut) {
                        lut_disp.build_q2_slice(ip, fv, sc.q2_slice);
                        const double* qs = sc.q2_slice;
                        for (size_t t = 0; t < n_lut; ++t) {
                            const double inv_v = lim[t] / (1.0 + phi_val * lm[t]);
                            const double r2_clip = std::min(ln2[t] * inv_v, lc2[t]);
                            sum_u += r2_clip - lut_disp.eval_q2_slice(qs, liu[t], lfu[t]);
                        }
                    } else {
                        for (size_t t = 0; t < n_lut; ++t) {
                            const double mui = lm[t];
                            const double pm = phi_val * mui;
                            const double denom = 1.0 + pm;
                            const double inv_denom = 1.0 / denom;
                            const double inv_v = inv_denom * lim[t];
                            const double r2_clip = std::min(ln2[t] * inv_v, lc2[t]);
                            const double sd = std::sqrt(mui * denom);
                            const double q2_t = nb_huber_q2_precomp(
                                mui, phi_val, inv_phi, c_disp, lc2[t], pm, inv_denom, sd, inv_v);
                            sum_u += r2_clip - q2_t;
                        }
                    }
                }

                // 2. Exact low-mu / adaptive-c cells (>95% of scRNA-seq entries): runtime-dispatched FMV small-k kernel
                const size_t n_ex = sc.ex_mu.size();
                if (n_ex > 0) {
                    if (has_w_k) {
                        sum_u += sparse_phi_eval_u_ex_w_kernel(
                            n_ex, sc.ex_mu.data(), sc.ex_inv_mu.data(), sc.ex_num2.data(),
                            sc.ex_c.data(), sc.ex_c2.data(), sc.ex_w.data(), phi_val, inv_phi);
                    } else {
                        sum_u += sparse_phi_eval_u_ex_kernel(
                            n_ex, sc.ex_mu.data(), sc.ex_inv_mu.data(), sc.ex_num2.data(),
                            sc.ex_c.data(), sc.ex_c2.data(), phi_val, inv_phi);
                    }
                }
            } else {
                for (size_t t = 0; t < nk; ++t) {
                    const double num2 = sc.y_loc[t];
                    const double mui = sc.mu_loc[t];
                    const double ci = sc.c_loc[t];
                    const double c2 = sc.stud_loc[t];
                    const double r2 = std::min(num2 / (mui + phi_val * (mui * mui)), c2);
                    double a_t, m_t, q2_t;
                    nb_huber_moments_scalar(mui, phi_val, ci, a_t, m_t, q2_t, false);
                    if (has_w_k) {
                        sum_u += sc.w_loc[t] * (r2 - q2_t);
                    } else {
                        sum_u += r2 - q2_t;
                    }
                }
            }
            return has_w_k ? sum_u : (sum_u * inv_nk);
        };

        auto solve_bracket = [&](double l_lo, double u_lo, double l_hi, double u_hi) -> double {
            const double u_scale = std::max(std::abs(u_lo), std::abs(u_hi));
            const double u_tol = 1e-10 * std::max(u_scale, 1e-30);
            if (has_w_k) {
                const double u_tol_w = 1e-12 * std::max(u_scale, 1e-30);
                double u_lo_s = u_lo, u_hi_s = u_hi;
                int last_side = 0;
                for (int it = 0; it < 50; ++it) {
                    if (l_hi - l_lo < 1e-11) break;
                    double l_mid = 0.5 * (l_lo + l_hi);
                    if (it % 5 != 4 && u_lo_s > u_hi_s) {
                        const double frac = u_lo_s / (u_lo_s - u_hi_s);
                        if (frac > 0.05 && frac < 0.95) {
                            l_mid = l_lo + (l_hi - l_lo) * frac;
                        }
                    }
                    const double u_mid = eval_u(std::exp(l_mid));
                    if (u_mid > 0.0) {
                        l_lo = l_mid;
                        u_lo = u_mid;
                        u_lo_s = u_mid;
                        if (last_side == 1) u_hi_s *= 0.5;
                        last_side = 1;
                    } else {
                        l_hi = l_mid;
                        u_hi = u_mid;
                        u_hi_s = u_mid;
                        if (last_side == -1) u_lo_s *= 0.5;
                        last_side = -1;
                    }
                    if (std::abs(u_mid) <= u_tol_w) return std::clamp(std::exp(l_mid), PHI_MIN, PHI_MAX);
                }
                double l_est = 0.5 * (l_lo + l_hi);
                if (u_lo > 0.0 && u_hi <= 0.0 && u_lo > u_hi) {
                    const double frac = std::clamp(u_lo / (u_lo - u_hi), 0.0, 1.0);
                    l_est = l_lo + (l_hi - l_lo) * frac;
                }
                return std::clamp(std::exp(l_est), PHI_MIN, PHI_MAX);
            }
            for (int it = 0; it < 40; ++it) {
                if (l_hi - l_lo < 1e-9) break;
                double l_mid = 0.5 * (l_lo + l_hi);
                if (it % 3 != 2 && u_lo > u_hi) {
                    const double frac = u_lo / (u_lo - u_hi);
                    if (frac > 0.1 && frac < 0.9) {
                        l_mid = l_lo + (l_hi - l_lo) * frac;
                    }
                }
                const double u_mid = eval_u(std::exp(l_mid));
                if (u_mid > 0.0) {
                    l_lo = l_mid;
                    u_lo = u_mid;
                } else {
                    l_hi = l_mid;
                    u_hi = u_mid;
                }
                if (std::abs(u_mid) <= u_tol) return std::exp(l_mid);
            }
            return std::clamp(std::exp(0.5 * (l_lo + l_hi)), PHI_MIN, PHI_MAX);
        };

        (void)phi_prev;
        bool found = false;
        double phi_k = 0.1;
        // Deterministic increasing log-grid scan from PHI_MIN to PHI_MAX:
        // finds the FIRST downward zero-crossing (stable dU/dphi < 0 branch), never jumping over
        // the stable root onto an unstable large-phi outlier branch! If U stays positive and turns up
        // (contaminated tangency), returns the smooth local minimizer via golden-section search.
        double u_prev = eval_u(GRID[0]);
        if (u_prev <= 0.0) {
            phi_k = PHI_MIN;
        } else {
            size_t min_idx = 0;
            double min_u = u_prev;
            for (size_t j = 1; j < 12; ++j) {
                const double u_cur = eval_u(GRID[j]);
                if (u_cur <= 0.0) {
                    phi_k = solve_bracket(std::log(GRID[j - 1]), u_prev, std::log(GRID[j]), u_cur);
                    found = true;
                    break;
                }
                if (u_cur < min_u) {
                    min_u = u_cur;
                    min_idx = j;
                } else if (j == 11 && u_cur > min_u + 1e-4) {
                    double a = std::log(GRID[min_idx > 0 ? (min_idx - 1) : 0]);
                    double b = std::log(GRID[std::min(min_idx + 1, j)]);
                    double ua = eval_u(std::exp(a));
                    double c_pt = b - GR * (b - a);
                    double d_pt = a + GR * (b - a);
                    double fc = eval_u(std::exp(c_pt));
                    double fd = eval_u(std::exp(d_pt));
                    for (int gs = 0; gs < 14; ++gs) {
                        if (fc <= 0.0) {
                            phi_k = solve_bracket(a, ua, c_pt, fc);
                            found = true;
                            break;
                        }
                        if (fd <= 0.0) {
                            phi_k = solve_bracket(a, ua, d_pt, fd);
                            found = true;
                            break;
                        }
                        if (fc < fd) {
                            b = d_pt;
                            d_pt = c_pt;
                            fd = fc;
                            c_pt = b - GR * (b - a);
                            fc = eval_u(std::exp(c_pt));
                        } else {
                            a = c_pt;
                            ua = fc;
                            c_pt = d_pt;
                            fc = fd;
                            d_pt = a + GR * (b - a);
                            fd = eval_u(std::exp(d_pt));
                        }
                    }
                    if (!found) {
                        phi_k = std::clamp(std::exp(0.5 * (a + b)), PHI_MIN, PHI_MAX);
                        found = true;
                    }
                    break;
                }
                u_prev = u_cur;
            }
            if (!found) {
                phi_k = PHI_MAX;
            }
        }
        out_phi[k] = phi_k;
        out_mubar[k] = mu_bar_k;
    }
}

void apply_eb_dispersion_moderation(
    std::vector<double>& phi_group, const std::vector<double>& mubar_group,
    const std::vector<uint8_t>& valid_gene, size_t k_count,
    const std::vector<std::vector<size_t>>& group_members, double prior_df,
    const std::vector<double>* group_n_eff = nullptr
) {
    std::vector<size_t> eligible;
    for (size_t g = 0; g < valid_gene.size(); ++g) {
        if (valid_gene[g]) eligible.push_back(g);
    }
    const size_t g_count = eligible.size();
    if (prior_df <= 0.0 || g_count == 0) return;
    const size_t n_bins = std::min<size_t>(10, std::max<size_t>(1, g_count / 50));
    std::vector<double> log_mu(g_count), phi_k(g_count), trend(g_count);

    for (size_t k = 0; k < k_count; ++k) {
        const size_t nk = group_members[k].size();
        if (nk == 0) continue;
        double w_prior = 0.0;
        if (group_n_eff && k < group_n_eff->size()) {
            const double neff = (*group_n_eff)[k];
            if (neff >= 100.0) continue;
            w_prior = (neff <= 1.0) ? 1.0 : prior_df / (prior_df + std::max(neff - 1.0, 1.0));
        } else {
            if (nk >= 100) continue;
            w_prior = (nk <= 1) ? 1.0 : prior_df / (prior_df + std::max(static_cast<double>(nk) - 1.0, 1.0));
        }
        for (size_t g = 0; g < g_count; ++g) {
            log_mu[g] = std::log1p(mubar_group[eligible[g] * k_count + k]);
            phi_k[g] = phi_group[eligible[g] * k_count + k];
        }
        {
            std::vector<double> tmp_med = phi_k;
            const double med_all = median_vec(tmp_med);
            std::fill(trend.begin(), trend.end(), med_all);
        }
        if (n_bins > 1) {
            std::vector<double> sorted_lm = log_mu;
            std::sort(sorted_lm.begin(), sorted_lm.end());
            std::vector<double> qs(n_bins + 1);
            for (size_t b = 0; b <= n_bins; ++b) {
                const double pos =
                    static_cast<double>(b) / static_cast<double>(n_bins) * static_cast<double>(g_count - 1);
                const size_t lo = static_cast<size_t>(std::floor(pos));
                const size_t hi = static_cast<size_t>(std::ceil(pos));
                const double frac = pos - static_cast<double>(lo);
                qs[b] = sorted_lm[lo] * (1.0 - frac) + sorted_lm[hi] * frac;
            }
            qs[0] -= 1e-6;
            qs[n_bins] += 1e-6;
            std::vector<double> bin_vals;
            for (size_t b = 0; b < n_bins; ++b) {
                bin_vals.clear();
                for (size_t g = 0; g < g_count; ++g) {
                    if (log_mu[g] >= qs[b] && log_mu[g] <= qs[b + 1]) bin_vals.push_back(phi_k[g]);
                }
                if (!bin_vals.empty()) {
                    const double med = median_vec(bin_vals);
                    for (size_t g = 0; g < g_count; ++g) {
                        if (log_mu[g] >= qs[b] && log_mu[g] <= qs[b + 1]) trend[g] = med;
                    }
                }
            }
        } else {
            std::vector<double> tmp = phi_k;
            const double med = median_vec(tmp);
            std::fill(trend.begin(), trend.end(), med);
        }
        for (size_t g = 0; g < g_count; ++g) {
            phi_group[eligible[g] * k_count + k] =
                std::exp((1.0 - w_prior) * std::log(phi_k[g]) + w_prior * std::log(std::max(trend[g], 1e-4)));
        }
    }
}

std::vector<double> compute_sample_weights_csr_omp(
    const int64_t* indptr, const int32_t* indices, const double* data,
    const double* x, const double* log_offset, int offset_is_2d,
    const std::vector<double>& beta, const std::vector<double>& phi_group,
    const std::vector<size_t>& group_inv, size_t g_count, size_t n, size_t f, size_t k_count,
    const std::vector<uint8_t>& valid_gene, int eff_threads, const HuberMomentLut& lut_w,
    const uint32_t* inv_perm = nullptr,
    const std::vector<std::vector<size_t>>* cluster_members_ptr = nullptr
) {
    constexpr double C_W = 2.5;
    const int n_th = std::max(eff_threads, 1);
    const bool center_clusters =
        (cluster_members_ptr != nullptr && !cluster_members_ptr->empty() && cluster_members_ptr->size() < n);
    std::vector<uint8_t> is_singleton;
    size_t n_multi = 0;
    if (center_clusters) {
        is_singleton.assign(n, 0);
        for (const auto& cm : *cluster_members_ptr) {
            if (cm.size() < 2) {
                for (size_t idx : cm) is_singleton[idx] = 1;
            } else {
                n_multi += cm.size();
            }
        }
    }
    std::vector<double> thread_sq(static_cast<size_t>(n_th) * n, 0.0);
    std::vector<size_t> thread_expr(static_cast<size_t>(n_th), 0);

#ifdef _OPENMP
    #pragma omp parallel num_threads(n_th)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        double* local_sq = thread_sq.data() + static_cast<size_t>(tid) * n;
        std::vector<double> mu_buf(n);
        std::vector<double> r_buf(center_clusters ? n : 0);
        std::vector<double> y_row(n, 0.0);
        std::vector<uint8_t> seen(n, 0);
        std::vector<int32_t> touched;
        touched.reserve(256);
        size_t local_expr = 0;

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t g = 0; g < g_count; ++g) {
            if (!valid_gene[g]) continue;
            const double* b_g = beta.data() + g * f;
            const double* phi_g = phi_group.data() + g * k_count;
            double sum_mu = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double eta = log_offset[(offset_is_2d ? g*n : 0) + i];
                const double* xi = x + i * f;
                for (size_t j = 0; j < f; ++j) eta += b_g[j] * xi[j];
                const double mui = std::exp(std::clamp(eta, -20.0, 40.0));
                mu_buf[i] = mui;
                sum_mu += mui;
            }
            if (sum_mu / static_cast<double>(n) < 5.0) continue;
            scatter_csr_row_perm(indptr, indices, data, g, n, inv_perm, y_row.data(), seen.data(), touched);
            local_expr += 1;
            if (center_clusters) {
                for (size_t i = 0; i < n; ++i) {
                    const double mui = mu_buf[i];
                    const double phii = phi_g[group_inv[i]];
                    const double v = std::max(mui + phii * mui * mui, 1e-8);
                    r_buf[i] = (y_row[i] - mui) / std::sqrt(v);
                }
                for (const auto& cm : *cluster_members_ptr) {
                    const size_t m_sz = cm.size();
                    if (m_sz >= 2) {
                        double cl_mean = 0.0;
                        for (size_t i : cm) cl_mean += r_buf[i];
                        cl_mean /= static_cast<double>(m_sz);
                        const double scale_m = std::sqrt(
                            static_cast<double>(m_sz) / static_cast<double>(m_sz - 1));
                        for (size_t i : cm) r_buf[i] = (r_buf[i] - cl_mean) * scale_m;
                    }
                }
                for (size_t i = 0; i < n; ++i) {
                    const double mui = mu_buf[i];
                    const double phii = phi_g[group_inv[i]];
                    const double r_clip = std::clamp(r_buf[i], -C_W, C_W);
                    double a_t, m_t, exp_q2;
                    lut_w.eval(mui, phii, a_t, m_t, exp_q2);
                    local_sq[i] += (r_clip * r_clip) / std::max(exp_q2, 0.1);
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    const double mui = mu_buf[i];
                    const double phii = phi_g[group_inv[i]];
                    const double v = std::max(mui + phii * mui * mui, 1e-8);
                    const double r_clip = std::clamp((y_row[i] - mui) / std::sqrt(v), -C_W, C_W);
                    double a_t, m_t, exp_q2;
                    lut_w.eval(mui, phii, a_t, m_t, exp_q2);
                    local_sq[i] += (r_clip * r_clip) / std::max(exp_q2, 0.1);
                }
            }
            clear_csr_row(y_row.data(), seen.data(), touched);
        }
        thread_expr[static_cast<size_t>(tid)] = local_expr;
    }

    size_t total_expr = 0;
    std::vector<double> total_sq(n, 0.0);
    for (int t = 0; t < n_th; ++t) {
        total_expr += thread_expr[static_cast<size_t>(t)];
        const double* lsq = thread_sq.data() + static_cast<size_t>(t) * n;
        for (size_t i = 0; i < n; ++i) total_sq[i] += lsq[i];
    }

    if (total_expr < 20) return std::vector<double>(n, 1.0);
    const double inv_cnt = 1.0 / static_cast<double>(total_expr);
    std::vector<double> sample_var(n);
    for (size_t i = 0; i < n; ++i) sample_var[i] = total_sq[i] * inv_cnt;
    double med_v = 0.0;
    if (center_clusters && n_multi > 0 && n_multi < n) {
        std::vector<double> tmp;
        tmp.reserve(n_multi);
        for (size_t i = 0; i < n; ++i) {
            if (!is_singleton[i]) tmp.push_back(sample_var[i]);
        }
        med_v = median_vec(tmp);
        if (!std::isfinite(med_v) || med_v <= 1e-12) return std::vector<double>(n, 1.0);
        for (size_t i = 0; i < n; ++i) {
            if (is_singleton[i]) sample_var[i] = med_v;
        }
    } else {
        std::vector<double> tmp = sample_var;
        med_v = median_vec(tmp);
        if (!std::isfinite(med_v) || med_v <= 1e-12) return std::vector<double>(n, 1.0);
    }
    std::vector<double> w(n);
    double sum_w = 0.0;
    for (size_t i = 0; i < n; ++i) {
        w[i] = std::clamp(med_v / std::max(sample_var[i], 0.25 * med_v), 0.2, 2.5);
        sum_w += w[i];
    }
    const double mean_w = sum_w / static_cast<double>(std::max<size_t>(n, 1));
    if (mean_w > 0.0) {
        for (double& wi : w) wi /= mean_w;
    }
    return w;
}

[[maybe_unused]] inline double nb_deviance_scalar(double y, double mu, double phi) {
    const double mu_s = std::max(mu, 1e-12);
    const double y_s = std::max(y, 0.0);
    const double term1 = (y_s > 0.0) ? (y_s * std::log(y_s / mu_s)) : 0.0;
    double d;
    if (phi <= 1e-9) {
        d = 2.0 * (term1 - (y_s - mu_s));
    } else {
        const double u = (phi * (y_s - mu_s)) / (1.0 + phi * mu_s);
        d = 2.0 * (term1 - (y_s + 1.0 / phi) * std::log1p(std::max(u, -1.0 + 1e-15)));
    }
    return std::max(d, 0.0);
}

bool check_design_cluster_replicated(
    const double* x_ptr,
    const double* contrast_ptr,
    const std::vector<std::vector<size_t>>& cluster_members,
    size_t n,
    size_t f
) {
    std::vector<double> hess(f * f, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const double* xi = x_ptr + i * f;
        for (size_t r = 0; r < f; ++r) {
            const double xir = xi[r];
            for (size_t c = r; c < f; ++c) hess[r * f + c] += xir * xi[c];
        }
    }
    for (size_t r = 0; r < f; ++r) {
        for (size_t c = 0; c < r; ++c) hess[r * f + c] = hess[c * f + r];
    }
    std::vector<double> eig_work(f * f), eig_h(f), u_h(f * f);
    symmetric_eigh(hess.data(), f, eig_work, eig_h, u_h);
    double d_max = 0.0;
    for (size_t j = 0; j < f; ++j) d_max = std::max(d_max, eig_h[j]);
    if (!(d_max > 1e-30) || !std::isfinite(d_max)) return false;
    const double tol_rank = 1e-12 * d_max;
    double c_norm2 = 0.0, c_null2 = 0.0;
    for (size_t r = 0; r < f; ++r) c_norm2 += contrast_ptr[r] * contrast_ptr[r];
    for (size_t j = 0; j < f; ++j) {
        if (eig_h[j] <= tol_rank) {
            double proj = 0.0;
            for (size_t r = 0; r < f; ++r) proj += u_h[r * f + j] * contrast_ptr[r];
            c_null2 += proj * proj;
        }
    }
    if (c_null2 > 1e-16 * std::max(c_norm2, 1e-30)) return false;

    std::vector<double> b_half(f * f, 0.0), v_w(f, 0.0);
    for (size_t j = 0; j < f; ++j) {
        if (eig_h[j] <= tol_rank) continue;
        const double inv_sq = 1.0 / std::sqrt(eig_h[j]);
        for (size_t r = 0; r < f; ++r) {
            const double urj = u_h[r * f + j];
            for (size_t c = r; c < f; ++c) b_half[r * f + c] += inv_sq * urj * u_h[c * f + j];
        }
    }
    for (size_t r = 0; r < f; ++r) {
        for (size_t c = 0; c < r; ++c) b_half[r * f + c] = b_half[c * f + r];
    }
    double v_norm2 = 0.0;
    for (size_t r = 0; r < f; ++r) {
        double s = 0.0;
        for (size_t c = 0; c < f; ++c) s += b_half[r * f + c] * contrast_ptr[c];
        v_w[r] = s;
        v_norm2 += s * s;
    }
    if (!(v_norm2 > 1e-30)) return false;

    std::vector<double> m_p(f * f), tmp_f(f * f), s_p(f * f), lam_p(f), q_p(f * f);
    size_t n_act = 0;
    for (const auto& members : cluster_members) {
        if (members.empty()) continue;
        std::fill(m_p.begin(), m_p.end(), 0.0);
        for (size_t i : members) {
            const double* xi = x_ptr + i * f;
            for (size_t r = 0; r < f; ++r) {
                for (size_t c = r; c < f; ++c) m_p[r * f + c] += xi[r] * xi[c];
            }
        }
        for (size_t r = 0; r < f; ++r) {
            for (size_t c = 0; c < r; ++c) m_p[r * f + c] = m_p[c * f + r];
        }
        for (size_t r = 0; r < f; ++r) {
            for (size_t c = 0; c < f; ++c) {
                double s = 0.0;
                for (size_t m = 0; m < f; ++m) s += m_p[r * f + m] * b_half[m * f + c];
                tmp_f[r * f + c] = s;
            }
        }
        for (size_t r = 0; r < f; ++r) {
            for (size_t c = r; c < f; ++c) {
                double s = 0.0;
                for (size_t m = 0; m < f; ++m) s += b_half[r * f + m] * tmp_f[m * f + c];
                s_p[r * f + c] = s;
                s_p[c * f + r] = s;
            }
        }
        symmetric_eigh(s_p.data(), f, eig_work, lam_p, q_p);
        double proj_unit_sq = 0.0, cl_info = 0.0;
        for (size_t j = 0; j < f; ++j) {
            double vtj = 0.0;
            for (size_t r = 0; r < f; ++r) vtj += q_p[r * f + j] * v_w[r];
            if (lam_p[j] >= 1.0 - 1e-6) proj_unit_sq += vtj * vtj;
            if (lam_p[j] > 0.0) cl_info += lam_p[j] * vtj * vtj;
        }
        if (proj_unit_sq > 1e-8 * v_norm2) return false;
        if (cl_info > 1e-30 * v_norm2) ++n_act;
    }
    return n_act >= 2;
}

bool check_cluster_design_leverage(
    const double* x_ptr,
    const double* contrast_ptr,
    const std::vector<std::vector<size_t>>& cluster_members,
    const double* obs_w,
    size_t n,
    size_t f
) {
    std::vector<double> hess(f * f, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const double wi = obs_w ? obs_w[i] : 1.0;
        const double* xi = x_ptr + i * f;
        for (size_t r = 0; r < f; ++r) {
            const double wxir = wi * xi[r];
            for (size_t c = r; c < f; ++c) hess[r * f + c] += wxir * xi[c];
        }
    }
    for (size_t r = 0; r < f; ++r) {
        for (size_t c = 0; c < r; ++c) hess[r * f + c] = hess[c * f + r];
    }
    std::vector<double> eig_work(f * f), eig_h(f), u_h(f * f);
    symmetric_eigh(hess.data(), f, eig_work, eig_h, u_h);
    double d_max = 0.0;
    for (size_t j = 0; j < f; ++j) d_max = std::max(d_max, eig_h[j]);
    if (!(d_max > 1e-30) || !std::isfinite(d_max)) return false;
    const double tol_rank = 1e-12 * d_max;
    std::vector<double> b_half(f * f, 0.0), v_w(f, 0.0);
    for (size_t j = 0; j < f; ++j) {
        if (eig_h[j] <= tol_rank) continue;
        const double inv_sq = 1.0 / std::sqrt(eig_h[j]);
        for (size_t r = 0; r < f; ++r) {
            const double urj = u_h[r * f + j];
            for (size_t c = r; c < f; ++c) b_half[r * f + c] += inv_sq * urj * u_h[c * f + j];
        }
    }
    for (size_t r = 0; r < f; ++r) {
        for (size_t c = 0; c < r; ++c) b_half[r * f + c] = b_half[c * f + r];
    }
    double v_norm2 = 0.0;
    for (size_t r = 0; r < f; ++r) {
        double s = 0.0;
        for (size_t c = 0; c < f; ++c) s += b_half[r * f + c] * contrast_ptr[c];
        v_w[r] = s;
        v_norm2 += s * s;
    }
    if (!(v_norm2 > 1e-30)) return false;

    std::vector<double> m_p(f * f), tmp_f(f * f), s_p(f * f), lam_p(f), q_p(f * f);
    for (const auto& members : cluster_members) {
        if (members.empty()) continue;
        std::fill(m_p.begin(), m_p.end(), 0.0);
        for (size_t i : members) {
            const double wi = obs_w ? obs_w[i] : 1.0;
            const double* xi = x_ptr + i * f;
            for (size_t r = 0; r < f; ++r) {
                const double wxir = wi * xi[r];
                for (size_t c = r; c < f; ++c) m_p[r * f + c] += wxir * xi[c];
            }
        }
        for (size_t r = 0; r < f; ++r) {
            for (size_t c = 0; c < r; ++c) m_p[r * f + c] = m_p[c * f + r];
        }
        for (size_t r = 0; r < f; ++r) {
            for (size_t c = 0; c < f; ++c) {
                double s = 0.0;
                for (size_t m = 0; m < f; ++m) s += m_p[r * f + m] * b_half[m * f + c];
                tmp_f[r * f + c] = s;
            }
        }
        for (size_t r = 0; r < f; ++r) {
            for (size_t c = r; c < f; ++c) {
                double s = 0.0;
                for (size_t m = 0; m < f; ++m) s += b_half[r * f + m] * tmp_f[m * f + c];
                s_p[r * f + c] = s;
                s_p[c * f + r] = s;
            }
        }
        symmetric_eigh(s_p.data(), f, eig_work, lam_p, q_p);
        double eig_p = 0.0, cl_info = 0.0;
        for (size_t j = 0; j < f; ++j) {
            double vtj = 0.0;
            for (size_t r = 0; r < f; ++r) vtj += q_p[r * f + j] * v_w[r];
            const double lp = std::max(lam_p[j], 0.0);
            if (vtj * vtj > 1e-8 * v_norm2 && lp > eig_p) eig_p = lp;
            cl_info += lp * (vtj * vtj);
        }
        if (eig_p > 0.99 && cl_info > 0.5 * v_norm2) return false;
    }
    return true;
}

struct GlobalDispTrend {
    std::vector<double> qs;
    std::vector<double> meds;
    double med_all = 0.1;

    void build(
        const std::vector<double>& mean_mu,
        const std::vector<double>& phi_group,
        const std::vector<uint8_t>& valid_gene,
        const std::vector<uint8_t>& is_separated,
        size_t g_count,
        size_t k_count
    ) {
        qs.clear();
        meds.clear();
        med_all = 0.1;
        std::vector<double> ns_lm, ns_phi;
        ns_lm.reserve(g_count);
        ns_phi.reserve(g_count);
        std::vector<double> row_phi(k_count);
        for (size_t g = 0; g < g_count; ++g) {
            if (!valid_gene[g] || is_separated[g]) continue;
            ns_lm.push_back(std::log1p(std::max(mean_mu[g], 1e-4)));
            for (size_t k = 0; k < k_count; ++k) row_phi[k] = phi_group[g * k_count + k];
            ns_phi.push_back(median_vec(row_phi));
        }
        const size_t n_ns = ns_phi.size();
        if (n_ns == 0) {
            meds.push_back(0.1);
            return;
        }
        {
            std::vector<double> tmp = ns_phi;
            med_all = median_vec(tmp);
        }
        const size_t n_bins = std::min<size_t>(10, std::max<size_t>(1, n_ns / 50));
        if (n_bins <= 1) {
            meds.push_back(med_all);
            return;
        }
        std::vector<double> sorted_lm = ns_lm;
        std::sort(sorted_lm.begin(), sorted_lm.end());
        qs.resize(n_bins + 1);
        for (size_t b = 0; b <= n_bins; ++b) {
            const double pos = static_cast<double>(b) / static_cast<double>(n_bins) * static_cast<double>(n_ns - 1);
            const size_t lo = static_cast<size_t>(std::floor(pos));
            const size_t hi = static_cast<size_t>(std::ceil(pos));
            const double frac = pos - static_cast<double>(lo);
            qs[b] = sorted_lm[lo] * (1.0 - frac) + sorted_lm[hi] * frac;
        }
        qs[0] -= 1e-6;
        qs[n_bins] += 1e-6;
        meds.assign(n_bins, med_all);
        std::vector<double> bin_vals;
        for (size_t b = 0; b < n_bins; ++b) {
            bin_vals.clear();
            for (size_t idx = 0; idx < n_ns; ++idx) {
                if (ns_lm[idx] >= qs[b] && ns_lm[idx] <= qs[b + 1]) bin_vals.push_back(ns_phi[idx]);
            }
            if (!bin_vals.empty()) meds[b] = median_vec(bin_vals);
        }
    }

    double lookup(double mu_val) const {
        if (qs.empty() || meds.size() <= 1) return meds.empty() ? med_all : meds[0];
        const double lm = std::log1p(std::max(mu_val, 1e-4));
        if (lm <= qs.front()) return meds.front();
        if (lm >= qs.back()) return meds.back();
        for (size_t b = 0; b < meds.size(); ++b) {
            if (lm >= qs[b] && lm <= qs[b + 1]) return meds[b];
        }
        return med_all;
    }
};

void cr2_single_gene_firth(
    const double* x_ptr,
    const double* contrast_ptr,
    const std::vector<std::vector<size_t>>& cluster_members,
    const double* bw,
    const double* u_sc,
    const double* mw,
    size_t n,
    size_t f,
    bool& out_rep,
    double& out_var_cr2,
    double& out_model_var,
    double& out_df_bm,
    bool use_buckets = false,
    const std::vector<double>* b_x = nullptr,
    const std::vector<size_t>* b_start = nullptr,
    const std::vector<size_t>* b_end = nullptr,
    const std::vector<std::vector<size_t>>* cl_buckets = nullptr
) {
    std::vector<double> hess(f * f, 0.0), l(f * f), linv(f * f), b_inv(f * f), v_g(f);
    std::vector<double> b_bw, b_mw, b_usc;
    if (use_buckets && b_x && b_start && b_end && cl_buckets) {
        const size_t nb = b_start->size();
        b_bw.resize(nb); b_mw.resize(nb); b_usc.resize(nb);
        for (size_t u = 0; u < nb; ++u) {
            double sbw = 0.0, smw = 0.0, susc = 0.0;
            for (size_t i = (*b_start)[u]; i < (*b_end)[u]; ++i) {
                sbw += bw[i];
                smw += mw[i];
                susc += u_sc[i];
            }
            b_bw[u] = sbw; b_mw[u] = smw; b_usc[u] = susc;
            const double* xu = b_x->data() + u * f;
            for (size_t r = 0; r < f; ++r) {
                const double bwr = sbw * xu[r];
                for (size_t c = r; c < f; ++c) hess[r * f + c] += bwr * xu[c];
            }
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            const double* xi = x_ptr + i * f;
            const double bwi = bw[i];
            for (size_t r = 0; r < f; ++r) {
                const double bwr = bwi * xi[r];
                for (size_t c = r; c < f; ++c) hess[r * f + c] += bwr * xi[c];
            }
        }
    }
    for (size_t r = 0; r < f; ++r) {
        for (size_t c = 0; c < r; ++c) hess[r * f + c] = hess[c * f + r];
    }
    invert_spd_with_ridge(hess.data(), f, 1e-8, l, linv, b_inv);
    for (size_t r = 0; r < f; ++r) {
        double s = 0.0;
        for (size_t c = 0; c < f; ++c) s += b_inv[r * f + c] * contrast_ptr[c];
        v_g[r] = s;
    }
    double mvar = 0.0;
    if (use_buckets && b_x && b_start && b_end && cl_buckets) {
        const size_t nb = b_start->size();
        for (size_t u = 0; u < nb; ++u) {
            const double* xu = b_x->data() + u * f;
            double xvi = 0.0;
            for (size_t r = 0; r < f; ++r) xvi += xu[r] * v_g[r];
            mvar += b_mw[u] * xvi * xvi;
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            const double* xi = x_ptr + i * f;
            double xvi = 0.0;
            for (size_t r = 0; r < f; ++r) xvi += xi[r] * v_g[r];
            mvar += mw[i] * xvi * xvi;
        }
    }
    out_model_var = std::max(mvar, 1e-18);
    out_rep = false;
    out_var_cr2 = 1e12;
    out_df_bm = 1.0;

    std::vector<double> eig_work(f * f), eig_h(f), u_h(f * f), b_half(f * f, 0.0), v_w(f);
    symmetric_eigh(hess.data(), f, eig_work, eig_h, u_h);
    double d_max = 0.0;
    for (size_t j = 0; j < f; ++j) d_max = std::max(d_max, eig_h[j]);
    if (!(d_max > 1e-30) || !std::isfinite(d_max)) return;
    const double tol_rank = 1e-12 * d_max;
    double c_norm2 = 0.0, c_null2 = 0.0;
    for (size_t r = 0; r < f; ++r) c_norm2 += contrast_ptr[r] * contrast_ptr[r];
    for (size_t j = 0; j < f; ++j) {
        if (eig_h[j] <= tol_rank) {
            double proj = 0.0;
            for (size_t r = 0; r < f; ++r) proj += u_h[r * f + j] * contrast_ptr[r];
            c_null2 += proj * proj;
        }
    }
    if (c_null2 > 1e-16 * std::max(c_norm2, 1e-30)) return;
    for (size_t j = 0; j < f; ++j) {
        if (eig_h[j] <= tol_rank) continue;
        const double inv_sq = 1.0 / std::sqrt(eig_h[j]);
        for (size_t r = 0; r < f; ++r) {
            const double urj = u_h[r * f + j];
            for (size_t c = r; c < f; ++c) b_half[r * f + c] += inv_sq * urj * u_h[c * f + j];
        }
    }
    for (size_t r = 0; r < f; ++r) {
        for (size_t c = 0; c < r; ++c) b_half[r * f + c] = b_half[c * f + r];
    }
    double v_norm2 = 0.0;
    for (size_t r = 0; r < f; ++r) {
        double s = 0.0;
        for (size_t c = 0; c < f; ++c) s += b_half[r * f + c] * contrast_ptr[c];
        v_w[r] = s;
        v_norm2 += s * s;
    }
    if (!(v_norm2 > 1e-30)) return;

    std::vector<double> m_p(f * f), g_p(f), bg_p(f), tmp_f(f * f), s_p_mat(f * f);
    std::vector<double> lam_p(f), q_p(f * f), vt(f), bg_t(f), b_t(f), b_p(f), g_sum(f * f, 0.0);
    double sum_z2 = 0.0, tr_k = 0.0, sum_ab2 = 0.0, sum_ab_b2 = 0.0;
    size_t n_act = 0;
    for (size_t p_idx = 0; p_idx < cluster_members.size(); ++p_idx) {
        std::fill(m_p.begin(), m_p.end(), 0.0);
        std::fill(g_p.begin(), g_p.end(), 0.0);
        bool has_w = false;
        if (use_buckets && b_x && b_start && b_end && cl_buckets) {
            for (size_t u : (*cl_buckets)[p_idx]) {
                const double* xu = b_x->data() + u * f;
                const double bwu = b_bw[u];
                const double uscu = b_usc[u];
                if (bwu > 0.0) {
                    has_w = true;
                    for (size_t r = 0; r < f; ++r) {
                        const double bwr = bwu * xu[r];
                        for (size_t c = r; c < f; ++c) m_p[r * f + c] += bwr * xu[c];
                    }
                }
                for (size_t r = 0; r < f; ++r) g_p[r] += uscu * xu[r];
            }
        } else {
            for (size_t i : cluster_members[p_idx]) {
                const double* xi = x_ptr + i * f;
                const double bwi = bw[i];
                const double usi = u_sc[i];
                if (bwi > 0.0) {
                    has_w = true;
                    for (size_t r = 0; r < f; ++r) {
                        const double bwr = bwi * xi[r];
                        for (size_t c = r; c < f; ++c) m_p[r * f + c] += bwr * xi[c];
                    }
                }
                for (size_t r = 0; r < f; ++r) g_p[r] += usi * xi[r];
            }
        }
        for (size_t r = 0; r < f; ++r) {
            double s = 0.0;
            for (size_t c = 0; c < f; ++c) s += b_half[r * f + c] * g_p[c];
            bg_p[r] = s;
        }
        if (!has_w) {
            double sp = 0.0;
            for (size_t r = 0; r < f; ++r) sp += v_w[r] * bg_p[r];
            sum_z2 += sp * sp;
            continue;
        }
        for (size_t r = 0; r < f; ++r) {
            for (size_t c = 0; c < r; ++c) m_p[r * f + c] = m_p[c * f + r];
        }
        for (size_t r = 0; r < f; ++r) {
            for (size_t c = 0; c < f; ++c) {
                double s = 0.0;
                for (size_t m = 0; m < f; ++m) s += m_p[r * f + m] * b_half[m * f + c];
                tmp_f[r * f + c] = s;
            }
        }
        for (size_t r = 0; r < f; ++r) {
            for (size_t c = r; c < f; ++c) {
                double s = 0.0;
                for (size_t m = 0; m < f; ++m) s += b_half[r * f + m] * tmp_f[m * f + c];
                s_p_mat[r * f + c] = s;
                s_p_mat[c * f + r] = s;
            }
        }
        symmetric_eigh(s_p_mat.data(), f, eig_work, lam_p, q_p);
        double proj_unit_sq = 0.0, cl_info = 0.0;
        for (size_t j = 0; j < f; ++j) {
            double vtj = 0.0, bgj = 0.0;
            for (size_t r = 0; r < f; ++r) {
                const double qrj = q_p[r * f + j];
                vtj += qrj * v_w[r];
                bgj += qrj * bg_p[r];
            }
            vt[j] = vtj;
            bg_t[j] = bgj;
            if (lam_p[j] >= 1.0 - 1e-6) proj_unit_sq += vtj * vtj;
            if (lam_p[j] > 0.0) cl_info += lam_p[j] * vtj * vtj;
        }
        if (proj_unit_sq > 1e-8 * v_norm2) return;
        if (cl_info > 1e-30 * v_norm2) ++n_act;
        double sp = 0.0, ab = 0.0, b2 = 0.0;
        for (size_t j = 0; j < f; ++j) {
            const bool is_unit = (lam_p[j] >= 1.0 - 1e-6);
            const double lj = std::clamp(lam_p[j], 0.0, 1.0 - 1e-12);
            const double inv_s = is_unit ? 0.0 : (1.0 / std::sqrt(1.0 - lj));
            sp += inv_s * vt[j] * bg_t[j];
            const double aj = inv_s * vt[j];
            const double bj = lj * aj;
            b_t[j] = bj;
            ab += aj * bj;
            b2 += bj * bj;
        }
        sum_z2 += sp * sp;
        tr_k += ab - b2;
        sum_ab2 += ab * ab;
        sum_ab_b2 += ab * b2;
        for (size_t r = 0; r < f; ++r) {
            double s = 0.0;
            for (size_t j = 0; j < f; ++j) s += q_p[r * f + j] * b_t[j];
            b_p[r] = s;
        }
        for (size_t r = 0; r < f; ++r) {
            for (size_t c = r; c < f; ++c) g_sum[r * f + c] += b_p[r] * b_p[c];
        }
    }
    double g_frob2 = 0.0;
    for (size_t r = 0; r < f; ++r) {
        const double diag = g_sum[r * f + r];
        g_frob2 += diag * diag;
        for (size_t c = r + 1; c < f; ++c) {
            const double off = g_sum[r * f + c];
            g_frob2 += 2.0 * off * off;
        }
    }
    const double tr_k2 = std::max(sum_ab2 - 2.0 * sum_ab_b2 + g_frob2, 0.0);
    const double df_raw = (tr_k > 1e-30 && tr_k2 > 1e-30) ? ((tr_k * tr_k) / tr_k2) : 0.0;
    if (!(n_act >= 2 && df_raw >= 1.0 - 1e-5)) return;
    out_rep = true;
    out_var_cr2 = std::max(sum_z2, 1e-6 * out_model_var);
    out_df_bm = std::clamp(df_raw, 1.0, std::max(static_cast<double>(cluster_members.size()) - 1.0, 1.0));
}

int validate_csr(const int64_t* indptr, const int32_t* indices, const double* data,
                 size_t rows, size_t cols) {
    if (!indptr) return -1;
    const int64_t nnz = indptr[rows];
    if (indptr[0] != 0 || nnz < 0) return -4;
    for (size_t g = 0; g < rows; ++g) {
        if (indptr[g] > indptr[g + 1] || indptr[g + 1] > nnz) return -4;
    }
    if (nnz && (!indices || !data)) return -1;
    for (int64_t j = 0; j < nnz; ++j) {
        if (indices[j] < 0 || static_cast<size_t>(indices[j]) >= cols) return -4;
    }
    return 0;
}

// =========================================================================
// Runtime-dispatched FMV / target_clones leaf kernels for fit_csr_layout
// =========================================================================

QUICKMAFFS_TARGET_CLONES
static void sparse_clamp_hat_h_kernel(
    const double* bw_buf, double* out_h, size_t bs, size_t be, double qf, double hi_cap
) {
    for (size_t i = bs; i < be; ++i) {
        const double v = bw_buf[i] * qf;
        out_h[i] = (v < 0.0) ? 0.0 : ((v > hi_cap) ? hi_cap : v);
    }
}

// 1. PASS 1 warm-start bucket kernel
#if QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_TARGET_AVX512DQ QUICKMAFFS_NOINLINE
static void sparse_pass1_ws_bucket_kernel_avx512(
    const double* y_row, const double* off_g, const double* h_w,
    size_t bs, size_t be, double xb, double c_huber, const HuberMomentLut& lut_huber,
    double& s_g_out, double& s_b_out
) {
    constexpr double PHI_WS = 0.2;
    constexpr double INV_PHI_WS = 5.0;
    const __m512d vc = _mm512_set1_pd(c_huber);
    const __m512d vneg_c = _mm512_set1_pd(-c_huber);
    const __m512d vm_cap = _mm512_set1_pd(std::min(1.0, c_huber));
    const __m512d vm_floor = _mm512_set1_pd(1e-8);
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d v0 = _mm512_setzero_pd();
    const __m512d vmu_lut = _mm512_set1_pd(HuberMomentLut::MU_MIN_VALID);
    const __m512d veta_lo = _mm512_set1_pd(-20.0);
    const __m512d veta_hi = _mm512_set1_pd(40.0);
    const __m512d vphi = _mm512_set1_pd(PHI_WS);
    const __m512d vinv_phi = _mm512_set1_pd(INV_PHI_WS);
    const __m512d vxb = _mm512_set1_pd(xb);
    __m512d vsum_g = v0, vsum_b = v0;
    double s_g = 0.0, s_b = 0.0;
    size_t i = bs;
    for (; i + 8 <= be; i += 8) {
        const __m512d veta = _mm512_min_pd(_mm512_max_pd(
            _mm512_add_pd(_mm512_loadu_pd(off_g + i), vxb), veta_lo), veta_hi);
        const __m512d vm = avx512_exp_clamped_exact(veta);
        const __m512d vpm = _mm512_mul_pd(vphi, vm);
        const __m512d vden = _mm512_add_pd(v1, vpm);
        const __m512d viden = avx512_rcp_exact(vden);
        const __m512d vv = _mm512_mul_pd(vm, vden);
        const __m512d visd = avx512_rsqrt_exact(vv);
        const __m512d vsd = _mm512_mul_pd(vv, visd);
        const __m512d vcsd = _mm512_mul_pd(vc, vsd);
        const __m512d vhi = _mm512_add_pd(vm, vcsd);
        const __m512d vlo = _mm512_sub_pd(vm, vcsd);
        const __mmask8 ok = _mm512_cmp_pd_mask(vm, vmu_lut, _CMP_LT_OQ)
                          & avx512_small_k_safe_mask(vlo, vhi);
        if (__builtin_expect(ok == 0xFF, 1)) {
            __m512d va, vm_val;
            avx512_nb_huber_am_small_k(
                vm, vphi, vinv_phi, vpm, viden, visd, vhi, vc, vm_cap, vm_floor, va, vm_val);
            const __m512d vy = _mm512_max_pd(_mm512_loadu_pd(y_row + i), v0);
            const __m512d vr = _mm512_mul_pd(_mm512_sub_pd(vy, vm), visd);
            const __m512d vpsi = _mm512_sub_pd(_mm512_min_pd(_mm512_max_pd(vr, vneg_c), vc), va);
            const __m512d vhw = _mm512_loadu_pd(h_w + i);
            vsum_g = _mm512_add_pd(vsum_g, _mm512_mul_pd(_mm512_mul_pd(vhw, _mm512_mul_pd(vm, visd)), vpsi));
            vsum_b = _mm512_add_pd(vsum_b, _mm512_mul_pd(_mm512_mul_pd(vhw, _mm512_mul_pd(vm, viden)), vm_val));
        } else {
            alignas(64) double eta_b[8];
            _mm512_store_pd(eta_b, veta);
            for (size_t j = 0; j < 8; ++j) {
                const double mui = std::exp(eta_b[j]);
                const double pm_ws = PHI_WS * mui;
                const double inv_den_ws = 1.0 / (1.0 + pm_ws);
                const double v_ws = mui * (1.0 + pm_ws);
                const double sd_ws = std::sqrt(v_ws);
                const double inv_sd_ws = 1.0 / sd_ws;
                double a_ws, m_ws;
                lut_huber.eval_am_precomp(
                    mui, PHI_WS, INV_PHI_WS, pm_ws, inv_den_ws,
                    v_ws, sd_ws, inv_sd_ws, a_ws, m_ws);
                const double psi_ws =
                    std::clamp((std::max(y_row[i + j], 0.0) - mui) / sd_ws, -c_huber, c_huber) - a_ws;
                s_g += h_w[i + j] * (mui / sd_ws) * psi_ws;
                s_b += h_w[i + j] * (mui * inv_den_ws) * std::max(m_ws, 1e-8);
            }
        }
    }
    for (; i < be; ++i) {
        const double mui = std::exp(std::clamp(off_g[i] + xb, -20.0, 40.0));
        const double pm_ws = PHI_WS * mui;
        const double inv_den_ws = 1.0 / (1.0 + pm_ws);
        const double v_ws = mui * (1.0 + pm_ws);
        const double sd_ws = std::sqrt(v_ws);
        const double inv_sd_ws = 1.0 / sd_ws;
        double a_ws, m_ws;
        lut_huber.eval_am_precomp(
            mui, PHI_WS, INV_PHI_WS, pm_ws, inv_den_ws, v_ws, sd_ws, inv_sd_ws, a_ws, m_ws);
        const double psi_ws =
            std::clamp((std::max(y_row[i], 0.0) - mui) * inv_sd_ws, -c_huber, c_huber) - a_ws;
        s_g += h_w[i] * (mui * inv_sd_ws) * psi_ws;
        s_b += h_w[i] * (mui * inv_den_ws) * std::max(m_ws, 1e-8);
    }
    s_g_out = s_g + _mm512_reduce_add_pd(vsum_g);
    s_b_out = s_b + _mm512_reduce_add_pd(vsum_b);
}
#endif

[[maybe_unused]] static inline void sparse_pass1_ws_bucket_scalar_body(
    const double* y_row, const double* off_g, const double* h_w,
    size_t bs, size_t be, double xb, double c_huber, const HuberMomentLut& lut_huber,
    double& s_g_out, double& s_b_out
) {
    constexpr double PHI_WS = 0.2;
    constexpr double INV_PHI_WS = 5.0;
    double s_g = 0.0, s_b = 0.0;
    for (size_t i = bs; i < be; ++i) {
        const double mui = std::exp(std::clamp(off_g[i] + xb, -20.0, 40.0));
        const double pm_ws = PHI_WS * mui;
        const double inv_den_ws = 1.0 / (1.0 + pm_ws);
        const double v_ws = mui * (1.0 + pm_ws);
        const double sd_ws = std::sqrt(v_ws);
        const double inv_sd_ws = 1.0 / sd_ws;
        double a_ws, m_ws;
        lut_huber.eval_am_precomp(
            mui, PHI_WS, INV_PHI_WS, pm_ws, inv_den_ws, v_ws, sd_ws, inv_sd_ws, a_ws, m_ws);
        const double psi_ws =
            std::clamp((std::max(y_row[i], 0.0) - mui) * inv_sd_ws, -c_huber, c_huber) - a_ws;
        s_g += h_w[i] * (mui * inv_sd_ws) * psi_ws;
        s_b += h_w[i] * (mui * inv_den_ws) * std::max(m_ws, 1e-8);
    }
    s_g_out = s_g;
    s_b_out = s_b;
}

#if QUICKMAFFS_HAS_RUNTIME_ISA
[[maybe_unused]] QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static void sparse_pass1_ws_bucket_kernel_avx2(
    const double* y_row, const double* off_g, const double* h_w,
    size_t bs, size_t be, double xb, double c_huber, const HuberMomentLut& lut_huber,
    double& s_g_out, double& s_b_out
) {
    sparse_pass1_ws_bucket_scalar_body(y_row, off_g, h_w, bs, be, xb, c_huber, lut_huber, s_g_out, s_b_out);
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA || !QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_NOINLINE
static void sparse_pass1_ws_bucket_kernel_default(
    const double* y_row, const double* off_g, const double* h_w,
    size_t bs, size_t be, double xb, double c_huber, const HuberMomentLut& lut_huber,
    double& s_g_out, double& s_b_out
) {
    sparse_pass1_ws_bucket_scalar_body(y_row, off_g, h_w, bs, be, xb, c_huber, lut_huber, s_g_out, s_b_out);
}
#endif

static inline void sparse_pass1_ws_bucket_kernel(
    const double* y_row, const double* off_g, const double* h_w,
    size_t bs, size_t be, double xb, double c_huber, const HuberMomentLut& lut_huber,
    double& s_g_out, double& s_b_out
) {
#if QUICKMAFFS_HAS_RUNTIME_ISA
    const int tier = quickmaffs_runtime_isa_tier();
    if (tier >= 2) {
        sparse_pass1_ws_bucket_kernel_avx512(y_row, off_g, h_w, bs, be, xb, c_huber, lut_huber, s_g_out, s_b_out);
        return;
    }
    if (tier == 1) {
        sparse_pass1_ws_bucket_kernel_avx2(y_row, off_g, h_w, bs, be, xb, c_huber, lut_huber, s_g_out, s_b_out);
        return;
    }
    sparse_pass1_ws_bucket_kernel_default(y_row, off_g, h_w, bs, be, xb, c_huber, lut_huber, s_g_out, s_b_out);
#elif QUICKMAFFS_HAS_AVX512_INTRINSICS
    sparse_pass1_ws_bucket_kernel_avx512(y_row, off_g, h_w, bs, be, xb, c_huber, lut_huber, s_g_out, s_b_out);
#else
    sparse_pass1_ws_bucket_kernel_default(y_row, off_g, h_w, bs, be, xb, c_huber, lut_huber, s_g_out, s_b_out);
#endif
}

// 2. Bucket clamped exp -> mu_buf
#if QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_TARGET_AVX512DQ QUICKMAFFS_NOINLINE
static void sparse_bucket_exp_mu_kernel_avx512(
    const double* off_g, size_t bs, size_t be, double xb, double* mu_out
) {
    const __m512d veta_lo = _mm512_set1_pd(-20.0);
    const __m512d veta_hi = _mm512_set1_pd(40.0);
    const __m512d vxb = _mm512_set1_pd(xb);
    size_t i = bs;
    for (; i + 8 <= be; i += 8) {
        const __m512d veta = _mm512_min_pd(_mm512_max_pd(
            _mm512_add_pd(_mm512_loadu_pd(off_g + i), vxb), veta_lo), veta_hi);
        _mm512_storeu_pd(mu_out + i, avx512_exp_clamped_exact(veta));
    }
    for (; i < be; ++i) {
        mu_out[i] = std::exp(std::clamp(off_g[i] + xb, -20.0, 40.0));
    }
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA
[[maybe_unused]] QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static void sparse_bucket_exp_mu_kernel_avx2(
    const double* off_g, size_t bs, size_t be, double xb, double* mu_out
) {
    for (size_t i = bs; i < be; ++i) mu_out[i] = std::exp(std::clamp(off_g[i] + xb, -20.0, 40.0));
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA || !QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_NOINLINE
static void sparse_bucket_exp_mu_kernel_default(
    const double* off_g, size_t bs, size_t be, double xb, double* mu_out
) {
    for (size_t i = bs; i < be; ++i) mu_out[i] = std::exp(std::clamp(off_g[i] + xb, -20.0, 40.0));
}
#endif

static inline void sparse_bucket_exp_mu_kernel(
    const double* off_g, size_t bs, size_t be, double xb, double* mu_out
) {
#if QUICKMAFFS_HAS_RUNTIME_ISA
    const int tier = quickmaffs_runtime_isa_tier();
    if (tier >= 2) {
        sparse_bucket_exp_mu_kernel_avx512(off_g, bs, be, xb, mu_out);
        return;
    }
    if (tier == 1) {
        sparse_bucket_exp_mu_kernel_avx2(off_g, bs, be, xb, mu_out);
        return;
    }
    sparse_bucket_exp_mu_kernel_default(off_g, bs, be, xb, mu_out);
#elif QUICKMAFFS_HAS_AVX512_INTRINSICS
    sparse_bucket_exp_mu_kernel_avx512(off_g, bs, be, xb, mu_out);
#else
    sparse_bucket_exp_mu_kernel_default(off_g, bs, be, xb, mu_out);
#endif
}

// 3. IRLS phase bucket kernel
#if QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_TARGET_AVX512DQ QUICKMAFFS_NOINLINE
static void sparse_irls_phase_bucket_kernel_avx512(
    const double* y_row, const double* off_g, const double* sw_hw,
    size_t bs, size_t be, double xb, double phii, double inv_phii, double c_huber,
    const HuberMomentLut& lut_huber, double& s_g_out, double& s_b_out
) {
    const __m512d vc = _mm512_set1_pd(c_huber);
    const __m512d vneg_c = _mm512_set1_pd(-c_huber);
    const __m512d vm_cap = _mm512_set1_pd(std::min(1.0, c_huber));
    const __m512d vm_floor = _mm512_set1_pd(1e-8);
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vmu_lut = _mm512_set1_pd(HuberMomentLut::MU_MIN_VALID);
    const __m512d veta_lo = _mm512_set1_pd(-20.0);
    const __m512d veta_hi = _mm512_set1_pd(40.0);
    const __m512d vxb = _mm512_set1_pd(xb);
    const __m512d vphi = _mm512_set1_pd(phii);
    const __m512d vinv_phi = _mm512_set1_pd(inv_phii);
    __m512d vsum_g = _mm512_setzero_pd(), vsum_b = _mm512_setzero_pd();
    double s_g = 0.0, s_b = 0.0;
    size_t i = bs;
    for (; i + 8 <= be; i += 8) {
        const __m512d veta = _mm512_min_pd(_mm512_max_pd(
            _mm512_add_pd(_mm512_loadu_pd(off_g + i), vxb), veta_lo), veta_hi);
        const __m512d vm = avx512_exp_clamped_exact(veta);
        const __m512d vpm = _mm512_mul_pd(vphi, vm);
        const __m512d vden = _mm512_add_pd(v1, vpm);
        const __m512d viden = avx512_rcp_exact(vden);
        const __m512d vv = _mm512_mul_pd(vm, vden);
        const __m512d visd = avx512_rsqrt_exact(vv);
        const __m512d vsd = _mm512_mul_pd(vv, visd);
        const __m512d vcsd = _mm512_mul_pd(vc, vsd);
        const __m512d vhi = _mm512_add_pd(vm, vcsd);
        const __m512d vlo = _mm512_sub_pd(vm, vcsd);
        const __mmask8 ok = _mm512_cmp_pd_mask(vm, vmu_lut, _CMP_LT_OQ)
                          & avx512_small_k_safe_mask(vlo, vhi);
        if (__builtin_expect(ok == 0xFF, 1)) {
            __m512d va, vm_val;
            avx512_nb_huber_am_small_k(
                vm, vphi, vinv_phi, vpm, viden, visd, vhi, vc, vm_cap, vm_floor, va, vm_val);
            const __m512d vy = _mm512_loadu_pd(y_row + i);
            const __m512d vr = _mm512_mul_pd(_mm512_sub_pd(vy, vm), visd);
            const __m512d vpsi = _mm512_sub_pd(_mm512_min_pd(_mm512_max_pd(vr, vneg_c), vc), va);
            const __m512d vsw = _mm512_loadu_pd(sw_hw + i);
            vsum_g = _mm512_add_pd(vsum_g, _mm512_mul_pd(_mm512_mul_pd(vsw, _mm512_mul_pd(vm, visd)), vpsi));
            vsum_b = _mm512_add_pd(vsum_b, _mm512_mul_pd(_mm512_mul_pd(vsw, _mm512_mul_pd(vm, viden)), vm_val));
        } else {
            alignas(64) double eta_b[8];
            _mm512_store_pd(eta_b, veta);
            for (size_t j = 0; j < 8; ++j) {
                const double mui = std::exp(eta_b[j]);
                const double pm_j = phii * mui;
                const double inv_den_j = 1.0 / (1.0 + pm_j);
                const double v_j = mui * (1.0 + pm_j);
                const double sd_j = std::sqrt(v_j);
                const double inv_sd_j = 1.0 / sd_j;
                double a_i, m_i;
                lut_huber.eval_am_precomp(mui, phii, inv_phii, pm_j, inv_den_j, v_j, sd_j, inv_sd_j, a_i, m_i);
                const double psi_adj = std::clamp((y_row[i + j] - mui) / sd_j, -c_huber, c_huber) - a_i;
                s_g += sw_hw[i + j] * (mui / sd_j) * psi_adj;
                s_b += sw_hw[i + j] * (mui * inv_den_j) * std::max(m_i, 1e-8);
            }
        }
    }
    for (; i < be; ++i) {
        const double mui = std::exp(std::clamp(off_g[i] + xb, -20.0, 40.0));
        const double pm = phii * mui;
        const double inv_denom_nb = 1.0 / (1.0 + pm);
        const double v_nb = mui * (1.0 + pm);
        const double sd_nb = std::sqrt(v_nb);
        const double inv_sd_nb = 1.0 / sd_nb;
        double a_i, m_i;
        lut_huber.eval_am_precomp(mui, phii, inv_phii, pm, inv_denom_nb, v_nb, sd_nb, inv_sd_nb, a_i, m_i);
        const double psi_adj = std::clamp((y_row[i] - mui) * inv_sd_nb, -c_huber, c_huber) - a_i;
        s_g += sw_hw[i] * (mui * inv_sd_nb) * psi_adj;
        s_b += sw_hw[i] * (mui * inv_denom_nb) * std::max(m_i, 1e-8);
    }
    s_g_out = s_g + _mm512_reduce_add_pd(vsum_g);
    s_b_out = s_b + _mm512_reduce_add_pd(vsum_b);
}
#endif

[[maybe_unused]] static inline void sparse_irls_phase_bucket_scalar_body(
    const double* y_row, const double* off_g, const double* sw_hw,
    size_t bs, size_t be, double xb, double phii, double inv_phii, double c_huber,
    const HuberMomentLut& lut_huber, double& s_g_out, double& s_b_out
) {
    double s_g = 0.0, s_b = 0.0;
    for (size_t i = bs; i < be; ++i) {
        const double mui = std::exp(std::clamp(off_g[i] + xb, -20.0, 40.0));
        const double pm = phii * mui;
        const double inv_denom_nb = 1.0 / (1.0 + pm);
        const double v_nb = mui * (1.0 + pm);
        const double sd_nb = std::sqrt(v_nb);
        const double inv_sd_nb = 1.0 / sd_nb;
        double a_i, m_i;
        lut_huber.eval_am_precomp(mui, phii, inv_phii, pm, inv_denom_nb, v_nb, sd_nb, inv_sd_nb, a_i, m_i);
        const double psi_adj = std::clamp((y_row[i] - mui) * inv_sd_nb, -c_huber, c_huber) - a_i;
        s_g += sw_hw[i] * (mui * inv_sd_nb) * psi_adj;
        s_b += sw_hw[i] * (mui * inv_denom_nb) * std::max(m_i, 1e-8);
    }
    s_g_out = s_g;
    s_b_out = s_b;
}

#if QUICKMAFFS_HAS_RUNTIME_ISA
[[maybe_unused]] QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static void sparse_irls_phase_bucket_kernel_avx2(
    const double* y_row, const double* off_g, const double* sw_hw,
    size_t bs, size_t be, double xb, double phii, double inv_phii, double c_huber,
    const HuberMomentLut& lut_huber, double& s_g_out, double& s_b_out
) {
    sparse_irls_phase_bucket_scalar_body(
        y_row, off_g, sw_hw, bs, be, xb, phii, inv_phii, c_huber, lut_huber, s_g_out, s_b_out);
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA || !QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_NOINLINE
static void sparse_irls_phase_bucket_kernel_default(
    const double* y_row, const double* off_g, const double* sw_hw,
    size_t bs, size_t be, double xb, double phii, double inv_phii, double c_huber,
    const HuberMomentLut& lut_huber, double& s_g_out, double& s_b_out
) {
    sparse_irls_phase_bucket_scalar_body(
        y_row, off_g, sw_hw, bs, be, xb, phii, inv_phii, c_huber, lut_huber, s_g_out, s_b_out);
}
#endif

static inline void sparse_irls_phase_bucket_kernel(
    const double* y_row, const double* off_g, const double* sw_hw,
    size_t bs, size_t be, double xb, double phii, double inv_phii, double c_huber,
    const HuberMomentLut& lut_huber, double& s_g_out, double& s_b_out
) {
#if QUICKMAFFS_HAS_RUNTIME_ISA
    const int tier = quickmaffs_runtime_isa_tier();
    if (tier >= 2) {
        sparse_irls_phase_bucket_kernel_avx512(
            y_row, off_g, sw_hw, bs, be, xb, phii, inv_phii, c_huber, lut_huber, s_g_out, s_b_out);
        return;
    }
    if (tier == 1) {
        sparse_irls_phase_bucket_kernel_avx2(
            y_row, off_g, sw_hw, bs, be, xb, phii, inv_phii, c_huber, lut_huber, s_g_out, s_b_out);
        return;
    }
    sparse_irls_phase_bucket_kernel_default(
        y_row, off_g, sw_hw, bs, be, xb, phii, inv_phii, c_huber, lut_huber, s_g_out, s_b_out);
#elif QUICKMAFFS_HAS_AVX512_INTRINSICS
    sparse_irls_phase_bucket_kernel_avx512(
        y_row, off_g, sw_hw, bs, be, xb, phii, inv_phii, c_huber, lut_huber, s_g_out, s_b_out);
#else
    sparse_irls_phase_bucket_kernel_default(
        y_row, off_g, sw_hw, bs, be, xb, phii, inv_phii, c_huber, lut_huber, s_g_out, s_b_out);
#endif
}

// 4. IRLS phase non-bucket kernel
#if QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_TARGET_AVX512DQ QUICKMAFFS_NOINLINE
static size_t sparse_irls_phase_nobucket_kernel_avx512(
    const double* y_row, const double* off_g, const double* sw_hw,
    const double* x_ptr, const double* x_col, size_t n, size_t n_pad, size_t f,
    const double* b_g, const size_t* group_inv, const double* phi_g, const double* inv_phi_g,
    double c_huber, const HuberMomentLut& lut_huber, double* grad, double* hess
) {
    const __m512d vc = _mm512_set1_pd(c_huber);
    const __m512d vneg_c = _mm512_set1_pd(-c_huber);
    const __m512d vm_cap = _mm512_set1_pd(std::min(1.0, c_huber));
    const __m512d vm_floor = _mm512_set1_pd(1e-8);
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d v0 = _mm512_setzero_pd();
    const __m512d vmu_lut = _mm512_set1_pd(HuberMomentLut::MU_MIN_VALID);
    const __m512d veta_lo = _mm512_set1_pd(-20.0);
    const __m512d veta_hi = _mm512_set1_pd(40.0);
    const bool fast_acc = (f <= 16);
    __m512d vgrad[16];
    __m512d vhess[136];
    if (fast_acc) {
        for (size_t r = 0; r < f; ++r) vgrad[r] = v0;
        const size_t tri = (f * (f + 1)) / 2;
        for (size_t t_idx = 0; t_idx < tri; ++t_idx) vhess[t_idx] = v0;
    }
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        alignas(64) double phi_b[8], inv_phi_b[8], gsc_b[8], bw_b[8];
        __m512d veta = _mm512_loadu_pd(off_g + i);
        for (size_t col = 0; col < f; ++col) {
            veta = _mm512_fmadd_pd(_mm512_set1_pd(b_g[col]), _mm512_loadu_pd(x_col + col * n_pad + i), veta);
        }
        for (size_t j = 0; j < 8; ++j) {
            const size_t gk = group_inv[i + j];
            phi_b[j] = phi_g[gk];
            inv_phi_b[j] = inv_phi_g[gk];
        }
        veta = _mm512_min_pd(_mm512_max_pd(veta, veta_lo), veta_hi);
        const __m512d vm = avx512_exp_clamped_exact(veta);
        const __m512d vphi = _mm512_load_pd(phi_b);
        const __m512d vinv_phi = _mm512_load_pd(inv_phi_b);
        const __m512d vpm = _mm512_mul_pd(vphi, vm);
        const __m512d vden = _mm512_add_pd(v1, vpm);
        const __m512d viden = avx512_rcp_exact(vden);
        const __m512d vv = _mm512_mul_pd(vm, vden);
        const __m512d visd = avx512_rsqrt_exact(vv);
        const __m512d vsd = _mm512_mul_pd(vv, visd);
        const __m512d vcsd = _mm512_mul_pd(vc, vsd);
        const __m512d vhi = _mm512_add_pd(vm, vcsd);
        const __m512d vlo = _mm512_sub_pd(vm, vcsd);
        const __mmask8 ok = _mm512_cmp_pd_mask(vm, vmu_lut, _CMP_LT_OQ)
                          & avx512_small_k_safe_mask(vlo, vhi);
        __m512d vgsc, vbw;
        if (__builtin_expect(ok == 0xFF, 1)) {
            __m512d va, vm_val;
            avx512_nb_huber_am_small_k(
                vm, vphi, vinv_phi, vpm, viden, visd, vhi, vc, vm_cap, vm_floor, va, vm_val);
            const __m512d vy = _mm512_loadu_pd(y_row + i);
            const __m512d vr = _mm512_mul_pd(_mm512_sub_pd(vy, vm), visd);
            const __m512d vpsi = _mm512_sub_pd(_mm512_min_pd(_mm512_max_pd(vr, vneg_c), vc), va);
            const __m512d vsw = _mm512_loadu_pd(sw_hw + i);
            vgsc = _mm512_mul_pd(_mm512_mul_pd(vsw, _mm512_mul_pd(vm, visd)), vpsi);
            vbw = _mm512_mul_pd(_mm512_mul_pd(vsw, _mm512_mul_pd(vm, viden)), vm_val);
        } else {
            alignas(64) double eta_b[8];
            _mm512_store_pd(eta_b, veta);
            for (size_t j = 0; j < 8; ++j) {
                const double mui = std::exp(eta_b[j]);
                const double pm_j = phi_b[j] * mui;
                const double inv_den_j = 1.0 / (1.0 + pm_j);
                const double v_j = mui * (1.0 + pm_j);
                const double sd_j = std::sqrt(v_j);
                const double inv_sd_j = 1.0 / sd_j;
                double a_i, m_i;
                lut_huber.eval_am_precomp(mui, phi_b[j], inv_phi_b[j], pm_j, inv_den_j, v_j, sd_j, inv_sd_j, a_i, m_i);
                const double psi_adj = std::clamp((y_row[i + j] - mui) / sd_j, -c_huber, c_huber) - a_i;
                gsc_b[j] = sw_hw[i + j] * (mui / sd_j) * psi_adj;
                bw_b[j] = sw_hw[i + j] * (mui * inv_den_j) * std::max(m_i, 1e-8);
            }
            vgsc = _mm512_load_pd(gsc_b);
            vbw = _mm512_load_pd(bw_b);
        }
        if (fast_acc) {
            size_t h_idx = 0;
            for (size_t r = 0; r < f; ++r) {
                const __m512d vxr = _mm512_loadu_pd(x_col + r * n_pad + i);
                vgrad[r] = _mm512_fmadd_pd(vgsc, vxr, vgrad[r]);
                const __m512d vbwr = _mm512_mul_pd(vbw, vxr);
                for (size_t c = r; c < f; ++c) {
                    const __m512d vxc = _mm512_loadu_pd(x_col + c * n_pad + i);
                    vhess[h_idx] = _mm512_fmadd_pd(vbwr, vxc, vhess[h_idx]);
                    ++h_idx;
                }
            }
        } else {
            _mm512_store_pd(gsc_b, vgsc);
            _mm512_store_pd(bw_b, vbw);
            for (size_t j = 0; j < 8; ++j) {
                const double* xij = x_ptr + (i + j) * f;
                const double g_sc = gsc_b[j], bw = bw_b[j];
                for (size_t r = 0; r < f; ++r) {
                    const double xir = xij[r];
                    grad[r] += g_sc * xir;
                    const double bwr = bw * xir;
                    double* h_row = hess + r * f;
                    for (size_t c = r; c < f; ++c) h_row[c] += bwr * xij[c];
                }
            }
        }
    }
    if (fast_acc) {
        size_t h_idx = 0;
        for (size_t r = 0; r < f; ++r) {
            grad[r] += _mm512_reduce_add_pd(vgrad[r]);
            double* h_row = hess + r * f;
            for (size_t c = r; c < f; ++c) h_row[c] += _mm512_reduce_add_pd(vhess[h_idx++]);
        }
    }
    return i;
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA
[[maybe_unused]] QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static size_t sparse_irls_phase_nobucket_kernel_avx2(
    const double*, const double*, const double*,
    const double*, const double*, size_t, size_t, size_t,
    const double*, const size_t*, const double*, const double*,
    double, const HuberMomentLut&, double*, double*
) { return 0; }
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA || !QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_NOINLINE
static size_t sparse_irls_phase_nobucket_kernel_default(
    const double*, const double*, const double*,
    const double*, const double*, size_t, size_t, size_t,
    const double*, const size_t*, const double*, const double*,
    double, const HuberMomentLut&, double*, double*
) { return 0; }
#endif

static inline size_t sparse_irls_phase_nobucket_kernel(
    const double* y_row, const double* off_g, const double* sw_hw,
    const double* x_ptr, const double* x_col, size_t n, size_t n_pad, size_t f,
    const double* b_g, const size_t* group_inv, const double* phi_g, const double* inv_phi_g,
    double c_huber, const HuberMomentLut& lut_huber, double* grad, double* hess
) {
#if QUICKMAFFS_HAS_RUNTIME_ISA
    const int tier = quickmaffs_runtime_isa_tier();
    if (tier >= 2) {
        return sparse_irls_phase_nobucket_kernel_avx512(
            y_row, off_g, sw_hw, x_ptr, x_col, n, n_pad, f,
            b_g, group_inv, phi_g, inv_phi_g, c_huber, lut_huber, grad, hess);
    }
    if (tier == 1) {
        return sparse_irls_phase_nobucket_kernel_avx2(
            y_row, off_g, sw_hw, x_ptr, x_col, n, n_pad, f,
            b_g, group_inv, phi_g, inv_phi_g, c_huber, lut_huber, grad, hess);
    }
    return sparse_irls_phase_nobucket_kernel_default(
        y_row, off_g, sw_hw, x_ptr, x_col, n, n_pad, f,
        b_g, group_inv, phi_g, inv_phi_g, c_huber, lut_huber, grad, hess);
#elif QUICKMAFFS_HAS_AVX512_INTRINSICS
    return sparse_irls_phase_nobucket_kernel_avx512(
        y_row, off_g, sw_hw, x_ptr, x_col, n, n_pad, f,
        b_g, group_inv, phi_g, inv_phi_g, c_huber, lut_huber, grad, hess);
#else
    return sparse_irls_phase_nobucket_kernel_default(
        y_row, off_g, sw_hw, x_ptr, x_col, n, n_pad, f,
        b_g, group_inv, phi_g, inv_phi_g, c_huber, lut_huber, grad, hess);
#endif
}

// 5. refresh_phi bucket kernel
#if QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_TARGET_AVX512DQ QUICKMAFFS_NOINLINE
static double sparse_refresh_phi_bucket_kernel_avx512(
    const double* off_g, const double* sw_hw_ref,
    size_t bs, size_t be, double xb, double phii, double inv_phii, double c_huber,
    const HuberMomentLut& lut_huber, double* mu_buf, double* bw_buf
) {
    const __m512d vc = _mm512_set1_pd(c_huber);
    const __m512d vm_cap = _mm512_set1_pd(std::min(1.0, c_huber));
    const __m512d vm_floor = _mm512_set1_pd(1e-8);
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vmu_lut = _mm512_set1_pd(HuberMomentLut::MU_MIN_VALID);
    const __m512d veta_lo = _mm512_set1_pd(-20.0);
    const __m512d veta_hi = _mm512_set1_pd(40.0);
    const __m512d vxb = _mm512_set1_pd(xb);
    const __m512d vphi = _mm512_set1_pd(phii);
    const __m512d vinv_phi = _mm512_set1_pd(inv_phii);
    __m512d vsum_b = _mm512_setzero_pd();
    double s_b = 0.0;
    size_t i = bs;
    for (; i + 8 <= be; i += 8) {
        const __m512d veta = _mm512_min_pd(_mm512_max_pd(
            _mm512_add_pd(_mm512_loadu_pd(off_g + i), vxb), veta_lo), veta_hi);
        const __m512d vm = avx512_exp_clamped_exact(veta);
        const __m512d vpm = _mm512_mul_pd(vphi, vm);
        const __m512d vden = _mm512_add_pd(v1, vpm);
        const __m512d viden = avx512_rcp_exact(vden);
        const __m512d vv = _mm512_mul_pd(vm, vden);
        const __m512d visd = avx512_rsqrt_exact(vv);
        const __m512d vsd = _mm512_mul_pd(vv, visd);
        const __m512d vcsd = _mm512_mul_pd(vc, vsd);
        const __m512d vhi = _mm512_add_pd(vm, vcsd);
        const __m512d vlo = _mm512_sub_pd(vm, vcsd);
        const __mmask8 ok = _mm512_cmp_pd_mask(vm, vmu_lut, _CMP_LT_OQ)
                          & avx512_small_k_safe_mask(vlo, vhi);
        if (__builtin_expect(ok == 0xFF, 1)) {
            _mm512_storeu_pd(mu_buf + i, vm);
            const __m512d vm_val = avx512_nb_huber_m_small_k(
                vm, vphi, vinv_phi, vpm, viden, visd, vhi, vc, vm_cap, vm_floor);
            const __m512d vsw = _mm512_loadu_pd(sw_hw_ref + i);
            const __m512d vbw = _mm512_mul_pd(_mm512_mul_pd(vsw, _mm512_mul_pd(vm, viden)), vm_val);
            _mm512_storeu_pd(bw_buf + i, vbw);
            vsum_b = _mm512_add_pd(vsum_b, vbw);
        } else {
            alignas(64) double eta_b[8];
            _mm512_store_pd(eta_b, veta);
            for (size_t j = 0; j < 8; ++j) {
                const double mui = std::exp(eta_b[j]);
                mu_buf[i + j] = mui;
                const double pm_j = phii * mui;
                const double inv_den_j = 1.0 / (1.0 + pm_j);
                const double v_j = mui * (1.0 + pm_j);
                const double sd_j = std::sqrt(v_j);
                const double m_i = lut_huber.eval_m_precomp(
                    mui, phii, inv_phii, pm_j, inv_den_j, v_j, sd_j, 1.0 / sd_j);
                const double bwi = sw_hw_ref[i + j] * (mui * inv_den_j) * std::max(m_i, 1e-8);
                bw_buf[i + j] = bwi;
                s_b += bwi;
            }
        }
    }
    for (; i < be; ++i) {
        const double mui = std::exp(std::clamp(off_g[i] + xb, -20.0, 40.0));
        mu_buf[i] = mui;
        const double pm = phii * mui;
        const double inv_den = 1.0 / (1.0 + pm);
        const double v_nb = mui * (1.0 + pm);
        const double sd_nb = std::sqrt(v_nb);
        const double m_i = lut_huber.eval_m_precomp(mui, phii, inv_phii, pm, inv_den, v_nb, sd_nb, 1.0 / sd_nb);
        const double bwi = sw_hw_ref[i] * (mui * inv_den) * std::max(m_i, 1e-8);
        bw_buf[i] = bwi;
        s_b += bwi;
    }
    return s_b + _mm512_reduce_add_pd(vsum_b);
}
#endif

[[maybe_unused]] static inline double sparse_refresh_phi_bucket_scalar_body(
    const double* off_g, const double* sw_hw_ref,
    size_t bs, size_t be, double xb, double phii, double inv_phii,
    const HuberMomentLut& lut_huber, double* mu_buf, double* bw_buf
) {
    double s_b = 0.0;
    for (size_t i = bs; i < be; ++i) {
        const double mui = std::exp(std::clamp(off_g[i] + xb, -20.0, 40.0));
        mu_buf[i] = mui;
        const double pm = phii * mui;
        const double inv_den = 1.0 / (1.0 + pm);
        const double v_nb = mui * (1.0 + pm);
        const double sd_nb = std::sqrt(v_nb);
        const double m_i = lut_huber.eval_m_precomp(mui, phii, inv_phii, pm, inv_den, v_nb, sd_nb, 1.0 / sd_nb);
        const double bwi = sw_hw_ref[i] * (mui * inv_den) * std::max(m_i, 1e-8);
        bw_buf[i] = bwi;
        s_b += bwi;
    }
    return s_b;
}

#if QUICKMAFFS_HAS_RUNTIME_ISA
[[maybe_unused]] QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static double sparse_refresh_phi_bucket_kernel_avx2(
    const double* off_g, const double* sw_hw_ref,
    size_t bs, size_t be, double xb, double phii, double inv_phii, double /*c_huber*/,
    const HuberMomentLut& lut_huber, double* mu_buf, double* bw_buf
) {
    return sparse_refresh_phi_bucket_scalar_body(
        off_g, sw_hw_ref, bs, be, xb, phii, inv_phii, lut_huber, mu_buf, bw_buf);
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA || !QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_NOINLINE
static double sparse_refresh_phi_bucket_kernel_default(
    const double* off_g, const double* sw_hw_ref,
    size_t bs, size_t be, double xb, double phii, double inv_phii, double /*c_huber*/,
    const HuberMomentLut& lut_huber, double* mu_buf, double* bw_buf
) {
    return sparse_refresh_phi_bucket_scalar_body(
        off_g, sw_hw_ref, bs, be, xb, phii, inv_phii, lut_huber, mu_buf, bw_buf);
}
#endif

static inline double sparse_refresh_phi_bucket_kernel(
    const double* off_g, const double* sw_hw_ref,
    size_t bs, size_t be, double xb, double phii, double inv_phii, double c_huber,
    const HuberMomentLut& lut_huber, double* mu_buf, double* bw_buf
) {
#if QUICKMAFFS_HAS_RUNTIME_ISA
    const int tier = quickmaffs_runtime_isa_tier();
    if (tier >= 2) {
        return sparse_refresh_phi_bucket_kernel_avx512(
            off_g, sw_hw_ref, bs, be, xb, phii, inv_phii, c_huber, lut_huber, mu_buf, bw_buf);
    }
    if (tier == 1) {
        return sparse_refresh_phi_bucket_kernel_avx2(
            off_g, sw_hw_ref, bs, be, xb, phii, inv_phii, c_huber, lut_huber, mu_buf, bw_buf);
    }
    return sparse_refresh_phi_bucket_kernel_default(
        off_g, sw_hw_ref, bs, be, xb, phii, inv_phii, c_huber, lut_huber, mu_buf, bw_buf);
#elif QUICKMAFFS_HAS_AVX512_INTRINSICS
    return sparse_refresh_phi_bucket_kernel_avx512(
        off_g, sw_hw_ref, bs, be, xb, phii, inv_phii, c_huber, lut_huber, mu_buf, bw_buf);
#else
    return sparse_refresh_phi_bucket_kernel_default(
        off_g, sw_hw_ref, bs, be, xb, phii, inv_phii, c_huber, lut_huber, mu_buf, bw_buf);
#endif
}

// 6. PASS 4 main bucket kernel (AVX-512 runs full bucket loop; AVX2/default returns false for scalar fallback)
#if QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_TARGET_AVX512DQ QUICKMAFFS_NOINLINE
static bool sparse_pass4_bucket_kernel_avx512(
    size_t n_buckets, const double* b_x, const size_t* b_start, const size_t* b_end, const size_t* b_grp,
    size_t f, const double* b_g, const double* phi_g, const double* inv_phi_g,
    const double* y_row, const double* off_g, const double* sw_hw,
    double c_huber, const HuberMomentLut& lut_huber,
    double* mu_buf, double* r_raw_buf, double* r1m_buf, double* psi_buf,
    double* u_sc, double* bw, double* mw,
    double* b_sum_mu, double* b_sum_bw, double* b_sum_mw, double* b_sum_usc,
    double* hess, uint8_t& within_range_g, double& sm_mu
) {
    const __m512d vc = _mm512_set1_pd(c_huber);
    const __m512d vneg_c = _mm512_set1_pd(-c_huber);
    const __m512d vc2 = _mm512_set1_pd(c_huber * c_huber);
    const __m512d vm_cap = _mm512_set1_pd(std::min(1.0, c_huber));
    const __m512d vq2_cap = _mm512_set1_pd(std::min(1.0, c_huber * c_huber));
    const __m512d vm_floor = _mm512_set1_pd(1e-8);
    const __m512d vvar_floor = _mm512_set1_pd(1e-12);
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vmu_lut = _mm512_set1_pd(HuberMomentLut::MU_MIN_VALID);
    const __m512d veta_lo = _mm512_set1_pd(-20.0);
    const __m512d veta_hi = _mm512_set1_pd(40.0);
    for (size_t u = 0; u < n_buckets; ++u) {
        const double* xu = b_x + u * f;
        double xb = 0.0;
        for (size_t j = 0; j < f; ++j) xb += b_g[j] * xu[j];
        const size_t gk = b_grp[u];
        const double phii = phi_g[gk];
        const double inv_phii = inv_phi_g[gk];
        const __m512d vxb = _mm512_set1_pd(xb);
        const __m512d vphi = _mm512_set1_pd(phii);
        const __m512d vinv_phi = _mm512_set1_pd(inv_phii);
        __m512d vsmu_u = _mm512_setzero_pd(), vsbw_u = _mm512_setzero_pd();
        __m512d vsmw_u = _mm512_setzero_pd(), vsusc_u = _mm512_setzero_pd();
        double s_mu_u = 0.0, s_bw_u = 0.0, s_mw_u = 0.0, s_usc_u = 0.0;
        size_t i = b_start[u];
        const size_t be = b_end[u];
        for (; i + 8 <= be; i += 8) {
            const __m512d veta_raw = _mm512_add_pd(_mm512_loadu_pd(off_g + i), vxb);
            if (__builtin_expect(_mm512_cmp_pd_mask(veta_raw, veta_hi, _CMP_GT_OQ) != 0, 0)) {
                within_range_g = 0;
            }
            const __m512d veta = _mm512_min_pd(_mm512_max_pd(veta_raw, veta_lo), veta_hi);
            const __m512d vm = avx512_exp_clamped_exact(veta);
            const __m512d vpm = _mm512_mul_pd(vphi, vm);
            const __m512d vden = _mm512_add_pd(v1, vpm);
            const __m512d viden = _mm512_div_pd(v1, vden);
            const __m512d vv = _mm512_add_pd(vm, _mm512_mul_pd(vpm, vm));
            const __m512d vsd = _mm512_sqrt_pd(vv);
            const __m512d visd = _mm512_div_pd(v1, vsd);
            const __m512d vy = _mm512_loadu_pd(y_row + i);
            const __m512d vr = _mm512_div_pd(_mm512_sub_pd(vy, vm), vsd);
            const __m512d vcsd = _mm512_mul_pd(vc, vsd);
            const __m512d vhi = _mm512_add_pd(vm, vcsd);
            const __m512d vlo = _mm512_sub_pd(vm, vcsd);
            const __mmask8 ok = _mm512_cmp_pd_mask(vm, vmu_lut, _CMP_LT_OQ)
                              & avx512_small_k_safe_mask(vlo, vhi);
            if (__builtin_expect(ok == 0xFF, 1)) {
                _mm512_storeu_pd(mu_buf + i, vm);
                _mm512_storeu_pd(r_raw_buf + i, vr);
                vsmu_u = _mm512_add_pd(vsmu_u, vm);
                __m512d va, vm_i, vq2, vr1m;
                avx512_nb_huber_ext4_small_k(
                    vm, vphi, vinv_phi, vpm, viden, visd, vhi, vc, vc2, vm_cap, vq2_cap,
                    va, vm_i, vq2, vr1m);
                const __m512d vpsi = _mm512_sub_pd(_mm512_min_pd(_mm512_max_pd(vr, vneg_c), vc), va);
                const __m512d vm_val = _mm512_max_pd(vm_i, vm_floor);
                const __m512d vvar = _mm512_max_pd(_mm512_fnmadd_pd(va, va, vq2), vvar_floor);
                _mm512_storeu_pd(r1m_buf + i, vr1m);
                _mm512_storeu_pd(psi_buf + i, vpsi);
                const __m512d vsw = _mm512_loadu_pd(sw_hw + i);
                const __m512d vsb = _mm512_mul_pd(vm, viden);
                const __m512d vusc = _mm512_mul_pd(_mm512_mul_pd(vsw, _mm512_mul_pd(vm, visd)), vpsi);
                const __m512d vbw = _mm512_mul_pd(_mm512_mul_pd(vsw, vsb), vm_val);
                const __m512d vmw = _mm512_mul_pd(_mm512_mul_pd(_mm512_mul_pd(vsw, vsw), vsb), vvar);
                _mm512_storeu_pd(u_sc + i, vusc);
                _mm512_storeu_pd(bw + i, vbw);
                _mm512_storeu_pd(mw + i, vmw);
                vsusc_u = _mm512_add_pd(vsusc_u, vusc);
                vsbw_u = _mm512_add_pd(vsbw_u, vbw);
                vsmw_u = _mm512_add_pd(vsmw_u, vmw);
            } else {
                for (size_t j = 0; j < 8; ++j) {
                    const size_t idx = i + j;
                    double eta_i = off_g[idx];
                    for (size_t col = 0; col < f; ++col) eta_i += b_g[col] * xu[col];
                    if (eta_i > 40.) within_range_g = 0;
                    const double mui = std::exp(std::clamp(eta_i, -20.0, 40.0));
                    mu_buf[idx] = mui;
                    s_mu_u += mui;
                    const double v_nb = mui + phii * mui * mui;
                    const double sd_nb = std::sqrt(v_nb);
                    const double r_nb = (y_row[idx] - mui) / sd_nb;
                    r_raw_buf[idx] = r_nb;
                    double a_i, m_i, q2_i, r1m_i, r2m_i, m3_i;
                    lut_huber.eval_ext(mui, phii, a_i, m_i, q2_i, r1m_i, r2m_i, m3_i);
                    const double psi_adj = std::clamp(r_nb, -c_huber, c_huber) - a_i;
                    const double m_val = std::max(m_i, 1e-8);
                    const double var_psi = std::max(q2_i - a_i * a_i, 1e-12);
                    r1m_buf[idx] = r1m_i;
                    psi_buf[idx] = psi_adj;
                    const double swi = sw_hw[idx];
                    const double sb = (mui * mui) / v_nb;
                    const double usci = swi * (mui / sd_nb) * psi_adj;
                    const double bwi = swi * sb * m_val;
                    const double mwi = (swi * swi) * sb * var_psi;
                    u_sc[idx] = usci; bw[idx] = bwi; mw[idx] = mwi;
                    s_usc_u += usci; s_bw_u += bwi; s_mw_u += mwi;
                }
            }
        }
        for (; i < be; ++i) {
            double eta = off_g[i];
            for (size_t col = 0; col < f; ++col) eta += b_g[col] * xu[col];
            if (eta > 40.) within_range_g = 0;
            const double mui = std::exp(std::clamp(eta, -20.0, 40.0));
            mu_buf[i] = mui;
            s_mu_u += mui;
            const double v_nb = mui + phii * mui * mui;
            const double sd_nb = std::sqrt(v_nb);
            const double r_nb = (y_row[i] - mui) / sd_nb;
            r_raw_buf[i] = r_nb;
            double a_i, m_i, q2_i, r1m_i, r2m_i, m3_i;
            lut_huber.eval_ext(mui, phii, a_i, m_i, q2_i, r1m_i, r2m_i, m3_i);
            const double psi_adj = std::clamp(r_nb, -c_huber, c_huber) - a_i;
            const double m_val = std::max(m_i, 1e-8);
            const double var_psi = std::max(q2_i - a_i * a_i, 1e-12);
            r1m_buf[i] = r1m_i;
            psi_buf[i] = psi_adj;
            const double swi = sw_hw[i];
            const double usci = swi * (mui / sd_nb) * psi_adj;
            const double bwi = swi * (mui * mui / v_nb) * m_val;
            const double mwi = (swi * swi) * (mui * mui / v_nb) * var_psi;
            u_sc[i] = usci; bw[i] = bwi; mw[i] = mwi;
            s_usc_u += usci; s_bw_u += bwi; s_mw_u += mwi;
        }
        s_mu_u += _mm512_reduce_add_pd(vsmu_u);
        s_bw_u += _mm512_reduce_add_pd(vsbw_u);
        s_mw_u += _mm512_reduce_add_pd(vsmw_u);
        s_usc_u += _mm512_reduce_add_pd(vsusc_u);
        sm_mu += s_mu_u;
        b_sum_mu[u] = s_mu_u;
        b_sum_bw[u] = s_bw_u;
        b_sum_mw[u] = s_mw_u;
        b_sum_usc[u] = s_usc_u;
        for (size_t r = 0; r < f; ++r) {
            const double bwr = s_bw_u * xu[r];
            double* h_row = hess + r * f;
            for (size_t c = r; c < f; ++c) h_row[c] += bwr * xu[c];
        }
    }
    return true;
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA
[[maybe_unused]] QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static bool sparse_pass4_bucket_kernel_avx2(
    size_t, const double*, const size_t*, const size_t*, const size_t*,
    size_t, const double*, const double*, const double*,
    const double*, const double*, const double*,
    double, const HuberMomentLut&,
    double*, double*, double*, double*, double*, double*, double*,
    double*, double*, double*, double*, double*, uint8_t&, double&
) { return false; }
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA || !QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_NOINLINE
static bool sparse_pass4_bucket_kernel_default(
    size_t, const double*, const size_t*, const size_t*, const size_t*,
    size_t, const double*, const double*, const double*,
    const double*, const double*, const double*,
    double, const HuberMomentLut&,
    double*, double*, double*, double*, double*, double*, double*,
    double*, double*, double*, double*, double*, uint8_t&, double&
) { return false; }
#endif

static inline bool sparse_pass4_bucket_kernel(
    size_t n_buckets, const double* b_x, const size_t* b_start, const size_t* b_end, const size_t* b_grp,
    size_t f, const double* b_g, const double* phi_g, const double* inv_phi_g,
    const double* y_row, const double* off_g, const double* sw_hw,
    double c_huber, const HuberMomentLut& lut_huber,
    double* mu_buf, double* r_raw_buf, double* r1m_buf, double* psi_buf,
    double* u_sc, double* bw, double* mw,
    double* b_sum_mu, double* b_sum_bw, double* b_sum_mw, double* b_sum_usc,
    double* hess, uint8_t& within_range_g, double& sm_mu
) {
#if QUICKMAFFS_HAS_RUNTIME_ISA
    const int tier = quickmaffs_runtime_isa_tier();
    if (tier >= 2) {
        return sparse_pass4_bucket_kernel_avx512(
            n_buckets, b_x, b_start, b_end, b_grp,
            f, b_g, phi_g, inv_phi_g, y_row, off_g, sw_hw,
            c_huber, lut_huber, mu_buf, r_raw_buf, r1m_buf, psi_buf,
            u_sc, bw, mw, b_sum_mu, b_sum_bw, b_sum_mw, b_sum_usc,
            hess, within_range_g, sm_mu);
    }
    if (tier == 1) {
        return sparse_pass4_bucket_kernel_avx2(
            n_buckets, b_x, b_start, b_end, b_grp,
            f, b_g, phi_g, inv_phi_g, y_row, off_g, sw_hw,
            c_huber, lut_huber, mu_buf, r_raw_buf, r1m_buf, psi_buf,
            u_sc, bw, mw, b_sum_mu, b_sum_bw, b_sum_mw, b_sum_usc,
            hess, within_range_g, sm_mu);
    }
    return sparse_pass4_bucket_kernel_default(
        n_buckets, b_x, b_start, b_end, b_grp,
        f, b_g, phi_g, inv_phi_g, y_row, off_g, sw_hw,
        c_huber, lut_huber, mu_buf, r_raw_buf, r1m_buf, psi_buf,
        u_sc, bw, mw, b_sum_mu, b_sum_bw, b_sum_mw, b_sum_usc,
        hess, within_range_g, sm_mu);
#elif QUICKMAFFS_HAS_AVX512_INTRINSICS
    return sparse_pass4_bucket_kernel_avx512(
        n_buckets, b_x, b_start, b_end, b_grp,
        f, b_g, phi_g, inv_phi_g, y_row, off_g, sw_hw,
        c_huber, lut_huber, mu_buf, r_raw_buf, r1m_buf, psi_buf,
        u_sc, bw, mw, b_sum_mu, b_sum_bw, b_sum_mw, b_sum_usc,
        hess, within_range_g, sm_mu);
#else
    return sparse_pass4_bucket_kernel_default(
        n_buckets, b_x, b_start, b_end, b_grp,
        f, b_g, phi_g, inv_phi_g, y_row, off_g, sw_hw,
        c_huber, lut_huber, mu_buf, r_raw_buf, r1m_buf, psi_buf,
        u_sc, bw, mw, b_sum_mu, b_sum_bw, b_sum_mw, b_sum_usc,
        hess, within_range_g, sm_mu);
#endif
}

// 7. PASS 4 Stefanski-Boos dw_eta / dw_phi bucket kernel
#if QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_TARGET_AVX512DQ QUICKMAFFS_NOINLINE
static bool sparse_pass4_sb_dw_bucket_kernel_avx512(
    size_t n_buckets, const size_t* b_start, const size_t* b_end, const size_t* b_grp,
    const double* phi_g, const double* inv_phi_g, double c_huber,
    const HuberMomentLut& lut_huber, const double* mu_buf,
    double* dw_eta, double* dw_phi,
    double exp_pos, double exp_neg, double inv_2step
) {
    auto log_weight = [&](double mu, double phi) {
        const double pm = phi * mu;
        const double inv_den = 1.0 / (1.0 + pm);
        const double v_nb = mu * (1.0 + pm);
        const double sd_nb = std::sqrt(v_nb);
        const double inv_phi_l = (phi > 0.0) ? (1.0 / phi) : 0.0;
        const double m = lut_huber.eval_m_precomp(mu, phi, inv_phi_l, pm, inv_den, v_nb, sd_nb, 1.0 / sd_nb);
        return std::log(mu * std::max(m, 1e-8) / (1.0 + mu * phi));
    };
    const __m512d vc = _mm512_set1_pd(c_huber);
    const __m512d vm_cap = _mm512_set1_pd(std::min(1.0, c_huber));
    const __m512d vm_floor = _mm512_set1_pd(1e-8);
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vmu_lut = _mm512_set1_pd(HuberMomentLut::MU_MIN_VALID);
    const __m512d vep = _mm512_set1_pd(exp_pos);
    const __m512d ven = _mm512_set1_pd(exp_neg);
    const __m512d vinv2s = _mm512_set1_pd(inv_2step);
    for (size_t u = 0; u < n_buckets; ++u) {
        const double p = phi_g[b_grp[u]];
        const double inv_p = inv_phi_g[b_grp[u]];
        const double p_hi = p * exp_pos, p_lo = p * exp_neg;
        const __m512d vp = _mm512_set1_pd(p);
        const __m512d vinv_p = _mm512_set1_pd(inv_p);
        const __m512d vph = _mm512_set1_pd(p_hi);
        const __m512d vinv_ph = _mm512_set1_pd(p_hi > 0.0 ? 1.0 / p_hi : 0.0);
        const __m512d vpl = _mm512_set1_pd(p_lo);
        const __m512d vinv_pl = _mm512_set1_pd(p_lo > 0.0 ? 1.0 / p_lo : 0.0);
        const __m512d vinv2sp = _mm512_set1_pd(inv_2step * inv_p);
        size_t i = b_start[u];
        const size_t be = b_end[u];
        for (; i + 8 <= be; i += 8) {
            const __m512d vm = _mm512_loadu_pd(mu_buf + i);
            const __m512d vmh = _mm512_mul_pd(vm, vep);
            const __m512d vml = _mm512_mul_pd(vm, ven);

            const __m512d vpm_eh = _mm512_mul_pd(vp, vmh);
            const __m512d vden_eh = _mm512_add_pd(v1, vpm_eh);
            const __m512d viden_eh = avx512_rcp_exact(vden_eh);
            const __m512d vv_eh = _mm512_mul_pd(vmh, vden_eh);
            const __m512d visd_eh = avx512_rsqrt_exact(vv_eh);
            const __m512d vcsd_eh = _mm512_mul_pd(vc, _mm512_mul_pd(vv_eh, visd_eh));
            const __m512d vhi_eh = _mm512_add_pd(vmh, vcsd_eh);
            const __m512d vlo_eh = _mm512_sub_pd(vmh, vcsd_eh);

            const __m512d vpm_el = _mm512_mul_pd(vp, vml);
            const __m512d vden_el = _mm512_add_pd(v1, vpm_el);
            const __m512d viden_el = avx512_rcp_exact(vden_el);
            const __m512d vv_el = _mm512_mul_pd(vml, vden_el);
            const __m512d visd_el = avx512_rsqrt_exact(vv_el);
            const __m512d vcsd_el = _mm512_mul_pd(vc, _mm512_mul_pd(vv_el, visd_el));
            const __m512d vhi_el = _mm512_add_pd(vml, vcsd_el);
            const __m512d vlo_el = _mm512_sub_pd(vml, vcsd_el);

            const __m512d vpm_ph = _mm512_mul_pd(vph, vm);
            const __m512d vden_ph = _mm512_add_pd(v1, vpm_ph);
            const __m512d viden_ph = avx512_rcp_exact(vden_ph);
            const __m512d vv_ph = _mm512_mul_pd(vm, vden_ph);
            const __m512d visd_ph = avx512_rsqrt_exact(vv_ph);
            const __m512d vcsd_ph = _mm512_mul_pd(vc, _mm512_mul_pd(vv_ph, visd_ph));
            const __m512d vhi_ph = _mm512_add_pd(vm, vcsd_ph);
            const __m512d vlo_ph = _mm512_sub_pd(vm, vcsd_ph);

            const __m512d vpm_pl = _mm512_mul_pd(vpl, vm);
            const __m512d vden_pl = _mm512_add_pd(v1, vpm_pl);
            const __m512d viden_pl = avx512_rcp_exact(vden_pl);
            const __m512d vv_pl = _mm512_mul_pd(vm, vden_pl);
            const __m512d visd_pl = avx512_rsqrt_exact(vv_pl);
            const __m512d vcsd_pl = _mm512_mul_pd(vc, _mm512_mul_pd(vv_pl, visd_pl));
            const __m512d vhi_pl = _mm512_add_pd(vm, vcsd_pl);
            const __m512d vlo_pl = _mm512_sub_pd(vm, vcsd_pl);

            const __mmask8 ok = _mm512_cmp_pd_mask(vmh, vmu_lut, _CMP_LT_OQ)
                & avx512_small_k_safe_mask(vlo_eh, vhi_eh)
                & avx512_small_k_safe_mask(vlo_el, vhi_el)
                & avx512_small_k_safe_mask(vlo_ph, vhi_ph)
                & avx512_small_k_safe_mask(vlo_pl, vhi_pl);
            if (__builtin_expect(ok == 0xFF, 1)) {
                const __m512d m_eh = avx512_nb_huber_m_small_k(
                    vmh, vp, vinv_p, vpm_eh, viden_eh, visd_eh, vhi_eh, vc, vm_cap, vm_floor);
                const __m512d m_el = avx512_nb_huber_m_small_k(
                    vml, vp, vinv_p, vpm_el, viden_el, visd_el, vhi_el, vc, vm_cap, vm_floor);
                const __m512d m_ph = avx512_nb_huber_m_small_k(
                    vm, vph, vinv_ph, vpm_ph, viden_ph, visd_ph, vhi_ph, vc, vm_cap, vm_floor);
                const __m512d m_pl = avx512_nb_huber_m_small_k(
                    vm, vpl, vinv_pl, vpm_pl, viden_pl, visd_pl, vhi_pl, vc, vm_cap, vm_floor);
                const __m512d w_eh = _mm512_mul_pd(_mm512_mul_pd(vmh, m_eh), viden_eh);
                const __m512d w_el = _mm512_mul_pd(_mm512_mul_pd(vml, m_el), viden_el);
                const __m512d w_ph = _mm512_mul_pd(_mm512_mul_pd(vm, m_ph), viden_ph);
                const __m512d w_pl = _mm512_mul_pd(_mm512_mul_pd(vm, m_pl), viden_pl);
                const __m512d vde = _mm512_mul_pd(avx512_log_exact(_mm512_mul_pd(w_eh, avx512_rcp_exact(w_el))), vinv2s);
                const __m512d vdp = _mm512_mul_pd(avx512_log_exact(_mm512_mul_pd(w_ph, avx512_rcp_exact(w_pl))), vinv2sp);
                _mm512_storeu_pd(dw_eta + i, vde);
                _mm512_storeu_pd(dw_phi + i, vdp);
            } else {
                for (size_t j = 0; j < 8; ++j) {
                    const double m = mu_buf[i + j];
                    dw_eta[i + j] = (log_weight(m * exp_pos, p) - log_weight(m * exp_neg, p)) * inv_2step;
                    dw_phi[i + j] = (log_weight(m, p_hi) - log_weight(m, p_lo)) * (inv_2step * inv_p);
                }
            }
        }
        for (; i < be; ++i) {
            const double m = mu_buf[i];
            dw_eta[i] = (log_weight(m * exp_pos, p) - log_weight(m * exp_neg, p)) * inv_2step;
            dw_phi[i] = (log_weight(m, p_hi) - log_weight(m, p_lo)) * (inv_2step * inv_p);
        }
    }
    return true;
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA
[[maybe_unused]] QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static bool sparse_pass4_sb_dw_bucket_kernel_avx2(
    size_t, const size_t*, const size_t*, const size_t*,
    const double*, const double*, double, const HuberMomentLut&,
    const double*, double*, double*, double, double, double
) { return false; }
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA || !QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_NOINLINE
static bool sparse_pass4_sb_dw_bucket_kernel_default(
    size_t, const size_t*, const size_t*, const size_t*,
    const double*, const double*, double, const HuberMomentLut&,
    const double*, double*, double*, double, double, double
) { return false; }
#endif

static inline bool sparse_pass4_sb_dw_bucket_kernel(
    size_t n_buckets, const size_t* b_start, const size_t* b_end, const size_t* b_grp,
    const double* phi_g, const double* inv_phi_g, double c_huber,
    const HuberMomentLut& lut_huber, const double* mu_buf,
    double* dw_eta, double* dw_phi,
    double exp_pos, double exp_neg, double inv_2step
) {
#if QUICKMAFFS_HAS_RUNTIME_ISA
    const int tier = quickmaffs_runtime_isa_tier();
    if (tier >= 2) {
        return sparse_pass4_sb_dw_bucket_kernel_avx512(
            n_buckets, b_start, b_end, b_grp, phi_g, inv_phi_g, c_huber,
            lut_huber, mu_buf, dw_eta, dw_phi, exp_pos, exp_neg, inv_2step);
    }
    if (tier == 1) {
        return sparse_pass4_sb_dw_bucket_kernel_avx2(
            n_buckets, b_start, b_end, b_grp, phi_g, inv_phi_g, c_huber,
            lut_huber, mu_buf, dw_eta, dw_phi, exp_pos, exp_neg, inv_2step);
    }
    return sparse_pass4_sb_dw_bucket_kernel_default(
        n_buckets, b_start, b_end, b_grp, phi_g, inv_phi_g, c_huber,
        lut_huber, mu_buf, dw_eta, dw_phi, exp_pos, exp_neg, inv_2step);
#elif QUICKMAFFS_HAS_AVX512_INTRINSICS
    return sparse_pass4_sb_dw_bucket_kernel_avx512(
        n_buckets, b_start, b_end, b_grp, phi_g, inv_phi_g, c_huber,
        lut_huber, mu_buf, dw_eta, dw_phi, exp_pos, exp_neg, inv_2step);
#else
    return sparse_pass4_sb_dw_bucket_kernel_default(
        n_buckets, b_start, b_end, b_grp, phi_g, inv_phi_g, c_huber,
        lut_huber, mu_buf, dw_eta, dw_phi, exp_pos, exp_neg, inv_2step);
#endif
}

// 8. PASS 4 Stefanski-Boos per-group bucket kernel
#if QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_TARGET_AVX512DQ QUICKMAFFS_NOINLINE
static bool sparse_pass4_sb_grp_bucket_kernel_avx512(
    const std::vector<size_t>& grp_u, const std::vector<size_t>& b_start, const std::vector<size_t>& b_end,
    const double* b_x, size_t f, const double* b_g, const double* y_row, const double* off_g,
    double c_huber, double c_disp, const HuberMomentLut& lut_huber, const HuberMomentLut& lut_disp,
    double pk, double p_hi, double p_lo, double inv_d2, double w_nb, double w_emp,
    double inv_nk, double exp_pos, double exp_neg, double inv_2step,
    const double* mu_buf, const double* r_raw_buf, const double* r1m_buf,
    const double* psi_buf, const double* sw_hw, const double* h_raw_buf,
    double* hat_adj, double* psi_phi_buf, double* b_sum_psi,
    double* abp_k, double* a_pb_k,
    double& sum_hpp_nb, double& sum_hpp_emp, double& sum_psi_phi
) {
    auto dispersion_q2 = [&](double mu, double phi, double cutoff) {
        double a, m, q2;
        if (cutoff == c_disp) lut_disp.eval(mu, phi, a, m, q2);
        else nb_huber_moments_scalar(mu, phi, cutoff, a, m, q2, true);
        return q2;
    };
    const __m512d vc = _mm512_set1_pd(c_huber);
    const __m512d vc_disp = _mm512_set1_pd(c_disp);
    const __m512d v25 = _mm512_set1_pd(2.5);
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d v2 = _mm512_set1_pd(2.0);
    const __m512d v0 = _mm512_setzero_pd();
    const __m512d v075 = _mm512_set1_pd(0.75);
    const __m512d v025 = _mm512_set1_pd(0.25);
    const __m512d v05 = _mm512_set1_pd(0.5);
    const __m512d vmu_lut = _mm512_set1_pd(HuberMomentLut::MU_MIN_VALID);
    const __m512d vpk = _mm512_set1_pd(pk);
    const __m512d vinv_pk = _mm512_set1_pd(pk > 0.0 ? 1.0 / pk : 0.0);
    const __m512d vphi_hi = _mm512_set1_pd(p_hi);
    const __m512d vinv_phi_hi = _mm512_set1_pd(1.0 / p_hi);
    const __m512d vphi_lo = _mm512_set1_pd(p_lo);
    const __m512d vinv_phi_lo = _mm512_set1_pd(1.0 / p_lo);
    const __m512d vinv_d2 = _mm512_set1_pd(inv_d2);
    const __m512d vwnb = _mm512_set1_pd(w_nb);
    const __m512d vwemp = _mm512_set1_pd(w_emp);
    const __m512d vep = _mm512_set1_pd(exp_pos);
    const __m512d ven = _mm512_set1_pd(exp_neg);
    const __m512d vinv2s = _mm512_set1_pd(inv_2step);
    const __m512d vinv_nk = _mm512_set1_pd(inv_nk);
    const __m512d vabs_mask = _mm512_castsi512_pd(_mm512_set1_epi64(0x7fffffffffffffffLL));

    auto eval_scalar_i = [&](size_t i, const double* xu, double& s_abp, double& s_apb, double& s_psi_u) {
        double eta_i = off_g[i];
        for (size_t col = 0; col < f; ++col) eta_i += b_g[col] * xu[col];
        const double mui = std::exp(std::clamp(eta_i, -20.0, 40.0));
        const double denom_p = 1.0 + pk * mui;
        const double vk = mui + pk * mui * mui;
        const double sdk = std::sqrt(vk);
        const double r_raw = (y_row[i] - mui) / sdk;
        const double sf_i = 1.0 / std::sqrt(std::max(1.0 - std::min(h_raw_buf[i], 0.75), 0.25));
        const double r_disp = sf_i * r_raw;
        double a_hi, m_tmp, q2_tmp, a_lo;
        lut_huber.eval(mui, p_hi, a_hi, m_tmp, q2_tmp);
        lut_huber.eval(mui, p_lo, a_lo, m_tmp, q2_tmp);
        const double da_dphi = (a_hi - a_lo) * inv_d2;
        const double in_b = (std::abs(r_raw) <= c_huber) ? 1.0 : 0.0;
        const double r1_blend = w_nb * r1m_buf[i] + w_emp * (in_b * r_raw + psi_buf[i]);
        s_abp += sw_hw[i] * (mui / sdk) * ((mui / (2.0 * denom_p)) * r1_blend + da_dphi);
        const double ci = disp_c_eff(mui, c_disp);
        const double q2_d = dispersion_q2(mui, pk, ci);
        const double dq2_dphi = (dispersion_q2(mui, p_hi, ci) - dispersion_q2(mui, p_lo, ci)) * inv_d2;
        double a_d, m_d, cut_q2, r1m_d, r2m_d, m3_d;
        nb_huber_moments_ext_scalar(mui, pk, ci / sf_i, a_d, m_d, cut_q2, r1m_d, r2m_d, m3_d, true);
        r2m_d *= sf_i * sf_i;
        const double in_d = (std::abs(r_disp) <= ci) ? 1.0 : 0.0;
        const double r2_obs = in_d * r_disp * r_disp;
        sum_hpp_nb += (mui / denom_p) * r2m_d + dq2_dphi;
        sum_hpp_emp += (mui / denom_p) * r2_obs + dq2_dphi;
        const double mu_hi = mui * exp_pos, mu_lo = mui * exp_neg;
        const double c_hi = disp_c_eff(mu_hi, c_disp), c_lo = disp_c_eff(mu_lo, c_disp);
        const double dq_eta = (dispersion_q2(mu_hi, pk, c_hi) - dispersion_q2(mu_lo, pk, c_lo)) * inv_2step;
        const double dc_eta = (c_hi - c_lo) * inv_2step;
        const double fac = (1.0 + 2.0 * pk * mui) / denom_p;
        const double p_out = std::clamp((cut_q2 * sf_i * sf_i - r2m_d) / (ci * ci), 0.0, 1.0);
        const double apb_nb = 2 * mui / sdk * sf_i * sf_i * r1m_d + fac * r2m_d + dq_eta - 2 * ci * dc_eta * p_out;
        const double apb_emp = 2 * mui / sdk * sf_i * in_d * r_disp + fac * r2_obs + dq_eta - 2 * ci * dc_eta * (1 - in_d);
        s_apb += w_nb * apb_nb + w_emp * apb_emp;
        hat_adj[i] = h_raw_buf[i] < 0.75 ? r2_obs * inv_nk / (1.0 - h_raw_buf[i]) : 0.0;
        const double rk_d = std::clamp(r_disp, -ci, ci);
        const double pp_i = rk_d * rk_d - q2_d;
        psi_phi_buf[i] = pp_i;
        s_psi_u += pp_i;
    };

    for (size_t u : grp_u) {
        const double* xu = b_x + u * f;
        __m512d vs_abp = v0, vs_apb = v0, vs_hpp_nb = v0, vs_hpp_emp = v0, vs_psi = v0;
        double s_abp = 0.0, s_apb = 0.0, s_psi_u = 0.0;
        size_t i = b_start[u];
        const size_t be = b_end[u];
        for (; i + 8 <= be; i += 8) {
            const __m512d vm = _mm512_loadu_pd(mu_buf + i);
            const __m512d vm_hi = _mm512_mul_pd(vm, vep);
            const __m512d vm_lo = _mm512_mul_pd(vm, ven);
            const __m512d vh_raw = _mm512_loadu_pd(h_raw_buf + i);
            const __m512d vomh = _mm512_max_pd(_mm512_sub_pd(v1, _mm512_min_pd(vh_raw, v075)), v025);
            const __m512d vinv_sf = _mm512_sqrt_pd(vomh);
            const __m512d vsf = _mm512_div_pd(v1, vinv_sf);
            const __m512d vsf2 = _mm512_mul_pd(vsf, vsf);

            const __m512d vpm = _mm512_mul_pd(vpk, vm);
            const __m512d vden = _mm512_add_pd(v1, vpm);
            const __m512d viden = avx512_rcp_exact(vden);
            const __m512d vv = _mm512_mul_pd(vm, vden);
            const __m512d visd = avx512_rsqrt_exact(vv);
            const __m512d vsd = _mm512_mul_pd(vv, visd);
            const __m512d viv = _mm512_mul_pd(visd, visd);

            const __m512d vci = _mm512_max_pd(vc_disp, _mm512_mul_pd(_mm512_sub_pd(v25, vm), avx512_rsqrt_exact(vm)));
            const __m512d vci_cut = _mm512_mul_pd(vci, vinv_sf);
            const __m512d vc_hi = _mm512_max_pd(vc_disp, _mm512_mul_pd(_mm512_sub_pd(v25, vm_hi), avx512_rsqrt_exact(vm_hi)));
            const __m512d vc_lo = _mm512_max_pd(vc_disp, _mm512_mul_pd(_mm512_sub_pd(v25, vm_lo), avx512_rsqrt_exact(vm_lo)));

            const __m512d vpm_ph = _mm512_mul_pd(vphi_hi, vm);
            const __m512d vden_ph = _mm512_add_pd(v1, vpm_ph);
            const __m512d viden_ph = avx512_rcp_exact(vden_ph);
            const __m512d vv_ph = _mm512_mul_pd(vm, vden_ph);
            const __m512d visd_ph = avx512_rsqrt_exact(vv_ph);
            const __m512d vsd_ph = _mm512_mul_pd(vv_ph, visd_ph);

            const __m512d vpm_pl = _mm512_mul_pd(vphi_lo, vm);
            const __m512d vden_pl = _mm512_add_pd(v1, vpm_pl);
            const __m512d viden_pl = avx512_rcp_exact(vden_pl);
            const __m512d vv_pl = _mm512_mul_pd(vm, vden_pl);
            const __m512d visd_pl = avx512_rsqrt_exact(vv_pl);
            const __m512d vsd_pl = _mm512_mul_pd(vv_pl, visd_pl);

            const __m512d vpm_mh = _mm512_mul_pd(vpk, vm_hi);
            const __m512d vden_mh = _mm512_add_pd(v1, vpm_mh);
            const __m512d viden_mh = avx512_rcp_exact(vden_mh);
            const __m512d vv_mh = _mm512_mul_pd(vm_hi, vden_mh);
            const __m512d visd_mh = avx512_rsqrt_exact(vv_mh);
            const __m512d vsd_mh = _mm512_mul_pd(vv_mh, visd_mh);

            const __m512d vpm_ml = _mm512_mul_pd(vpk, vm_lo);
            const __m512d vden_ml = _mm512_add_pd(v1, vpm_ml);
            const __m512d viden_ml = avx512_rcp_exact(vden_ml);
            const __m512d vv_ml = _mm512_mul_pd(vm_lo, vden_ml);
            const __m512d visd_ml = avx512_rsqrt_exact(vv_ml);
            const __m512d vsd_ml = _mm512_mul_pd(vv_ml, visd_ml);

            const __m512d vhi_ah = _mm512_fmadd_pd(vc, vsd_ph, vm);
            const __m512d vlo_ah = _mm512_fnmadd_pd(vc, vsd_ph, vm);
            const __m512d vhi_al = _mm512_fmadd_pd(vc, vsd_pl, vm);
            const __m512d vlo_al = _mm512_fnmadd_pd(vc, vsd_pl, vm);
            const __m512d vhi_c = _mm512_fmadd_pd(vci, vsd, vm);
            const __m512d vlo_c = _mm512_fnmadd_pd(vci, vsd, vm);
            const __m512d vhi_cut = _mm512_fmadd_pd(vci_cut, vsd, vm);
            const __m512d vlo_cut = _mm512_fnmadd_pd(vci_cut, vsd, vm);
            const __m512d vhi_qph = _mm512_fmadd_pd(vci, vsd_ph, vm);
            const __m512d vlo_qph = _mm512_fnmadd_pd(vci, vsd_ph, vm);
            const __m512d vhi_qpl = _mm512_fmadd_pd(vci, vsd_pl, vm);
            const __m512d vlo_qpl = _mm512_fnmadd_pd(vci, vsd_pl, vm);
            const __m512d vhi_qmh = _mm512_fmadd_pd(vc_hi, vsd_mh, vm_hi);
            const __m512d vlo_qmh = _mm512_fnmadd_pd(vc_hi, vsd_mh, vm_hi);
            const __m512d vhi_qml = _mm512_fmadd_pd(vc_lo, vsd_ml, vm_lo);
            const __m512d vlo_qml = _mm512_fnmadd_pd(vc_lo, vsd_ml, vm_lo);

            const __mmask8 ok = _mm512_cmp_pd_mask(vm_hi, vmu_lut, _CMP_LT_OQ)
                & avx512_small_k_safe_mask(vlo_ah, vhi_ah)
                & avx512_small_k_safe_mask(vlo_al, vhi_al)
                & avx512_small_k_safe_mask(vlo_c, vhi_c)
                & avx512_small_k_safe_mask(vlo_cut, vhi_cut)
                & avx512_small_k_safe_mask(vlo_qph, vhi_qph)
                & avx512_small_k_safe_mask(vlo_qpl, vhi_qpl)
                & avx512_small_k_safe_mask(vlo_qmh, vhi_qmh)
                & avx512_small_k_safe_mask(vlo_qml, vhi_qml);

            if (__builtin_expect(ok == 0xFF, 1)) {
                const __m512d va_hi = avx512_nb_huber_a_small_k(
                    vm, vphi_hi, vinv_phi_hi, vpm_ph, viden_ph, visd_ph, vhi_ah, vc);
                const __m512d va_lo = avx512_nb_huber_a_small_k(
                    vm, vphi_lo, vinv_phi_lo, vpm_pl, viden_pl, visd_pl, vhi_al, vc);
                const __m512d vda = _mm512_mul_pd(_mm512_sub_pd(va_hi, va_lo), vinv_d2);

                const __m512d vr_raw = _mm512_loadu_pd(r_raw_buf + i);
                const __mmask8 in_b_m = _mm512_cmp_pd_mask(_mm512_and_pd(vr_raw, vabs_mask), vc, _CMP_LE_OQ);
                const __m512d vr_inb = _mm512_maskz_mov_pd(in_b_m, vr_raw);
                const __m512d vr1_bl = _mm512_fmadd_pd(
                    vwnb, _mm512_loadu_pd(r1m_buf + i),
                    _mm512_mul_pd(vwemp, _mm512_add_pd(vr_inb, _mm512_loadu_pd(psi_buf + i))));
                const __m512d vsb_p = _mm512_mul_pd(vm, viden);
                const __m512d vmu_isd = _mm512_mul_pd(vm, visd);
                const __m512d vabp_sc = _mm512_mul_pd(
                    _mm512_mul_pd(_mm512_loadu_pd(sw_hw + i), vmu_isd),
                    _mm512_fmadd_pd(_mm512_mul_pd(v05, vsb_p), vr1_bl, vda));
                vs_abp = _mm512_add_pd(vs_abp, vabp_sc);

                const __m512d vci2 = _mm512_mul_pd(vci, vci);
                const __m512d vccut2 = _mm512_mul_pd(vci_cut, vci_cut);
                __m512d vq2_d, vcut_q2, vr1m_d, vr2m_d;
                avx512_nb_huber_sb_pair_small_k(
                    vm, pk, vinv_pk, vpm, viden, visd, viv, vhi_c, vci2, vhi_cut, vccut2,
                    vq2_d, vcut_q2, vr1m_d, vr2m_d);
                vr2m_d = _mm512_mul_pd(vr2m_d, vsf2);

                const __m512d vq2_ph = avx512_nb_huber_q2_small_k_sphi(
                    vm, p_hi, vinv_phi_hi, vpm_ph, viden_ph, _mm512_mul_pd(visd_ph, visd_ph), vhi_qph, vci2);
                const __m512d vq2_pl = avx512_nb_huber_q2_small_k_sphi(
                    vm, p_lo, vinv_phi_lo, vpm_pl, viden_pl, _mm512_mul_pd(visd_pl, visd_pl), vhi_qpl, vci2);
                const __m512d vdq2_p = _mm512_mul_pd(_mm512_sub_pd(vq2_ph, vq2_pl), vinv_d2);

                const __m512d vq2_mh = avx512_nb_huber_q2_small_k_sphi(
                    vm_hi, pk, vinv_pk, vpm_mh, viden_mh, _mm512_mul_pd(visd_mh, visd_mh), vhi_qmh, _mm512_mul_pd(vc_hi, vc_hi));
                const __m512d vq2_ml = avx512_nb_huber_q2_small_k_sphi(
                    vm_lo, pk, vinv_pk, vpm_ml, viden_ml, _mm512_mul_pd(visd_ml, visd_ml), vhi_qml, _mm512_mul_pd(vc_lo, vc_lo));
                const __m512d vdq_eta = _mm512_mul_pd(_mm512_sub_pd(vq2_mh, vq2_ml), vinv2s);
                const __m512d vdc_eta = _mm512_mul_pd(_mm512_sub_pd(vc_hi, vc_lo), vinv2s);

                const __m512d vr_disp = _mm512_mul_pd(vsf, vr_raw);
                const __mmask8 in_d_m = _mm512_cmp_pd_mask(_mm512_and_pd(vr_disp, vabs_mask), vci, _CMP_LE_OQ);
                const __m512d vin_d = _mm512_maskz_mov_pd(in_d_m, v1);
                const __m512d vr2_obs = _mm512_maskz_mul_pd(in_d_m, vr_disp, vr_disp);
                vs_hpp_nb = _mm512_add_pd(vs_hpp_nb, _mm512_fmadd_pd(vsb_p, vr2m_d, vdq2_p));
                vs_hpp_emp = _mm512_add_pd(vs_hpp_emp, _mm512_fmadd_pd(vsb_p, vr2_obs, vdq2_p));

                const __m512d vfac = _mm512_mul_pd(_mm512_fmadd_pd(v2, vpm, v1), viden);
                const __m512d vp_out = _mm512_min_pd(_mm512_max_pd(
                    _mm512_mul_pd(_mm512_fmsub_pd(vcut_q2, vsf2, vr2m_d), avx512_rcp_exact(vci2)), v0), v1);
                const __m512d v2c_dc = _mm512_mul_pd(_mm512_mul_pd(v2, vci), vdc_eta);
                const __m512d v2mu_isd = _mm512_mul_pd(v2, vmu_isd);
                const __m512d vapb_nb = _mm512_fnmadd_pd(v2c_dc, vp_out,
                    _mm512_add_pd(_mm512_fmadd_pd(_mm512_mul_pd(v2mu_isd, vsf2), vr1m_d, _mm512_mul_pd(vfac, vr2m_d)), vdq_eta));
                const __m512d vapb_emp = _mm512_fnmadd_pd(v2c_dc, _mm512_sub_pd(v1, vin_d),
                    _mm512_add_pd(_mm512_fmadd_pd(_mm512_mul_pd(v2mu_isd, vsf), _mm512_maskz_mov_pd(in_d_m, vr_disp), _mm512_mul_pd(vfac, vr2_obs)), vdq_eta));
                vs_apb = _mm512_add_pd(vs_apb, _mm512_fmadd_pd(vwnb, vapb_nb, _mm512_mul_pd(vwemp, vapb_emp)));

                const __mmask8 h_lt = _mm512_cmp_pd_mask(vh_raw, v075, _CMP_LT_OQ);
                const __m512d vhadj = _mm512_maskz_mul_pd(
                    h_lt, _mm512_mul_pd(vr2_obs, vinv_nk), avx512_rcp_exact(_mm512_max_pd(_mm512_sub_pd(v1, vh_raw), v025)));
                _mm512_storeu_pd(hat_adj + i, vhadj);

                const __m512d vrk_d = _mm512_min_pd(_mm512_max_pd(vr_disp, _mm512_sub_pd(v0, vci)), vci);
                const __m512d vpp = _mm512_fmsub_pd(vrk_d, vrk_d, vq2_d);
                _mm512_storeu_pd(psi_phi_buf + i, vpp);
                vs_psi = _mm512_add_pd(vs_psi, vpp);
            } else {
                for (size_t j = 0; j < 8; ++j) eval_scalar_i(i + j, xu, s_abp, s_apb, s_psi_u);
            }
        }
        for (; i < be; ++i) eval_scalar_i(i, xu, s_abp, s_apb, s_psi_u);
        s_abp += _mm512_reduce_add_pd(vs_abp);
        s_apb += _mm512_reduce_add_pd(vs_apb);
        s_psi_u += _mm512_reduce_add_pd(vs_psi);
        sum_hpp_nb += _mm512_reduce_add_pd(vs_hpp_nb);
        sum_hpp_emp += _mm512_reduce_add_pd(vs_hpp_emp);
        sum_psi_phi += s_psi_u;
        b_sum_psi[u] = s_psi_u;
        for (size_t r = 0; r < f; ++r) {
            abp_k[r] += s_abp * xu[r];
            a_pb_k[r] += s_apb * xu[r];
        }
    }
    return true;
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA
[[maybe_unused]] QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static bool sparse_pass4_sb_grp_bucket_kernel_avx2(
    const std::vector<size_t>&, const std::vector<size_t>&, const std::vector<size_t>&,
    const double*, size_t, const double*, const double*, const double*,
    double, double, const HuberMomentLut&, const HuberMomentLut&,
    double, double, double, double, double, double,
    double, double, double, double,
    const double*, const double*, const double*, const double*, const double*, const double*,
    double*, double*, double*, double*, double*, double&, double&, double&
) { return false; }
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA || !QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_NOINLINE
static bool sparse_pass4_sb_grp_bucket_kernel_default(
    const std::vector<size_t>&, const std::vector<size_t>&, const std::vector<size_t>&,
    const double*, size_t, const double*, const double*, const double*,
    double, double, const HuberMomentLut&, const HuberMomentLut&,
    double, double, double, double, double, double,
    double, double, double, double,
    const double*, const double*, const double*, const double*, const double*, const double*,
    double*, double*, double*, double*, double*, double&, double&, double&
) { return false; }
#endif

static inline bool sparse_pass4_sb_grp_bucket_kernel(
    const std::vector<size_t>& grp_u, const std::vector<size_t>& b_start, const std::vector<size_t>& b_end,
    const double* b_x, size_t f, const double* b_g, const double* y_row, const double* off_g,
    double c_huber, double c_disp, const HuberMomentLut& lut_huber, const HuberMomentLut& lut_disp,
    double pk, double p_hi, double p_lo, double inv_d2, double w_nb, double w_emp,
    double inv_nk, double exp_pos, double exp_neg, double inv_2step,
    const double* mu_buf, const double* r_raw_buf, const double* r1m_buf,
    const double* psi_buf, const double* sw_hw, const double* h_raw_buf,
    double* hat_adj, double* psi_phi_buf, double* b_sum_psi,
    double* abp_k, double* a_pb_k,
    double& sum_hpp_nb, double& sum_hpp_emp, double& sum_psi_phi
) {
#if QUICKMAFFS_HAS_RUNTIME_ISA
    const int tier = quickmaffs_runtime_isa_tier();
    if (tier >= 2) {
        return sparse_pass4_sb_grp_bucket_kernel_avx512(
            grp_u, b_start, b_end, b_x, f, b_g, y_row, off_g,
            c_huber, c_disp, lut_huber, lut_disp,
            pk, p_hi, p_lo, inv_d2, w_nb, w_emp,
            inv_nk, exp_pos, exp_neg, inv_2step,
            mu_buf, r_raw_buf, r1m_buf, psi_buf, sw_hw, h_raw_buf,
            hat_adj, psi_phi_buf, b_sum_psi, abp_k, a_pb_k,
            sum_hpp_nb, sum_hpp_emp, sum_psi_phi);
    }
    if (tier == 1) {
        return sparse_pass4_sb_grp_bucket_kernel_avx2(
            grp_u, b_start, b_end, b_x, f, b_g, y_row, off_g,
            c_huber, c_disp, lut_huber, lut_disp,
            pk, p_hi, p_lo, inv_d2, w_nb, w_emp,
            inv_nk, exp_pos, exp_neg, inv_2step,
            mu_buf, r_raw_buf, r1m_buf, psi_buf, sw_hw, h_raw_buf,
            hat_adj, psi_phi_buf, b_sum_psi, abp_k, a_pb_k,
            sum_hpp_nb, sum_hpp_emp, sum_psi_phi);
    }
    return sparse_pass4_sb_grp_bucket_kernel_default(
        grp_u, b_start, b_end, b_x, f, b_g, y_row, off_g,
        c_huber, c_disp, lut_huber, lut_disp,
        pk, p_hi, p_lo, inv_d2, w_nb, w_emp,
        inv_nk, exp_pos, exp_neg, inv_2step,
        mu_buf, r_raw_buf, r1m_buf, psi_buf, sw_hw, h_raw_buf,
        hat_adj, psi_phi_buf, b_sum_psi, abp_k, a_pb_k,
        sum_hpp_nb, sum_hpp_emp, sum_psi_phi);
#elif QUICKMAFFS_HAS_AVX512_INTRINSICS
    return sparse_pass4_sb_grp_bucket_kernel_avx512(
        grp_u, b_start, b_end, b_x, f, b_g, y_row, off_g,
        c_huber, c_disp, lut_huber, lut_disp,
        pk, p_hi, p_lo, inv_d2, w_nb, w_emp,
        inv_nk, exp_pos, exp_neg, inv_2step,
        mu_buf, r_raw_buf, r1m_buf, psi_buf, sw_hw, h_raw_buf,
        hat_adj, psi_phi_buf, b_sum_psi, abp_k, a_pb_k,
        sum_hpp_nb, sum_hpp_emp, sum_psi_phi);
#else
    return sparse_pass4_sb_grp_bucket_kernel_default(
        grp_u, b_start, b_end, b_x, f, b_g, y_row, off_g,
        c_huber, c_disp, lut_huber, lut_disp,
        pk, p_hi, p_lo, inv_d2, w_nb, w_emp,
        inv_nk, exp_pos, exp_neg, inv_2step,
        mu_buf, r_raw_buf, r1m_buf, psi_buf, sw_hw, h_raw_buf,
        hat_adj, psi_phi_buf, b_sum_psi, abp_k, a_pb_k,
        sum_hpp_nb, sum_hpp_emp, sum_psi_phi);
#endif
}

// 9. ICC residual bucket kernel
#if QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_TARGET_AVX512DQ QUICKMAFFS_NOINLINE
static void sparse_icc_resid_bucket_kernel_avx512(
    const double* y_g, const double* off_g, size_t bs, size_t be,
    double xb, double ph, double c_disp, double* residual
) {
    size_t i = bs;
    const __m512d vxb = _mm512_set1_pd(xb);
    const __m512d vph = _mm512_set1_pd(ph);
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vcd = _mm512_set1_pd(c_disp);
    const __m512d vncd = _mm512_set1_pd(-c_disp);
    const __m512d vlo = _mm512_set1_pd(-20.0);
    const __m512d vhi = _mm512_set1_pd(40.0);
    for (; i + 8 <= be; i += 8) {
        const __m512d veta = _mm512_min_pd(_mm512_max_pd(
            _mm512_add_pd(_mm512_loadu_pd(off_g + i), vxb), vlo), vhi);
        const __m512d vm = avx512_exp_clamped_exact(veta);
        const __m512d vv = _mm512_mul_pd(vm, _mm512_fmadd_pd(vph, vm, v1));
        const __m512d vr = _mm512_mul_pd(_mm512_sub_pd(_mm512_loadu_pd(y_g + i), vm), avx512_rsqrt_exact(vv));
        _mm512_storeu_pd(residual + i, _mm512_min_pd(_mm512_max_pd(vr, vncd), vcd));
    }
    for (; i < be; ++i) {
        const double m = std::exp(std::clamp(off_g[i] + xb, -20.0, 40.0));
        residual[i] = std::clamp((y_g[i] - m) / std::sqrt(m * (1.0 + ph * m)), -c_disp, c_disp);
    }
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA
[[maybe_unused]] QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static void sparse_icc_resid_bucket_kernel_avx2(
    const double* y_g, const double* off_g, size_t bs, size_t be,
    double xb, double ph, double c_disp, double* residual
) {
    for (size_t i = bs; i < be; ++i) {
        const double m = std::exp(std::clamp(off_g[i] + xb, -20.0, 40.0));
        residual[i] = std::clamp((y_g[i] - m) / std::sqrt(m * (1.0 + ph * m)), -c_disp, c_disp);
    }
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA || !QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_NOINLINE
static void sparse_icc_resid_bucket_kernel_default(
    const double* y_g, const double* off_g, size_t bs, size_t be,
    double xb, double ph, double c_disp, double* residual
) {
    for (size_t i = bs; i < be; ++i) {
        const double m = std::exp(std::clamp(off_g[i] + xb, -20.0, 40.0));
        residual[i] = std::clamp((y_g[i] - m) / std::sqrt(m * (1.0 + ph * m)), -c_disp, c_disp);
    }
}
#endif

static inline void sparse_icc_resid_bucket_kernel(
    const double* y_g, const double* off_g, size_t bs, size_t be,
    double xb, double ph, double c_disp, double* residual
) {
#if QUICKMAFFS_HAS_RUNTIME_ISA
    const int tier = quickmaffs_runtime_isa_tier();
    if (tier >= 2) {
        sparse_icc_resid_bucket_kernel_avx512(y_g, off_g, bs, be, xb, ph, c_disp, residual);
        return;
    }
    if (tier == 1) {
        sparse_icc_resid_bucket_kernel_avx2(y_g, off_g, bs, be, xb, ph, c_disp, residual);
        return;
    }
    sparse_icc_resid_bucket_kernel_default(y_g, off_g, bs, be, xb, ph, c_disp, residual);
#elif QUICKMAFFS_HAS_AVX512_INTRINSICS
    sparse_icc_resid_bucket_kernel_avx512(y_g, off_g, bs, be, xb, ph, c_disp, residual);
#else
    sparse_icc_resid_bucket_kernel_default(y_g, off_g, bs, be, xb, ph, c_disp, residual);
#endif
}

// 10. Firth Fisher info bucket kernel (reusable for both fit_firth and null-projection info)
#if QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_TARGET_AVX512DQ QUICKMAFFS_NOINLINE
static double sparse_firth_info_bucket_kernel_avx512(
    const double* off_g, const double* wt, size_t bs, size_t be,
    double xb, double ph, double* mu_out, double* info_out
) {
    const __m512d vxb = _mm512_set1_pd(xb);
    const __m512d vph = _mm512_set1_pd(ph);
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vlo = _mm512_set1_pd(-20.0);
    const __m512d vhi = _mm512_set1_pd(40.0);
    __m512d vswf = _mm512_setzero_pd();
    double s_wf = 0.0;
    size_t i = bs;
    for (; i + 8 <= be; i += 8) {
        const __m512d veta = _mm512_min_pd(_mm512_max_pd(
            _mm512_add_pd(_mm512_loadu_pd(off_g + i), vxb), vlo), vhi);
        const __m512d vm = avx512_exp_clamped_exact(veta);
        _mm512_storeu_pd(mu_out + i, vm);
        const __m512d vwf = _mm512_mul_pd(_mm512_loadu_pd(wt + i),
            _mm512_mul_pd(vm, avx512_rcp_exact(_mm512_fmadd_pd(vph, vm, v1))));
        if (info_out) _mm512_storeu_pd(info_out + i, vwf);
        vswf = _mm512_add_pd(vswf, vwf);
    }
    s_wf += _mm512_reduce_add_pd(vswf);
    for (; i < be; ++i) {
        const double mui = std::exp(std::clamp(off_g[i] + xb, -20.0, 40.0));
        mu_out[i] = mui;
        const double w = wt[i] * (mui / (1.0 + ph * mui));
        if (info_out) info_out[i] = w;
        s_wf += w;
    }
    return s_wf;
}
#endif

[[maybe_unused]] static inline double sparse_firth_info_bucket_scalar_body(
    const double* off_g, const double* wt, size_t bs, size_t be,
    double xb, double ph, double* mu_out, double* info_out
) {
    double s_wf = 0.0;
    for (size_t i = bs; i < be; ++i) {
        const double mui = std::exp(std::clamp(off_g[i] + xb, -20.0, 40.0));
        mu_out[i] = mui;
        const double w = wt[i] * (mui / (1.0 + ph * mui));
        if (info_out) info_out[i] = w;
        s_wf += w;
    }
    return s_wf;
}

#if QUICKMAFFS_HAS_RUNTIME_ISA
[[maybe_unused]] QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static double sparse_firth_info_bucket_kernel_avx2(
    const double* off_g, const double* wt, size_t bs, size_t be,
    double xb, double ph, double* mu_out, double* info_out
) {
    return sparse_firth_info_bucket_scalar_body(off_g, wt, bs, be, xb, ph, mu_out, info_out);
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA || !QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_NOINLINE
static double sparse_firth_info_bucket_kernel_default(
    const double* off_g, const double* wt, size_t bs, size_t be,
    double xb, double ph, double* mu_out, double* info_out
) {
    return sparse_firth_info_bucket_scalar_body(off_g, wt, bs, be, xb, ph, mu_out, info_out);
}
#endif

static inline double sparse_firth_info_bucket_kernel(
    const double* off_g, const double* wt, size_t bs, size_t be,
    double xb, double ph, double* mu_out, double* info_out
) {
#if QUICKMAFFS_HAS_RUNTIME_ISA
    const int tier = quickmaffs_runtime_isa_tier();
    if (tier >= 2) return sparse_firth_info_bucket_kernel_avx512(off_g, wt, bs, be, xb, ph, mu_out, info_out);
    if (tier == 1) return sparse_firth_info_bucket_kernel_avx2(off_g, wt, bs, be, xb, ph, mu_out, info_out);
    return sparse_firth_info_bucket_kernel_default(off_g, wt, bs, be, xb, ph, mu_out, info_out);
#elif QUICKMAFFS_HAS_AVX512_INTRINSICS
    return sparse_firth_info_bucket_kernel_avx512(off_g, wt, bs, be, xb, ph, mu_out, info_out);
#else
    return sparse_firth_info_bucket_kernel_default(off_g, wt, bs, be, xb, ph, mu_out, info_out);
#endif
}

// 11. Firth grad/hess bucket kernel (AVX-512 processes 8-sample blocks; AVX2/default returns bs)
#if QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_TARGET_AVX512DQ QUICKMAFFS_NOINLINE
static size_t sparse_firth_grad_bucket_kernel_avx512(
    const double* y_g, const double* off_g, const double* unit_w,
    size_t bs, size_t be, double xb_u, double ph, double qf, double c_huber,
    const HuberMomentLut& lut_huber, double* mu_1, double* h_1,
    double& s_g, double& s_b
) {
    const double inv_ph = (ph > 0.0) ? (1.0 / ph) : 0.0;
    const __m512d vc = _mm512_set1_pd(c_huber);
    const __m512d vneg_c = _mm512_set1_pd(-c_huber);
    const __m512d vm_cap = _mm512_set1_pd(std::min(1.0, c_huber));
    const __m512d vm_floor = _mm512_set1_pd(1e-8);
    const __m512d v0 = _mm512_setzero_pd();
    const __m512d v05 = _mm512_set1_pd(0.5);
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vmu_lut = _mm512_set1_pd(HuberMomentLut::MU_MIN_VALID);
    const __m512d vph = _mm512_set1_pd(ph);
    const __m512d vinv_ph = _mm512_set1_pd(inv_ph);
    const __m512d vqf = _mm512_set1_pd(qf);
    __m512d vsg = v0, vsb = v0;
    size_t i = bs;
    for (; i + 8 <= be; i += 8) {
        const __m512d vm = _mm512_loadu_pd(mu_1 + i);
        const __m512d vpm = _mm512_mul_pd(vph, vm);
        const __m512d vden = _mm512_add_pd(v1, vpm);
        const __m512d viden = avx512_rcp_exact(vden);
        const __m512d vv = _mm512_mul_pd(vm, vden);
        const __m512d visd = avx512_rsqrt_exact(vv);
        const __m512d vsd = _mm512_mul_pd(vv, visd);
        const __m512d vuw = _mm512_loadu_pd(unit_w + i);
        const __m512d vsb_m = _mm512_mul_pd(vm, viden);
        const __m512d vwf = _mm512_mul_pd(vuw, vsb_m);
        const __m512d vhi_h = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(vwf, vqf), v0), v1);
        _mm512_storeu_pd(h_1 + i, vhi_h);
        const __m512d vcsd = _mm512_mul_pd(vc, vsd);
        const __m512d vhi = _mm512_add_pd(vm, vcsd);
        const __m512d vlo = _mm512_sub_pd(vm, vcsd);
        const __mmask8 ok = _mm512_cmp_pd_mask(vm, vmu_lut, _CMP_LT_OQ)
                          & avx512_small_k_safe_mask(vlo, vhi);
        if (__builtin_expect(ok == 0xFF, 1)) {
            __m512d va, vm_val;
            avx512_nb_huber_am_small_k(
                vm, vph, vinv_ph, vpm, viden, visd, vhi, vc, vm_cap, vm_floor, va, vm_val);
            const __m512d vy = _mm512_max_pd(_mm512_loadu_pd(y_g + i), v0);
            const __m512d vr = _mm512_mul_pd(_mm512_sub_pd(vy, vm), visd);
            const __m512d vpsi = _mm512_sub_pd(_mm512_min_pd(_mm512_max_pd(vr, vneg_c), vc), va);
            const __m512d vgsc = _mm512_fmadd_pd(
                _mm512_mul_pd(vuw, _mm512_mul_pd(vm, visd)), vpsi,
                _mm512_mul_pd(_mm512_mul_pd(v05, vhi_h), viden));
            vsg = _mm512_add_pd(vsg, vgsc);
            vsb = _mm512_add_pd(vsb, _mm512_mul_pd(vwf, vm_val));
        } else {
            for (size_t j = 0; j < 8; ++j) {
                const double mui = std::exp(std::clamp(off_g[i + j] + xb_u, -20.0, 40.0));
                mu_1[i + j] = mui;
                const double pm_j = ph * mui;
                const double denom_1 = 1.0 + pm_j;
                const double inv_den_j = 1.0 / denom_1;
                const double v_1 = mui * denom_1;
                const double sd_1 = std::sqrt(v_1);
                const double w_fish = unit_w[i + j] * (mui * inv_den_j);
                const double hi = std::clamp(w_fish * qf, 0.0, 1.0);
                h_1[i + j] = hi;
                double a_i, m_i;
                lut_huber.eval_am_precomp(mui, ph, inv_ph, pm_j, inv_den_j, v_1, sd_1, 1.0 / sd_1, a_i, m_i);
                const double r_1 = (std::max(y_g[i + j], 0.0) - mui) / sd_1;
                const double psi_1 = std::clamp(r_1, -c_huber, c_huber) - a_i;
                const double m_1 = std::max(m_i, 1e-8);
                s_g += unit_w[i + j] * (mui / sd_1) * psi_1 + 0.5 * hi / denom_1;
                s_b += w_fish * m_1;
            }
        }
    }
    s_g += _mm512_reduce_add_pd(vsg);
    s_b += _mm512_reduce_add_pd(vsb);
    return i;
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA
[[maybe_unused]] QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static size_t sparse_firth_grad_bucket_kernel_avx2(
    const double*, const double*, const double*,
    size_t bs, size_t, double, double, double, double,
    const HuberMomentLut&, double*, double*, double&, double&
) { return bs; }
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA || !QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_NOINLINE
static size_t sparse_firth_grad_bucket_kernel_default(
    const double*, const double*, const double*,
    size_t bs, size_t, double, double, double, double,
    const HuberMomentLut&, double*, double*, double&, double&
) { return bs; }
#endif

static inline size_t sparse_firth_grad_bucket_kernel(
    const double* y_g, const double* off_g, const double* unit_w,
    size_t bs, size_t be, double xb_u, double ph, double qf, double c_huber,
    const HuberMomentLut& lut_huber, double* mu_1, double* h_1,
    double& s_g, double& s_b
) {
#if QUICKMAFFS_HAS_RUNTIME_ISA
    const int tier = quickmaffs_runtime_isa_tier();
    if (tier >= 2) {
        return sparse_firth_grad_bucket_kernel_avx512(
            y_g, off_g, unit_w, bs, be, xb_u, ph, qf, c_huber, lut_huber, mu_1, h_1, s_g, s_b);
    }
    if (tier == 1) {
        return sparse_firth_grad_bucket_kernel_avx2(
            y_g, off_g, unit_w, bs, be, xb_u, ph, qf, c_huber, lut_huber, mu_1, h_1, s_g, s_b);
    }
    return sparse_firth_grad_bucket_kernel_default(
        y_g, off_g, unit_w, bs, be, xb_u, ph, qf, c_huber, lut_huber, mu_1, h_1, s_g, s_b);
#elif QUICKMAFFS_HAS_AVX512_INTRINSICS
    return sparse_firth_grad_bucket_kernel_avx512(
        y_g, off_g, unit_w, bs, be, xb_u, ph, qf, c_huber, lut_huber, mu_1, h_1, s_g, s_b);
#else
    return sparse_firth_grad_bucket_kernel_default(
        y_g, off_g, unit_w, bs, be, xb_u, ph, qf, c_huber, lut_huber, mu_1, h_1, s_g, s_b);
#endif
}

// 12. Firth null-projection score bucket kernel
#if QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_TARGET_AVX512DQ QUICKMAFFS_NOINLINE
static double sparse_firth_null_score_bucket_kernel_avx512(
    const double* y_g, const double* mu0, const double* info, const double* robust,
    size_t bs, size_t be, double qf, double ph
) {
    const __m512d vqf = _mm512_set1_pd(qf);
    const __m512d vph = _mm512_set1_pd(ph);
    const __m512d v0 = _mm512_setzero_pd();
    const __m512d v05 = _mm512_set1_pd(0.5);
    const __m512d v1 = _mm512_set1_pd(1.0);
    __m512d vsc = v0;
    double s_sc = 0.0;
    size_t i = bs;
    for (; i + 8 <= be; i += 8) {
        const __m512d vm0 = _mm512_loadu_pd(mu0 + i);
        const __m512d vh = _mm512_min_pd(_mm512_max_pd(_mm512_mul_pd(_mm512_loadu_pd(info + i), vqf), v0), v1);
        const __m512d vnum = _mm512_fmadd_pd(
            _mm512_loadu_pd(robust + i),
            _mm512_sub_pd(_mm512_loadu_pd(y_g + i), vm0),
            _mm512_mul_pd(v05, vh));
        vsc = _mm512_add_pd(vsc, _mm512_mul_pd(vnum, avx512_rcp_exact(_mm512_fmadd_pd(vph, vm0, v1))));
    }
    s_sc += _mm512_reduce_add_pd(vsc);
    for (; i < be; ++i) {
        const double h = std::clamp(info[i] * qf, 0.0, 1.0);
        s_sc += (robust[i] * (y_g[i] - mu0[i]) + 0.5 * h) / (1.0 + ph * mu0[i]);
    }
    return s_sc;
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA
[[maybe_unused]] QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static double sparse_firth_null_score_bucket_kernel_avx2(
    const double* y_g, const double* mu0, const double* info, const double* robust,
    size_t bs, size_t be, double qf, double ph
) {
    double s_sc = 0.0;
    for (size_t i = bs; i < be; ++i) {
        const double h = std::clamp(info[i] * qf, 0.0, 1.0);
        s_sc += (robust[i] * (y_g[i] - mu0[i]) + 0.5 * h) / (1.0 + ph * mu0[i]);
    }
    return s_sc;
}
#endif

#if QUICKMAFFS_HAS_RUNTIME_ISA || !QUICKMAFFS_HAS_AVX512_INTRINSICS
[[maybe_unused]] QUICKMAFFS_NOINLINE
static double sparse_firth_null_score_bucket_kernel_default(
    const double* y_g, const double* mu0, const double* info, const double* robust,
    size_t bs, size_t be, double qf, double ph
) {
    double s_sc = 0.0;
    for (size_t i = bs; i < be; ++i) {
        const double h = std::clamp(info[i] * qf, 0.0, 1.0);
        s_sc += (robust[i] * (y_g[i] - mu0[i]) + 0.5 * h) / (1.0 + ph * mu0[i]);
    }
    return s_sc;
}
#endif

static inline double sparse_firth_null_score_bucket_kernel(
    const double* y_g, const double* mu0, const double* info, const double* robust,
    size_t bs, size_t be, double qf, double ph
) {
#if QUICKMAFFS_HAS_RUNTIME_ISA
    const int tier = quickmaffs_runtime_isa_tier();
    if (tier >= 2) return sparse_firth_null_score_bucket_kernel_avx512(y_g, mu0, info, robust, bs, be, qf, ph);
    if (tier == 1) return sparse_firth_null_score_bucket_kernel_avx2(y_g, mu0, info, robust, bs, be, qf, ph);
    return sparse_firth_null_score_bucket_kernel_default(y_g, mu0, info, robust, bs, be, qf, ph);
#elif QUICKMAFFS_HAS_AVX512_INTRINSICS
    return sparse_firth_null_score_bucket_kernel_avx512(y_g, mu0, info, robust, bs, be, qf, ph);
#else
    return sparse_firth_null_score_bucket_kernel_default(y_g, mu0, info, robust, bs, be, qf, ph);
#endif
}

}  // namespace

extern "C" {

int quickmaffs_pseudobulk_csr_f64(
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    size_t g_count,
    size_t n_cells,
    const int32_t* group_ids,
    size_t n_groups,
    double* out_counts
) {
    if (!indptr || !group_ids || !out_counts) return -1;
    const int rc = validate_csr(indptr, indices, data, g_count, n_cells);
    if (rc != 0) return rc;
    if (g_count == 0 || n_groups == 0) return 0;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (size_t g = 0; g < g_count; ++g) {
        double* out_row = out_counts + g * n_groups;
        std::fill(out_row, out_row + n_groups, 0.0);
        const int64_t start = indptr[g];
        const int64_t end = indptr[g + 1];
        for (int64_t p = start; p < end; ++p) {
            const int32_t col = indices[p];
            if (col >= 0 && static_cast<size_t>(col) < n_cells) {
                const int32_t gid = group_ids[col];
                if (gid >= 0 && static_cast<size_t>(gid) < n_groups) {
                    out_row[static_cast<size_t>(gid)] += data[p];
                }
            }
        }
    }
    return 0;
}

int quickmaffs_cell_major_bin_accumulate_f64(
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    size_t n_cells,
    size_t n_genes,
    const int32_t* bin_ids,
    const double* cell_lib_sizes,
    size_t n_bins,
    size_t n_threads,
    int64_t* out_n_cells,
    double* out_sum_lib,
    double* out_sum_log_lib,
    double* out_sum_lib2,
    double* out_sum_y,
    double* out_sum_y2,
    int64_t* out_nnz
) {
    if (n_cells == 0) return 0;
    if (!indptr || !bin_ids) return -1;
    if (n_bins == 0) {
        for (size_t i = 0; i < n_cells; ++i) {
            if (bin_ids[i] >= 0) return -3;
        }
        return 0;
    }
    if (!out_n_cells || !out_sum_lib || !out_sum_log_lib || !out_sum_lib2) {
        return -1;
    }
    if (n_genes > 0 && (!out_sum_y || !out_sum_y2)) {
        return -1;
    }
    if (n_genes > 0 && n_genes > std::numeric_limits<size_t>::max() / n_bins) {
        return -2;
    }
    const int64_t nnz = indptr[n_cells];
    if (indptr[0] != 0 || nnz < 0) return -4;
    for (size_t i = 0; i < n_cells; ++i) {
        if (indptr[i] > indptr[i + 1] || indptr[i + 1] > nnz) return -4;
    }
    if (nnz > 0 && (!indices || !data)) return -1;

    [[maybe_unused]] const int eff_threads = resolve_omp_threads(n_threads);

    // Counting-sort active cells into buckets in exact ascending cell order ->
    // zero atomics, L1/L2 cache-resident per-bucket updates, bit-for-bit thread determinism.
    std::vector<size_t> b_counts(n_bins, 0);
    size_t n_active = 0;
    for (size_t i = 0; i < n_cells; ++i) {
        const int32_t bid = bin_ids[i];
        if (bid < 0) continue;
        if (static_cast<size_t>(bid) >= n_bins) return -3;
        if (cell_lib_sizes) {
            const double li = cell_lib_sizes[i];
            if (!std::isfinite(li) || li < 0.0) return -5;
        }
        ++b_counts[static_cast<size_t>(bid)];
        ++n_active;
    }
    if (n_active == 0) return 0;

    // Checked addition guard on caller-initialized signed cell counters before mutating outputs
    for (size_t b = 0; b < n_bins; ++b) {
        if (b_counts[b] == 0) continue;
        if (out_n_cells[b] < 0 ||
            b_counts[b] > static_cast<size_t>(std::numeric_limits<int64_t>::max() - out_n_cells[b])) {
            return -2;
        }
    }

    std::vector<size_t> b_ptr(n_bins + 1, 0);
    for (size_t b = 0; b < n_bins; ++b) b_ptr[b + 1] = b_ptr[b] + b_counts[b];
    std::vector<size_t> b_cursor = b_ptr;
    std::vector<size_t> b_cells(n_active);
    for (size_t i = 0; i < n_cells; ++i) {
        const int32_t bid = bin_ids[i];
        if (bid >= 0) {
            b_cells[b_cursor[static_cast<size_t>(bid)]++] = i;
        }
    }

    // Pre-validate ALL active cells' CSR column indices before mutating any output buffer (atomic error semantics)
    std::vector<int> err_b(n_bins, 0);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 4) num_threads(eff_threads)
#endif
    for (size_t b = 0; b < n_bins; ++b) {
        const size_t s0 = b_ptr[b];
        const size_t s1 = b_ptr[b + 1];
        for (size_t k = s0; k < s1; ++k) {
            const size_t i = b_cells[k];
            const int64_t p0 = indptr[i];
            const int64_t p1 = indptr[i + 1];
            for (int64_t p = p0; p < p1; ++p) {
                const int32_t g = indices[p];
                if (g < 0 || static_cast<size_t>(g) >= n_genes) {
                    err_b[b] = -4;
                    break;
                }
            }
            if (err_b[b] != 0) break;
        }
    }
    for (size_t b = 0; b < n_bins; ++b) {
        if (err_b[b] != 0) return err_b[b];
    }

    const double qnan = std::numeric_limits<double>::quiet_NaN();

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
#endif
    {
        std::vector<std::pair<int32_t, double>> row_tmp;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 4)
#endif
        for (size_t b = 0; b < n_bins; ++b) {
            const size_t s0 = b_ptr[b];
            const size_t s1 = b_ptr[b + 1];
            if (s0 == s1) continue;

            double* sy_b = (n_genes > 0) ? (out_sum_y + b * n_genes) : nullptr;
            double* sy2_b = (n_genes > 0) ? (out_sum_y2 + b * n_genes) : nullptr;
            int64_t* nnz_b = (out_nnz && n_genes > 0) ? (out_nnz + b * n_genes) : nullptr;

            int64_t nb = 0;
            double sl = 0.0;
            double sll = 0.0;
            double sl2 = 0.0;

            for (size_t k = s0; k < s1; ++k) {
                const size_t i = b_cells[k];
                const int64_t p0 = indptr[i];
                const int64_t p1 = indptr[i + 1];
                double lib_i = cell_lib_sizes ? cell_lib_sizes[i] : 0.0;

                // Fast check whether CSR row is strictly increasing (canonical, 99.99% of rows -> zero sort/copy)
                bool sorted_unique = true;
                int32_t last_g = -1;
                for (int64_t p = p0; p < p1; ++p) {
                    const int32_t g = indices[p];
                    if (g <= last_g) {
                        sorted_unique = false;
                        break;
                    }
                    last_g = g;
                }

                if (sorted_unique) {
                    for (int64_t p = p0; p < p1; ++p) {
                        const size_t gu = static_cast<size_t>(indices[p]);
                        const double v = data[p];
                        if (!std::isfinite(v) || v < 0.0) {
                            sy_b[gu] = qnan;
                            sy2_b[gu] = qnan;
                            continue;
                        }
                        if (!cell_lib_sizes && v > 0.0) lib_i += v;
                        sy_b[gu] += v;
                        sy2_b[gu] += v * v;
                        if (nnz_b && v > 0.0) nnz_b[gu] += 1;
                    }
                } else {
                    // Canonicalize unsorted or non-adjacent duplicate column indices before squaring
                    const size_t rlen = static_cast<size_t>(p1 - p0);
                    row_tmp.resize(rlen);
                    for (size_t t = 0; t < rlen; ++t) {
                        row_tmp[t] = {indices[p0 + static_cast<int64_t>(t)], data[p0 + static_cast<int64_t>(t)]};
                    }
                    std::sort(row_tmp.begin(), row_tmp.end(),
                              [](const std::pair<int32_t, double>& a, const std::pair<int32_t, double>& b_p) {
                                  return a.first < b_p.first;
                              });
                    size_t t = 0;
                    while (t < rlen) {
                        const int32_t g = row_tmp[t].first;
                        const size_t gu = static_cast<size_t>(g);
                        bool bad = false;
                        double v_sum = 0.0;
                        while (t < rlen && row_tmp[t].first == g) {
                            const double v = row_tmp[t].second;
                            if (!std::isfinite(v) || v < 0.0) {
                                bad = true;
                            } else {
                                v_sum += v;
                            }
                            ++t;
                        }
                        if (bad) {
                            sy_b[gu] = qnan;
                            sy2_b[gu] = qnan;
                        } else {
                            if (!cell_lib_sizes && v_sum > 0.0) lib_i += v_sum;
                            sy_b[gu] += v_sum;
                            sy2_b[gu] += v_sum * v_sum;
                            if (nnz_b && v_sum > 0.0) nnz_b[gu] += 1;
                        }
                    }
                }

                ++nb;
                sl += lib_i;
                if (lib_i > 0.0) {
                    sll += std::log(lib_i);
                    sl2 += lib_i * lib_i;
                }
            }
            out_n_cells[b] += nb;
            out_sum_lib[b] += sl;
            out_sum_log_lib[b] += sll;
            out_sum_lib2[b] += sl2;
        }
    }
    return 0;
}

int quickmaffs_csr_row_sums_f64(
    const int64_t* indptr,
    const double* data,
    size_t n_rows,
    size_t n_threads,
    double* out_row_sums
) {
    if (n_rows == 0) return 0;
    if (!indptr || !out_row_sums) return -1;
    const int64_t nnz = indptr[n_rows];
    if (indptr[0] != 0 || nnz < 0) return -4;
    if (nnz > 0 && !data) return -1;
    for (size_t i = 0; i < n_rows; ++i) {
        if (indptr[i] > indptr[i + 1] || indptr[i + 1] > nnz) return -4;
    }
    [[maybe_unused]] const int eff_threads = resolve_omp_threads(n_threads);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(eff_threads)
#endif
    for (size_t i = 0; i < n_rows; ++i) {
        double s = 0.0;
        const int64_t p0 = indptr[i];
        const int64_t p1 = indptr[i + 1];
        for (int64_t p = p0; p < p1; ++p) {
            const double v = data[p];
            if (std::isfinite(v) && v > 0.0) s += v;
        }
        out_row_sums[i] = s;
    }
    return 0;
}

static int fit_nb_layout(
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x_ptr,
    const double* log_offset_ptr,
    const double* contrast_ptr,
    const int32_t* groups_ptr,
    const int32_t* clusters_ptr,
    size_t g_count,
    size_t n,
    size_t f,
    double c_huber,
    int use_sample_weights,
    size_t max_iter,
    double tol,
    double eb_small_n_threshold,
    size_t n_threads,
    int fast_moments,
    double* out_beta,
    double* out_lfc_log2,
    double* out_se_log2,
    double* out_se_model_log2,
    double* out_t_stat,
    double* out_df_eff,
    double* out_p_raw,
    double* out_phi_group,
    size_t out_phi_group_cols,
    double* out_sample_weights,
    uint8_t* out_converged,
    int32_t* out_n_iter,
    uint8_t* out_testable,
    int offset_is_2d,
    nb_copies::Context* context,
    const HuberMomentLut* shared_huber = nullptr,
    const HuberMomentLut* shared_disp = nullptr,
    int eb_two_sided = 0,
    int allow_underdispersion = 0,
    double* out_var_sand_raw = nullptr,
    double* out_mean_mu = nullptr,
    double* out_poisson_var = nullptr,
    uint8_t* out_is_separated = nullptr,
    double* out_df_raw = nullptr,
    double* out_score_gram = nullptr,
    size_t score_gram_dim = 0,
    double* out_score_gram_diag_norm = nullptr,
    int64_t* out_score_gram_n_genes = nullptr,
    bool skip_pass4 = false,
    const double* obs_weights_ptr = nullptr,
    double* out_max_cl_lev = nullptr
) {
    if (g_count && (!indptr || !x_ptr || !log_offset_ptr || !contrast_ptr || !out_beta ||
        (!skip_pass4 && (!out_lfc_log2 || !out_se_log2 || !out_se_model_log2 ||
                         !out_t_stat || !out_df_eff || !out_p_raw)))) {
        return -1;
    }
    if (n == 0 || f == 0) return -1;
    if (std::isnan(c_huber) || c_huber <= 0.0) return -1;
    if (obs_weights_ptr) {
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(obs_weights_ptr[i]) || obs_weights_ptr[i] < 0.0) return -1;
        }
    }
    const int rc = g_count ? validate_csr(indptr, indices, data, g_count, n) : 0;
    if (rc != 0) return rc;

    [[maybe_unused]] const int eff_threads = resolve_omp_threads(n_threads);

    const bool finite_c = std::isfinite(c_huber);
    const bool use_lut = (fast_moments != 0);
    constexpr double C_DISP = 2.5;
    constexpr double PRIOR_DF = 4.0;

    // Build group buckets
    size_t k_count = 1;
    std::vector<size_t> group_inv(n, 0);
    std::vector<std::vector<size_t>> group_members;
    if (!groups_ptr) {
        group_members.resize(1);
        group_members[0].resize(n);
        for (size_t i = 0; i < n; ++i) group_members[0][i] = i;
    } else {
        std::vector<int32_t> uniq(groups_ptr, groups_ptr + n);
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        k_count = std::max<size_t>(uniq.size(), 1);
        group_members.resize(k_count);
        for (size_t i = 0; i < n; ++i) {
            const size_t idx = static_cast<size_t>(
                std::lower_bound(uniq.begin(), uniq.end(), groups_ptr[i]) - uniq.begin());
            group_inv[i] = idx;
            group_members[idx].push_back(i);
        }
    }

    if (out_phi_group && out_phi_group_cols != k_count) return -3;
    if (!g_count) {
        if (out_sample_weights) std::fill_n(out_sample_weights, n, 1.0);
        if (out_score_gram && !context && score_gram_dim > 0) {
            std::fill_n(out_score_gram, score_gram_dim * score_gram_dim, 0.0);
        }
        if (out_score_gram_diag_norm && !context) *out_score_gram_diag_norm = 0.0;
        if (out_score_gram_n_genes && !context) *out_score_gram_n_genes = 0;
        return 0;
    }
    // Build cluster buckets (reject P < 2)
    bool has_clusters = (clusters_ptr != nullptr);
    size_t p_clusters = n;
    std::vector<std::vector<size_t>> cluster_members;
    if (has_clusters) {
        std::vector<int32_t> uniq(clusters_ptr, clusters_ptr + n);
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        p_clusters = uniq.size();
        if (p_clusters < 2) {
            return -2;
        }
        cluster_members.resize(p_clusters);
        for (size_t i = 0; i < n; ++i) {
            const size_t idx = static_cast<size_t>(
                std::lower_bound(uniq.begin(), uniq.end(), clusters_ptr[i]) - uniq.begin());
            cluster_members[idx].push_back(i);
        }
    }


    std::optional<HuberMomentLut> local_huber, local_disp;
    const auto& lut_huber = shared_huber ? *shared_huber :
        local_huber.emplace(c_huber, use_lut && finite_c, eff_threads);
    const auto& lut_disp = shared_disp ? *shared_disp :
        local_disp.emplace(C_DISP, use_lut, eff_threads);

    if (!context && !skip_pass4 && !obs_weights_ptr && has_clusters && p_clusters < n) {
        using namespace nb_copies;
        if (out_score_gram && score_gram_dim != p_clusters) return -4;
        if (out_score_gram && (p_clusters > 65536 || (p_clusters > 0 && p_clusters > std::numeric_limits<size_t>::max() / p_clusters))) {
            return -2;
        }
        const bool want_v6 = out_var_sand_raw || out_mean_mu || out_poisson_var || out_is_separated ||
                             out_df_raw || out_score_gram || out_score_gram_diag_norm || out_score_gram_n_genes ||
                             out_max_cl_lev;
        std::vector<double> red_vsand(out_var_sand_raw ? g_count : 0, 1e12);
        std::vector<double> red_mmu(out_mean_mu ? g_count : 0, 0.0);
        std::vector<double> red_pvar(out_poisson_var ? g_count : 0, 0.0);
        std::vector<uint8_t> red_sep(out_is_separated ? g_count : 0, 0);
        std::vector<double> red_df_raw(out_df_raw ? g_count : 0, 1.0);
        std::vector<double> red_max_cl_lev(out_max_cl_lev ? g_count : 0, 0.0);
        std::vector<double> red_gram(out_score_gram ? p_clusters * p_clusters : 0, 0.0);
        double red_diag = 0.0;
        int64_t red_ng = 0;

        std::vector<double> row(n);
        std::vector<uint8_t> seen(n);
        std::vector<int32_t> touched;
        auto profiles = [&](const Index& strata, size_t g) {
            auto ids = refine(strata, [&](size_t i){ return log_offset_ptr[(offset_is_2d ? g*n : 0)+i]; });
            scatter_csr_row(indptr, indices, data, g, n, row.data(), seen.data(), touched);
            // An invalid stored contribution must survive selection even when
            // another entry in the same CSR column cancels its value.
            for (int64_t j = indptr[g]; j < indptr[g+1]; ++j) {
                const int32_t c_raw = indices[j];
                if (c_raw < 0 || static_cast<size_t>(c_raw) >= n) continue;
                if (!std::isfinite(data[j]) || data[j] < 0.)
                    row[static_cast<size_t>(c_raw)] = std::numeric_limits<double>::quiet_NaN();
            }
            ids = refine(ids, [&](size_t i){ return row[i]; });
            clear_csr_row(row.data(), seen.data(), touched);
            return ids;
        };
        auto fit = [&](const Index& keep, Context& state, Outputs out) {
            auto design = take(x_ptr, keep, f);
            auto donors = take(clusters_ptr, keep), groups = take(groups_ptr, keep);
            std::vector<double> offsets;
            for (size_t g = 0; g < (offset_is_2d ? g_count : 1); ++g) {
                auto selected = take(log_offset_ptr+g*n, keep);
                offsets.insert(offsets.end(), selected.begin(), selected.end());
            }
            Index remap(n, n);
            for (size_t j = 0; j < keep.size(); ++j) remap[keep[j]] = j;
            std::vector<int64_t> ptr(g_count+1);
            std::vector<int32_t> cols;
            std::vector<double> values;
            for (size_t g = 0; g < g_count; ++g) {
                for (int64_t j = indptr[g]; j < indptr[g+1]; ++j) {
                    const int32_t c_raw = indices[j];
                    if (c_raw < 0 || static_cast<size_t>(c_raw) >= n) continue;
                    auto col = remap[static_cast<size_t>(c_raw)];
                    if (col != n) { cols.push_back(static_cast<int32_t>(col)); values.push_back(data[j]); }
                }
                ptr[g+1] = cols.size();
            }
            const bool emit_v6 = want_v6 && !state.pilot;
            return fit_nb_layout(ptr.data(), cols.data(), values.data(), design.data(), offsets.data(),
                contrast_ptr, groups_ptr ? groups.data() : nullptr, donors.data(), g_count,
                keep.size(), f, c_huber, use_sample_weights, max_iter, tol, eb_small_n_threshold,
                n_threads, fast_moments, out.beta, out.lfc, out.se, out.model, out.t, out.df,
                out.p, out.phi, k_count, out.sw, out.converged, out.iterations, out.testable,
                offset_is_2d, &state, &lut_huber, &lut_disp, eb_two_sided, allow_underdispersion,
                (emit_v6 && out_var_sand_raw) ? red_vsand.data() : nullptr,
                (emit_v6 && out_mean_mu) ? red_mmu.data() : nullptr,
                (emit_v6 && out_poisson_var) ? red_pvar.data() : nullptr,
                (emit_v6 && out_is_separated) ? red_sep.data() : nullptr,
                (emit_v6 && out_df_raw) ? red_df_raw.data() : nullptr,
                (emit_v6 && out_score_gram) ? red_gram.data() : nullptr,
                (emit_v6 && out_score_gram) ? p_clusters : 0,
                (emit_v6 && out_score_gram_diag_norm) ? &red_diag : nullptr,
                (emit_v6 && out_score_gram_n_genes) ? &red_ng : nullptr,
                false,
                nullptr,
                (emit_v6 && out_max_cl_lev) ? red_max_cl_lev.data() : nullptr);
        };
        Outputs out{out_beta, out_lfc_log2, out_se_log2, out_se_model_log2, out_t_stat,
                    out_df_eff, out_p_raw, out_phi_group, out_sample_weights, out_converged,
                    out_n_iter, out_testable};
        const int rc = reduced(x_ptr, clusters_ptr, groups_ptr, n, f, g_count, k_count,
                               use_sample_weights, profiles, fit, out);
        if (rc != 1) {
            if (rc == 0 && want_v6) {
                if (out_var_sand_raw) std::copy(red_vsand.begin(), red_vsand.end(), out_var_sand_raw);
                if (out_mean_mu) std::copy(red_mmu.begin(), red_mmu.end(), out_mean_mu);
                if (out_poisson_var) std::copy(red_pvar.begin(), red_pvar.end(), out_poisson_var);
                if (out_is_separated) std::copy(red_sep.begin(), red_sep.end(), out_is_separated);
                if (out_df_raw) std::copy(red_df_raw.begin(), red_df_raw.end(), out_df_raw);
                if (out_score_gram) std::copy(red_gram.begin(), red_gram.end(), out_score_gram);
                if (out_score_gram_diag_norm) *out_score_gram_diag_norm = red_diag;
                if (out_score_gram_n_genes) *out_score_gram_n_genes = red_ng;
                if (out_max_cl_lev) std::copy(red_max_cl_lev.begin(), red_max_cl_lev.end(), out_max_cl_lev);
            }
            return rc;
        }
    }

    // Preserve parent sorted-cluster index mapping when singleton clusters (or exact-copy reduction
    // to 1 cell/donor) enter the HC2 branch so HC2 and CR2 write identical sorted-donor coordinates!
    std::vector<size_t> hc2_gram_idx;
    if (p_clusters == n) {
        if (clusters_ptr && has_clusters) {
            hc2_gram_idx.resize(n);
            for (size_t c = 0; c < p_clusters; ++c) {
                for (size_t i : cluster_members[c]) {
                    hc2_gram_idx[i] = c;
                }
            }
        }
        has_clusters = false;
        cluster_members.clear();
    }
    const size_t p_gram = has_clusters ? p_clusters : n;
    if (out_score_gram && score_gram_dim != p_gram) return -4;
    if (out_score_gram && (p_gram > 65536 || (p_gram > 0 && p_gram > std::numeric_limits<size_t>::max() / p_gram))) {
        return -2;
    }
    size_t intercept = f;
    std::vector<double> shift(f), shift_ratio(f), col_scale(f), x_scaled(n*f), c_scaled(f);
    for (size_t j = 0; j < f; ++j) {
        double lo = x_ptr[j], hi = lo;
        for (size_t i = 1; i < n; ++i) {
            lo = std::min(lo, x_ptr[i*f+j]);
            hi = std::max(hi, x_ptr[i*f+j]);
        }
        if (lo != hi) shift[j] = lo;
        else if (lo != 0.0 && intercept == f) intercept = j;
    }
    std::vector<double> implicit;
    double constant_value = 1., constant_contrast = 0.;
    if (intercept == f) {
        implicit = implicit_intercept(n, f, [&](size_t i, size_t j) { return x_ptr[i*f+j]; });
        if (implicit.empty()) {
            std::fill(shift.begin(), shift.end(), 0.0);
        } else {
            intercept = std::max_element(implicit.begin(), implicit.end(),
                [](double a, double b) { return std::abs(a) < std::abs(b); }) - implicit.begin();
            shift[intercept] = 0.;
            constant_contrast = std::inner_product(implicit.begin(), implicit.end(), contrast_ptr, 0.);
        }
    } else {
        constant_value = x_ptr[intercept];
        constant_contrast = contrast_ptr[intercept];
    }
    for (size_t j = 0; j < f; ++j) {
        for (size_t i = 0; i < n; ++i) {
            x_scaled[i*f+j] = !implicit.empty() && j == intercept ? 1. : x_ptr[i*f+j] - shift[j];
            col_scale[j] = std::max(col_scale[j], std::abs(x_scaled[i*f+j]));
        }
        if (col_scale[j] == 0.0) col_scale[j] = 1.0;
        c_scaled[j] = contrast_ptr[j];
        if (intercept != f) {
            shift_ratio[j] = shift[j] / constant_value;
            if (j == intercept) c_scaled[j] = constant_contrast;
            c_scaled[j] -= constant_contrast * shift_ratio[j];
        }
        c_scaled[j] /= col_scale[j];
        for (size_t i = 0; i < n; ++i) x_scaled[i*f+j] /= col_scale[j];
    }
    std::vector<double> ones(f, 1.), zeros(f);
    const auto orthogonal = observed_basis(n, f, [&](size_t i, size_t j){ return x_scaled[i*f+j]; },
                                           c_scaled, ones, zeros, zeros);
    {
        auto rotate = [&](double* row) {
            std::vector<double> orig(row, row+f);
            for (size_t j = 0; j < f; ++j)
                row[j] = std::inner_product(orthogonal.coordinates[j].begin(), orthogonal.coordinates[j].end(), orig.begin(), 0.);
        };
        for (size_t i = 0; i < n; ++i) rotate(x_scaled.data()+i*f);
        rotate(c_scaled.data());
    }
    x_ptr = x_scaled.data();
    contrast_ptr = c_scaled.data();

    double contrast_scale = 0.0;
    for (size_t j = 0; j < f; ++j) contrast_scale = std::max(contrast_scale, std::abs(contrast_ptr[j]));
    if (contrast_scale == 0.0) contrast_scale = 1.0;
    std::vector<double> unit_contrast(f);
    for (size_t j = 0; j < f; ++j) unit_contrast[j] = contrast_ptr[j] / contrast_scale;
    contrast_ptr = unit_contrast.data();


    size_t rank_x;
    std::vector<std::vector<double>> predictor_basis;
    std::vector<double> h_w = mallows_leverage_weights(x_ptr, n, f, rank_x, predictor_basis);

    // Precompute per-group normalized weights & Kish n_eff when obs_weights_ptr != nullptr
    std::vector<std::vector<double>> grp_wk_norm;
    std::vector<double> grp_n_eff;
    std::vector<double> cell_wk_norm;
    std::vector<uint8_t> grp_has_w;
    if (obs_weights_ptr) {
        grp_wk_norm.resize(k_count);
        grp_n_eff.resize(k_count, 0.0);
        grp_has_w.assign(k_count, 0);
        cell_wk_norm.assign(n, 0.0);
        for (size_t k = 0; k < k_count; ++k) {
            const auto& idxs = group_members[k];
            const size_t nk = idxs.size();
            if (nk == 0) continue;
            double wk_sum = 0.0;
            for (size_t i : idxs) wk_sum += std::max(obs_weights_ptr[i], 0.0);
            if (wk_sum > 0.0) {
                grp_has_w[k] = 1;
                grp_wk_norm[k].resize(nk);
                double wk_sq = 0.0;
                for (size_t t = 0; t < nk; ++t) {
                    const size_t i = idxs[t];
                    const double wn = std::max(obs_weights_ptr[i], 0.0) / wk_sum;
                    grp_wk_norm[k][t] = wn;
                    cell_wk_norm[i] = wn;
                    wk_sq += wn * wn;
                }
                grp_n_eff[k] = (wk_sq > 0.0) ? (1.0 / wk_sq) : static_cast<double>(nk);
            } else {
                grp_n_eff[k] = static_cast<double>(nk);
                const double inv_nk = 1.0 / static_cast<double>(nk);
                for (size_t i : idxs) cell_wk_norm[i] = inv_nk;
            }
        }
    }

    // Precompute (X^T X)^{-1} ONCE in O(N*F^2) (and weighted (X^T diag(obs_w) X)^{-1} if obs_weights_ptr)
    std::vector<double> xtx(f * f, 0.0), l_tmp(f * f), linv_tmp(f * f), xtx_inv(f * f);
    std::vector<double> xtx_inv_unw;
    if (obs_weights_ptr) {
        std::vector<double> xtx_u(f * f, 0.0);
        for (size_t i = 0; i < n; ++i) {
            const double wi = obs_weights_ptr[i];
            const double* xi = x_ptr + i * f;
            for (size_t r = 0; r < f; ++r) {
                const double xir = xi[r];
                const double wxir = wi * xir;
                for (size_t c = 0; c < f; ++c) {
                    xtx_u[r * f + c] += xir * xi[c];
                    xtx[r * f + c] += wxir * xi[c];
                }
            }
        }
        xtx_inv_unw.resize(f * f);
        invert_spd_with_ridge(xtx_u.data(), f, 1e-10, l_tmp, linv_tmp, xtx_inv_unw);
        invert_spd_with_ridge(xtx.data(), f, 1e-10, l_tmp, linv_tmp, xtx_inv);
    } else {
        for (size_t i = 0; i < n; ++i) {
            const double* xi = x_ptr + i * f;
            for (size_t r = 0; r < f; ++r) {
                const double xir = xi[r];
                for (size_t c = 0; c < f; ++c) xtx[r * f + c] += xir * xi[c];
            }
        }
        invert_spd_with_ridge(xtx.data(), f, 1e-10, l_tmp, linv_tmp, xtx_inv);
    }
    std::vector<double> h_ols(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const double* xi = x_ptr + i * f;
        double qf = 0.0;
        for (size_t r = 0; r < f; ++r) {
            double bxr = 0.0;
            const double* b_row = xtx_inv.data() + r * f;
            for (size_t c = 0; c < f; ++c) bxr += b_row[c] * xi[c];
            qf += xi[r] * bxr;
        }
        h_ols[i] = std::clamp(obs_weights_ptr ? (obs_weights_ptr[i] * qf) : qf, 0.0, 0.75);
    }

    // Build DesignAccel: exact contiguous unique-(X_row, group, cluster) bucketing (when discrete, U <= 64)
    // plus column-major SoA X layout for general continuous covariates.
    bool use_buckets = false;
    size_t n_buckets = 0;
    std::vector<uint32_t> perm, inv_perm;
    const uint32_t* inv_perm_ptr = nullptr;
    std::vector<size_t> b_start, b_end, b_grp, b_cl;
    std::vector<double> b_x;
    std::vector<std::vector<size_t>> grp_buckets, cl_buckets;
    std::vector<double> off_perm;

    bool off_safe_for_buckets = !offset_is_2d;
    if (off_safe_for_buckets) {
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(log_offset_ptr[i]) || std::abs(log_offset_ptr[i]) > 32.0) {
                off_safe_for_buckets = false;
                break;
            }
        }
    }

    if (!obs_weights_ptr && use_lut && !context && off_safe_for_buckets && n >= 64 &&
        n <= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        constexpr size_t MAX_BUCKETS = 256;
        std::vector<size_t> cl_inv_tmp(n, 0);
        if (has_clusters) {
            for (size_t p_idx = 0; p_idx < p_clusters; ++p_idx) {
                for (size_t i : cluster_members[p_idx]) cl_inv_tmp[i] = p_idx;
            }
        }
        std::vector<size_t> cell_b(n, 0);
        std::vector<size_t> b_counts;
        b_x.reserve(MAX_BUCKETS * f);
        b_grp.reserve(MAX_BUCKETS);
        b_cl.reserve(MAX_BUCKETS);
        b_counts.reserve(MAX_BUCKETS);
        bool ok_b = true;
        for (size_t i = 0; i < n; ++i) {
            const double* xi = x_ptr + i * f;
            const size_t gi = group_inv[i];
            const size_t ci = cl_inv_tmp[i];
            size_t found = n_buckets;
            for (size_t u = 0; u < n_buckets; ++u) {
                if (b_grp[u] == gi && b_cl[u] == ci &&
                    std::memcmp(b_x.data() + u * f, xi, f * sizeof(double)) == 0) {
                    found = u;
                    break;
                }
            }
            if (found == n_buckets) {
                if (n_buckets >= MAX_BUCKETS || (n_buckets + 1) * 8 > n) {
                    ok_b = false;
                    break;
                }
                b_x.insert(b_x.end(), xi, xi + f);
                b_grp.push_back(gi);
                b_cl.push_back(ci);
                b_counts.push_back(0);
                ++n_buckets;
            }
            cell_b[i] = found;
            ++b_counts[found];
        }
        if (ok_b && n_buckets >= 1) {
            use_buckets = true;
            b_start.resize(n_buckets);
            b_end.resize(n_buckets);
            size_t off_acc = 0;
            for (size_t u = 0; u < n_buckets; ++u) {
                b_start[u] = off_acc;
                off_acc += b_counts[u];
                b_end[u] = off_acc;
            }
            perm.resize(n);
            inv_perm.resize(n);
            std::vector<size_t> cursor = b_start;
            for (size_t i = 0; i < n; ++i) {
                const size_t pi = cursor[cell_b[i]]++;
                perm[pi] = static_cast<uint32_t>(i);
                inv_perm[i] = static_cast<uint32_t>(pi);
            }
            inv_perm_ptr = inv_perm.data();

            // Permute per-cell design arrays ONCE so every downstream loop sees consistent contiguous buckets.
            std::vector<double> x_p(n * f), hw_p(n), hols_p(n);
            off_perm.resize(n);
            std::vector<size_t> ginv_p(n);
            for (size_t pi = 0; pi < n; ++pi) {
                const size_t orig = perm[pi];
                std::memcpy(x_p.data() + pi * f, x_scaled.data() + orig * f, f * sizeof(double));
                off_perm[pi] = log_offset_ptr[orig];
                hw_p[pi] = h_w[orig];
                hols_p[pi] = h_ols[orig];
                ginv_p[pi] = group_inv[orig];
            }
            x_scaled.swap(x_p);
            x_ptr = x_scaled.data();
            log_offset_ptr = off_perm.data();
            h_w.swap(hw_p);
            h_ols.swap(hols_p);
            group_inv.swap(ginv_p);
            for (auto& qcol : predictor_basis) {
                std::vector<double> qp(n);
                for (size_t pi = 0; pi < n; ++pi) qp[pi] = qcol[perm[pi]];
                qcol.swap(qp);
            }
            for (auto& gm : group_members) gm.clear();
            for (size_t pi = 0; pi < n; ++pi) group_members[group_inv[pi]].push_back(pi);
            grp_buckets.resize(k_count);
            for (size_t u = 0; u < n_buckets; ++u) grp_buckets[b_grp[u]].push_back(u);
            if (has_clusters) {
                for (auto& cm : cluster_members) cm.clear();
                cl_buckets.resize(p_clusters);
                for (size_t u = 0; u < n_buckets; ++u) {
                    cl_buckets[b_cl[u]].push_back(u);
                    for (size_t pi = b_start[u]; pi < b_end[u]; ++pi) {
                        cluster_members[b_cl[u]].push_back(pi);
                    }
                }
            }
        } else {
            b_x.clear(); b_grp.clear(); b_cl.clear(); n_buckets = 0;
        }
    }

    std::vector<double> hw_eff_buf;
    if (obs_weights_ptr) {
        hw_eff_buf.resize(n);
        for (size_t i = 0; i < n; ++i) hw_eff_buf[i] = h_w[i] * obs_weights_ptr[i];
    }
    const std::vector<double>& hw_eff = obs_weights_ptr ? hw_eff_buf : h_w;

    // Column-major SoA copy of X (padded to multiple of 8) allocated only for non-bucket AVX-512 path
    const size_t n_pad = (n + 7u) & ~size_t(7u);
    const bool use_avx512_rt = quickmaffs_runtime_has_avx512dq();
    std::vector<double> x_col;
    if (use_avx512_rt && !use_buckets && use_lut) {
        x_col.assign(f * n_pad, 0.0);
        for (size_t col = 0; col < f; ++col) {
            double* dst = x_col.data() + col * n_pad;
            for (size_t i = 0; i < n; ++i) dst[i] = x_ptr[i * f + col];
        }
    }

    std::vector<double> beta(g_count * f, 0.0);
    std::vector<double> phi_group(g_count * k_count, 0.1);
    std::vector<double> phi_raw_group(g_count * k_count, 0.1);
    std::vector<double> mubar_group(g_count * k_count, 1.0);
    std::vector<uint8_t> valid_gene(g_count, 1), invalid_input(g_count, 0);
    std::vector<uint8_t> cluster_replicated(g_count, 1);
    std::vector<uint8_t> converged(g_count, 0);
    std::vector<int32_t> n_iter(g_count, 0);

    // PASS 1: Detect degenerate genes (nnz < 2) + exact-order OLS init +
    //         3-step Huberized NB(phi=0.2) IRLS warm-start + initial group dispersions
#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
#endif
    {
        std::vector<double> mu_buf(n), rhs(f), grad(f), hess(f * f), l(f * f), y_tmp(f), delta(f);
        std::vector<double> y_row(n, 0.0);
        std::vector<uint8_t> seen(n, 0);
        std::vector<int32_t> touched;
        PhiScratch psc;
        touched.reserve(256);

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t g = 0; g < g_count; ++g) {
            if (context && !context->owns(g)) {
                valid_gene[g] = 0;
                converged[g] = 1;
                continue;
            }
            scatter_csr_row_perm(indptr, indices, data, g, n, inv_perm_ptr, y_row.data(), seen.data(), touched);
            for (int64_t j = indptr[g]; j < indptr[g+1]; ++j) {
                if (data[j] < 0.0 || !std::isfinite(data[j])) invalid_input[g] = 1;
            }
            const double* off_g = log_offset_ptr + (offset_is_2d ? g * n : 0);
            size_t nnz = 0;
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(y_row[i]) || y_row[i] < 0.0 || !std::isfinite(off_g[i])) {
                    invalid_input[g] = 1;
                    break;
                }
                if (y_row[i] > 0.0) ++nnz;
            }
            if (has_clusters && nnz >= 2) {
                nnz = 0;
                for (const auto& members : cluster_members) {
                    if (std::any_of(members.begin(), members.end(), [&](size_t i) { return y_row[i] > 0; })) ++nnz;
                    if (nnz >= 2) break;
                }
            }
            if (invalid_input[g] || nnz < 2) {
                valid_gene[g] = 0;
                converged[g] = 1;
                clear_csr_row(y_row.data(), seen.data(), touched);
                continue;
            }
            if (context && context->cached()) {
                clear_csr_row(y_row.data(), seen.data(), touched);
                continue;
            }
            std::fill(rhs.begin(), rhs.end(), 0.0);
            double* b_g = beta.data() + g * f;
            if (valid_gene[g]) {
                if (use_buckets) {
                    for (size_t u = 0; u < n_buckets; ++u) {
                        double sum_ly = 0.0;
                        const size_t bs = b_start[u], be = b_end[u];
                        for (size_t i = bs; i < be; ++i) {
                            sum_ly += std::log(std::max(y_row[i], 0.0) + 0.5) - off_g[i];
                        }
                        const double* xu = b_x.data() + u * f;
                        for (size_t j = 0; j < f; ++j) rhs[j] += sum_ly * xu[j];
                    }
                } else if (obs_weights_ptr) {
                    for (size_t i = 0; i < n; ++i) {
                        const double ly = (std::log(std::max(y_row[i], 0.0) + 0.5) - off_g[i]) * obs_weights_ptr[i];
                        const double* xi = x_ptr + i * f;
                        for (size_t j = 0; j < f; ++j) rhs[j] += ly * xi[j];
                    }
                } else {
                    for (size_t i = 0; i < n; ++i) {
                        const double ly = std::log(std::max(y_row[i], 0.0) + 0.5) - off_g[i];
                        const double* xi = x_ptr + i * f;
                        for (size_t j = 0; j < f; ++j) rhs[j] += ly * xi[j];
                    }
                }
                for (size_t r = 0; r < f; ++r) {
                    double sum = 0.0;
                    for (size_t c = 0; c < f; ++c) sum += xtx_inv[r * f + c] * rhs[c];
                    b_g[r] = sum;
                }
                // 3-step robust Huberized NB(phi=0.2) IRLS warm-start (or unclipped NB(phi=0.1) if c=inf)
                for (int ws = 0; ws < 3; ++ws) {
                    std::fill(grad.begin(), grad.end(), 0.0);
                    std::fill(hess.begin(), hess.end(), 0.0);
                    if (finite_c && use_lut && use_buckets) {
                        for (size_t u = 0; u < n_buckets; ++u) {
                            const double* xu = b_x.data() + u * f;
                            double xb = 0.0;
                            for (size_t j = 0; j < f; ++j) xb += b_g[j] * xu[j];
                            double s_g = 0.0, s_b = 0.0;
                            sparse_pass1_ws_bucket_kernel(
                                y_row.data(), off_g, h_w.data(), b_start[u], b_end[u], xb,
                                c_huber, lut_huber, s_g, s_b);
                            for (size_t r = 0; r < f; ++r) {
                                const double xur = xu[r];
                                grad[r] += s_g * xur;
                                const double bwr = s_b * xur;
                                double* h_row = hess.data() + r * f;
                                for (size_t c = r; c < f; ++c) h_row[c] += bwr * xu[c];
                            }
                        }
                    } else {
                        for (size_t i = 0; i < n; ++i) {
                            const double* xi = x_ptr + i * f;
                            double eta = off_g[i];
                            for (size_t j = 0; j < f; ++j) eta += b_g[j] * xi[j];
                            const double mui = std::exp(std::clamp(eta, -20.0, 40.0));
                            double g_sc, bw_ws;
                            if (finite_c) {
                                constexpr double PHI_WS = 0.2;
                                if (use_lut) {
                                    constexpr double INV_PHI_WS = 5.0;
                                    const double pm_ws = PHI_WS * mui;
                                    const double inv_den_ws = 1.0 / (1.0 + pm_ws);
                                    const double v_ws = mui * (1.0 + pm_ws);
                                    const double sd_ws = std::sqrt(v_ws);
                                    const double inv_sd_ws = 1.0 / sd_ws;
                                    double a_ws, m_ws;
                                    lut_huber.eval_am_precomp(
                                        mui, PHI_WS, INV_PHI_WS, pm_ws, inv_den_ws, v_ws, sd_ws, inv_sd_ws, a_ws, m_ws);
                                    const double psi_ws =
                                        std::clamp((std::max(y_row[i], 0.0) - mui) * inv_sd_ws, -c_huber, c_huber) - a_ws;
                                    g_sc = hw_eff[i] * (mui * inv_sd_ws) * psi_ws;
                                    bw_ws = hw_eff[i] * (mui * inv_den_ws) * std::max(m_ws, 1e-8);
                                } else {
                                    const double v_ws = mui + PHI_WS * mui * mui;
                                    const double sd_ws = std::sqrt(v_ws);
                                    double a_ws, m_ws, q2_ws;
                                    nb_huber_moments_scalar(mui, PHI_WS, c_huber, a_ws, m_ws, q2_ws, false);
                                    const double psi_ws =
                                        std::clamp((std::max(y_row[i], 0.0) - mui) / sd_ws, -c_huber, c_huber) - a_ws;
                                    g_sc = hw_eff[i] * (mui / sd_ws) * psi_ws;
                                    bw_ws = hw_eff[i] * (mui * mui / v_ws) * std::max(m_ws, 1e-8);
                                }
                            } else {
                                const double inv_fac = hw_eff[i] / (1.0 + 0.1 * mui);
                                g_sc = (std::max(y_row[i], 0.0) - mui) * inv_fac;
                                bw_ws = mui * inv_fac;
                            }
                            for (size_t r = 0; r < f; ++r) {
                                const double xir = xi[r];
                                grad[r] += g_sc * xir;
                                const double bwr = bw_ws * xir;
                                double* h_row = hess.data() + r * f;
                                for (size_t c = r; c < f; ++c) h_row[c] += bwr * xi[c];
                            }
                        }
                    }
                    for (size_t r = 0; r < f; ++r) {
                        for (size_t c = 0; c < r; ++c) hess[r * f + c] = hess[c * f + r];
                    }
                    solve_spd_with_ridge(hess.data(), grad.data(), f, 1e-6, l, y_tmp, delta);
                    const double max_step = use_buckets
                        ? predictor_step(b_x.data(), n_buckets, delta)
                        : predictor_step(x_ptr, n, delta);
                    if (max_step > 2.0) {
                        const double sc = 2.0 / max_step;
                        for (double& d : delta) d *= sc;
                    }
                    for (size_t j = 0; j < f; ++j) b_g[j] += delta[j];
                }
            }
            if (use_buckets) {
                for (size_t u = 0; u < n_buckets; ++u) {
                    const double* xu = b_x.data() + u * f;
                    double xb = 0.0;
                    for (size_t j = 0; j < f; ++j) xb += b_g[j] * xu[j];
                    sparse_bucket_exp_mu_kernel(off_g, b_start[u], b_end[u], xb, mu_buf.data());
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    double eta = off_g[i];
                    const double* xi = x_ptr + i * f;
                    for (size_t j = 0; j < f; ++j) eta += b_g[j] * xi[j];
                    mu_buf[i] = std::exp(std::clamp(eta, -20.0, 40.0));
                }
            }
            estimate_gene_group_phi(
                y_row.data(), mu_buf.data(), h_ols.data(), group_members, C_DISP, lut_disp, nullptr,
                phi_raw_group.data() + g * k_count, mubar_group.data() + g * k_count, psc,
                obs_weights_ptr ? &grp_wk_norm : nullptr);
            for (size_t k = 0; k < k_count; ++k) {
                phi_raw_group[g * k_count + k] = std::min(phi_raw_group[g * k_count + k], 4.0);
            }
            clear_csr_row(y_row.data(), seen.data(), touched);
        }
    }
    phi_group = phi_raw_group;
    auto moderate = [&] {
        if (context && context->mixed) {
            auto eligible = valid_gene;
            context->pool({&phi_group, &mubar_group, &beta}, {&eligible, &converged}, {&n_iter});
            phi_raw_group = phi_group;
            for (size_t g = 0; g < g_count; ++g)
                if (!context->owns(g)) converged[g] = 1;
            apply_eb_dispersion_moderation(
                phi_group, mubar_group, eligible, k_count, group_members, PRIOR_DF,
                obs_weights_ptr ? &grp_n_eff : nullptr);
        } else {
            apply_eb_dispersion_moderation(
                phi_group, mubar_group, valid_gene, k_count, group_members, PRIOR_DF,
                obs_weights_ptr ? &grp_n_eff : nullptr);
        }
    };
    moderate();

    std::vector<double> sample_w =
        context && !context->first_weights.empty() ? context->first_weights :
            use_sample_weights
            ? compute_sample_weights_csr_omp(indptr, indices, data, x_ptr, log_offset_ptr, offset_is_2d, beta, phi_group,
                                             group_inv, g_count, n, f, k_count, valid_gene, eff_threads, lut_disp, inv_perm_ptr,
                                             (obs_weights_ptr && has_clusters) ? &cluster_members : nullptr)
            : std::vector<double>(n, 1.0);

    if (context && context->pilot) {
        context->first_weights = sample_w;
        if (max_iter < 6) { context->final_weights = sample_w; return 0; }
    }

    auto run_irls_phase = [&](size_t iter_start, size_t iter_end) {
        if (context && context->cached()) return;
        std::vector<double> sw_hw(n);
        for (size_t i = 0; i < n; ++i) sw_hw[i] = sample_w[i] * hw_eff[i];

#ifdef _OPENMP
        #pragma omp parallel num_threads(eff_threads)
#endif
        {
            std::vector<double> grad(f), hess(f * f), l(f * f), y_tmp(f), delta(f), inv_phi_g(k_count);
            std::vector<double> y_row(n, 0.0);
            std::vector<uint8_t> seen(n, 0);
            std::vector<int32_t> touched;
            touched.reserve(256);

#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 32)
#endif
            for (size_t g = 0; g < g_count; ++g) {
                if (converged[g]) continue;
                scatter_csr_row_perm(indptr, indices, data, g, n, inv_perm_ptr, y_row.data(), seen.data(), touched);
                double* b_g = beta.data() + g * f;
                const double* phi_g = phi_group.data() + g * k_count;
                const double* off_g = log_offset_ptr + (offset_is_2d ? g * n : 0);
                for (size_t k = 0; k < k_count; ++k) {
                    inv_phi_g[k] = (phi_g[k] > 0.0) ? (1.0 / phi_g[k]) : 0.0;
                }

                for (size_t it = iter_start; it <= iter_end; ++it) {
                    std::fill(grad.begin(), grad.end(), 0.0);
                    std::fill(hess.begin(), hess.end(), 0.0);

                    if (finite_c && use_lut && use_buckets) {
                        for (size_t u = 0; u < n_buckets; ++u) {
                            const double* xu = b_x.data() + u * f;
                            double xb = 0.0;
                            for (size_t col = 0; col < f; ++col) xb += b_g[col] * xu[col];
                            const size_t gk = b_grp[u];
                            double s_g = 0.0, s_b = 0.0;
                            sparse_irls_phase_bucket_kernel(
                                y_row.data(), off_g, sw_hw.data(), b_start[u], b_end[u], xb,
                                phi_g[gk], inv_phi_g[gk], c_huber, lut_huber, s_g, s_b);
                            for (size_t r = 0; r < f; ++r) {
                                const double xur = xu[r];
                                grad[r] += s_g * xur;
                                const double bwr = s_b * xur;
                                double* h_row = hess.data() + r * f;
                                for (size_t c = r; c < f; ++c) h_row[c] += bwr * xu[c];
                            }
                        }
                    } else {
                        size_t i = 0;
                        if (finite_c && use_lut && !use_buckets && n >= 8 && !x_col.empty()) {
                            i = sparse_irls_phase_nobucket_kernel(
                                y_row.data(), off_g, sw_hw.data(), x_ptr, x_col.data(), n, n_pad, f,
                                b_g, group_inv.data(), phi_g, inv_phi_g.data(), c_huber, lut_huber,
                                grad.data(), hess.data());
                        }
                        for (; i < n; ++i) {
                            const double* xi = x_ptr + i * f;
                            double eta = off_g[i];
                            for (size_t j = 0; j < f; ++j) eta += b_g[j] * xi[j];
                            const double mui = std::exp(std::clamp(eta, -20.0, 40.0));
                            const size_t gk = group_inv[i];
                            const double phii = phi_g[gk];
                            const double swi = sw_hw[i];
                            double g_sc, bw;
                            if (finite_c && use_lut) {
                                const double pm = phii * mui;
                                const double denom_nb = 1.0 + pm;
                                const double inv_denom_nb = 1.0 / denom_nb;
                                const double v_nb = mui * denom_nb;
                                const double sd_nb = std::sqrt(v_nb);
                                const double inv_sd_nb = 1.0 / sd_nb;
                                double a_i, m_i;
                                lut_huber.eval_am_precomp(
                                    mui, phii, inv_phi_g[gk], pm, inv_denom_nb, v_nb, sd_nb, inv_sd_nb, a_i, m_i);
                                const double r_nb = (y_row[i] - mui) * inv_sd_nb;
                                const double psi_adj = std::clamp(r_nb, -c_huber, c_huber) - a_i;
                                const double m_val = std::max(m_i, 1e-8);
                                g_sc = swi * (mui * inv_sd_nb) * psi_adj;
                                bw = swi * (mui * inv_denom_nb) * m_val;
                            } else {
                                const double v_nb = mui + phii * mui * mui;
                                const double sd_nb = std::sqrt(v_nb);
                                double psi_adj, m_val;
                                if (finite_c) {
                                    double a_i, m_i, q2_i;
                                    lut_huber.eval(mui, phii, a_i, m_i, q2_i);
                                    const double r_nb = (y_row[i] - mui) / sd_nb;
                                    psi_adj = std::clamp(r_nb, -c_huber, c_huber) - a_i;
                                    m_val = std::max(m_i, 1e-8);
                                } else {
                                    psi_adj = (y_row[i] - mui) / sd_nb;
                                    m_val = 1.0;
                                }
                                g_sc = swi * (mui / sd_nb) * psi_adj;
                                bw = swi * (mui * mui / v_nb) * m_val;
                            }

                            for (size_t r = 0; r < f; ++r) {
                                const double xir = xi[r];
                                grad[r] += g_sc * xir;
                                const double bwr = bw * xir;
                                double* h_row = hess.data() + r * f;
                                for (size_t c = r; c < f; ++c) h_row[c] += bwr * xi[c];
                            }
                        }
                    }
                    for (size_t r = 0; r < f; ++r) {
                        for (size_t c = 0; c < r; ++c) hess[r * f + c] = hess[c * f + r];
                    }

                    solve_spd_with_ridge(hess.data(), grad.data(), f, 1e-6, l, y_tmp, delta);
                    const double max_step = use_buckets
                        ? predictor_step(b_x.data(), n_buckets, delta)
                        : predictor_step(x_ptr, n, delta);
                    if (max_step > 2.0) {
                        const double sc = 2.0 / max_step;
                        for (double& d : delta) d *= sc;
                    }
                    const double max_app = std::min(max_step, 2.0);
                    for (size_t j = 0; j < f; ++j) {
                        b_g[j] += delta[j];
                    }
                    n_iter[g] = static_cast<int32_t>(it);
                    if (max_app < tol) {
                        converged[g] = 1;
                        break;
                    }
                }
                clear_csr_row(y_row.data(), seen.data(), touched);
            }
        }
    };

    std::vector<uint8_t> phi_done(g_count, 0);
    for (size_t g = 0; g < g_count; ++g) {
        if (!valid_gene[g]) phi_done[g] = 1;
    }

    auto refresh_phi = [&](double damp, bool force_all) {
        std::vector<double> phi_prev = phi_group;
        std::vector<double> sw_hw_ref(n);
        for (size_t i = 0; i < n; ++i) sw_hw_ref[i] = sample_w[i] * hw_eff[i];
#ifdef _OPENMP
        #pragma omp parallel num_threads(eff_threads)
#endif
        {
            std::vector<double> mu_buf(n), bw_buf(n), hat_h_buf(n), y_row(n, 0.0), inv_phi_g(k_count);
            std::vector<double> hess_h(f * f), l_h(f * f), linv_h(f * f), b_inv_h(f * f);
            std::vector<uint8_t> seen(n, 0);
            std::vector<int32_t> touched;
            PhiScratch psc;
            touched.reserve(256);

#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 32)
#endif
            for (size_t g = 0; g < g_count; ++g) {
                if (context && context->cached()) continue;
                if (!valid_gene[g]) continue;
                if (!force_all && phi_done[g]) continue;
                scatter_csr_row_perm(indptr, indices, data, g, n, inv_perm_ptr, y_row.data(), seen.data(), touched);
                const double* b_g = beta.data() + g * f;
                const double* phi_prev_g = phi_prev.data() + g * k_count;
                const double* off_g = log_offset_ptr + (offset_is_2d ? g * n : 0);
                for (size_t k = 0; k < k_count; ++k) {
                    inv_phi_g[k] = (phi_prev_g[k] > 0.0) ? (1.0 / phi_prev_g[k]) : 0.0;
                }
                std::fill(hess_h.begin(), hess_h.end(), 0.0);
                if (finite_c && use_lut && use_buckets) {
                    for (size_t u = 0; u < n_buckets; ++u) {
                        const double* xu = b_x.data() + u * f;
                        double xb = 0.0;
                        for (size_t j = 0; j < f; ++j) xb += b_g[j] * xu[j];
                        const size_t gk = b_grp[u];
                        const double s_b = sparse_refresh_phi_bucket_kernel(
                            off_g, sw_hw_ref.data(), b_start[u], b_end[u], xb,
                            phi_prev_g[gk], inv_phi_g[gk], c_huber, lut_huber,
                            mu_buf.data(), bw_buf.data());
                        for (size_t r = 0; r < f; ++r) {
                            const double bwr = s_b * xu[r];
                            double* h_row = hess_h.data() + r * f;
                            for (size_t c = r; c < f; ++c) h_row[c] += bwr * xu[c];
                        }
                    }
                    for (size_t r = 0; r < f; ++r) {
                        for (size_t c = 0; c < r; ++c) hess_h[r * f + c] = hess_h[c * f + r];
                    }
                    invert_spd_with_ridge(hess_h.data(), f, 1e-8, l_h, linv_h, b_inv_h);
                    for (size_t u = 0; u < n_buckets; ++u) {
                        const double* xu = b_x.data() + u * f;
                        double qf = 0.0;
                        for (size_t r = 0; r < f; ++r) {
                            double bxr = 0.0;
                            const double* b_row = b_inv_h.data() + r * f;
                            for (size_t c = 0; c < f; ++c) bxr += b_row[c] * xu[c];
                            qf += xu[r] * bxr;
                        }
                        sparse_clamp_hat_h_kernel(bw_buf.data(), hat_h_buf.data(), b_start[u], b_end[u], qf, 0.75);
                    }
                } else {
                    for (size_t i = 0; i < n; ++i) {
                        double eta = off_g[i];
                        const double* xi = x_ptr + i * f;
                        for (size_t j = 0; j < f; ++j) eta += b_g[j] * xi[j];
                        const double mui = std::exp(std::clamp(eta, -20.0, 40.0));
                        mu_buf[i] = mui;
                        const size_t gk = group_inv[i];
                        const double phii = phi_prev_g[gk];
                        const double v_nb = mui + phii * mui * mui;
                        double m_val = 1.0;
                        if (finite_c) {
                            if (use_lut) {
                                const double pm = phii * mui;
                                const double inv_den = 1.0 / (1.0 + pm);
                                const double sd_nb = std::sqrt(v_nb);
                                m_val = std::max(
                                    lut_huber.eval_m_precomp(mui, phii, inv_phi_g[gk], pm, inv_den, v_nb, sd_nb, 1.0 / sd_nb),
                                    1e-8);
                            } else {
                                double a_i, m_i, q2_i;
                                lut_huber.eval(mui, phii, a_i, m_i, q2_i);
                                m_val = std::max(m_i, 1e-8);
                            }
                        }
                        const double bwi = sw_hw_ref[i] * (mui * mui / v_nb) * m_val;
                        bw_buf[i] = bwi;
                        for (size_t r = 0; r < f; ++r) {
                            const double bwr = bwi * xi[r];
                            double* h_row = hess_h.data() + r * f;
                            for (size_t c = r; c < f; ++c) h_row[c] += bwr * xi[c];
                        }
                    }
                    for (size_t r = 0; r < f; ++r) {
                        for (size_t c = 0; c < r; ++c) hess_h[r * f + c] = hess_h[c * f + r];
                    }
                    invert_spd_with_ridge(hess_h.data(), f, 1e-8, l_h, linv_h, b_inv_h);
                    for (size_t i = 0; i < n; ++i) {
                        const double* xi = x_ptr + i * f;
                        double qf = 0.0;
                        for (size_t r = 0; r < f; ++r) {
                            double bxr = 0.0;
                            const double* b_row = b_inv_h.data() + r * f;
                            for (size_t c = 0; c < f; ++c) bxr += b_row[c] * xi[c];
                            qf += xi[r] * bxr;
                        }
                        hat_h_buf[i] = std::clamp(bw_buf[i] * qf, 0.0, 0.75);
                    }
                }
                estimate_gene_group_phi(
                    y_row.data(), mu_buf.data(), hat_h_buf.data(), group_members, C_DISP, lut_disp,
                    phi_prev_g,
                    phi_raw_group.data() + g * k_count, mubar_group.data() + g * k_count, psc,
                    obs_weights_ptr ? &grp_wk_norm : nullptr);
                clear_csr_row(y_row.data(), seen.data(), touched);
            }
        }
        phi_group = phi_raw_group;
        moderate();
        if (damp < 1.0) {
            const double w_old = 1.0 - damp;
            for (size_t g = 0; g < g_count; ++g) {
                if (!valid_gene[g]) continue;
                if (!force_all && phi_done[g]) {
                    for (size_t k = 0; k < k_count; ++k) phi_group[g * k_count + k] = phi_prev[g * k_count + k];
                    continue;
                }
                double max_dl = 0.0;
                for (size_t k = 0; k < k_count; ++k) {
                    const size_t idx = g * k_count + k;
                    const double lp_old = std::log(std::max(phi_prev[idx], 1e-4));
                    const double lp_new = std::log(std::max(phi_group[idx], 1e-4));
                    const double lp_upd = w_old * lp_old + damp * lp_new;
                    phi_group[idx] = std::clamp(std::exp(lp_upd), 1e-4, 20.0);
                    max_dl = std::max(max_dl, std::abs(lp_new - lp_old));
                }
                if (!force_all && converged[g] && max_dl < 1e-3) {
                    phi_done[g] = 1;
                } else {
                    phi_done[g] = 0;
                    converged[g] = 0;
                }
            }
        } else {
            for (size_t g = 0; g < g_count; ++g) {
                if (valid_gene[g]) {
                    phi_done[g] = 0;
                    converged[g] = 0;
                }
            }
        }
    };

    const size_t first_end = std::min<size_t>(max_iter, 5);
    if (first_end >= 1) run_irls_phase(1, first_end);

    if (max_iter >= 6) {
        refresh_phi(0.7, true);
        if (use_sample_weights) {
            sample_w = context && !context->final_weights.empty() ? context->final_weights :
                compute_sample_weights_csr_omp(indptr, indices, data, x_ptr, log_offset_ptr, offset_is_2d, beta,
                                                      phi_group, group_inv, g_count, n, f, k_count, valid_gene, eff_threads, lut_disp, inv_perm_ptr,
                                                      (obs_weights_ptr && has_clusters) ? &cluster_members : nullptr);
            if (context && context->pilot) { context->final_weights = sample_w; return 0; }
        }
        for (size_t g = 0; g < g_count; ++g) {
            if (valid_gene[g]) {
                phi_done[g] = 0;
                converged[g] = 0;
            }
        }
        run_irls_phase(6, std::min<size_t>(max_iter, 10));
    }

    if (max_iter >= 11) {
        refresh_phi(0.5, false);
        run_irls_phase(11, std::min<size_t>(max_iter, 15));
    }

    if (max_iter >= 16) {
        refresh_phi(0.5, false);
        run_irls_phase(16, std::min<size_t>(max_iter, 20));
    }

    if (max_iter >= 21) {
        refresh_phi(0.5, false);
        run_irls_phase(21, max_iter);
    }

    if (skip_pass4) {
        for (size_t g = 0; g < g_count; ++g) {
            if (invalid_input[g] || !valid_gene[g]) {
                const double nan = std::numeric_limits<double>::quiet_NaN();
                std::fill_n(beta.data() + g * f, f, nan);
                std::fill_n(phi_group.data() + g * k_count, k_count, nan);
                converged[g] = 0;
            }
        }
        for (size_t g = 0; g < g_count; ++g) {
            orthogonal.restore(beta.data() + g * f);
            orthogonal.minimum_norm(beta.data() + g * f);
        }
        for (size_t i = 0; i < beta.size(); ++i) out_beta[i] = beta[i] / col_scale[i % f];
        if (intercept != f) {
            for (size_t g = 0; g < g_count; ++g) {
                double correction = 0.0;
                for (size_t j = 0; j < f; ++j) correction += out_beta[g * f + j] * shift_ratio[j];
                out_beta[g * f + intercept] -= correction;
                if (!implicit.empty()) {
                    const double level = out_beta[g * f + intercept];
                    out_beta[g * f + intercept] = 0.0;
                    for (size_t j = 0; j < f; ++j) out_beta[g * f + j] += level * implicit[j];
                }
            }
        }
        if (out_phi_group && out_phi_group_cols == k_count) {
            std::copy(phi_group.begin(), phi_group.end(), out_phi_group);
        }
        if (out_sample_weights) {
            if (use_buckets) {
                for (size_t pi = 0; pi < n; ++pi) out_sample_weights[perm[pi]] = sample_w[pi];
            } else {
                std::copy(sample_w.begin(), sample_w.end(), out_sample_weights);
            }
        }
        if (out_converged) std::copy(converged.begin(), converged.end(), out_converged);
        if (out_n_iter) std::copy(n_iter.begin(), n_iter.end(), out_n_iter);
        if (out_testable) {
            for (size_t g = 0; g < g_count; ++g) out_testable[g] = valid_gene[g] && converged[g];
        }
        return 0;
    }

    // PASS 4: Exact Bread, Full (F+K)x(F+K) Misspecification-Robust Schur-Complement Stefanski-Boos & CR2/HC2 Sandwich
    std::vector<double> sw_hw(n);
    for (size_t i = 0; i < n; ++i) sw_hw[i] = sample_w[i] * hw_eff[i];

    std::vector<double> var_sand(g_count, 0.0), model_var_raw(g_count, 1e-18), df_eff(g_count, 1.0);
    std::vector<double> poisson_var(g_count, 0.0);
    std::vector<double> max_cl_lev(out_max_cl_lev ? g_count : 0, 0.0);
    std::vector<uint8_t> within_range(g_count, 1);
    std::vector<double> min_mu(g_count, 0.0), mean_mu(g_count, 0.0);

    const bool need_gram = (out_score_gram || out_score_gram_diag_norm || out_score_gram_n_genes) &&
                           !(context && context->cached());
    const bool use_tls_gram_all = (out_score_gram != nullptr) && need_gram && (p_gram <= 512);
    std::vector<double> gram_chunk((out_score_gram && need_gram) ? p_gram * p_gram : 0, 0.0);
    std::vector<std::vector<double>> gram_per_tid(use_tls_gram_all ? static_cast<size_t>(eff_threads) : 0);
    std::vector<int64_t> n_gram_per_tid(need_gram ? static_cast<size_t>(eff_threads) : 0, 0);
    int64_t n_gram_chunk = 0;

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
#endif
    {
#ifdef _OPENMP
        const size_t tid = static_cast<size_t>(omp_get_thread_num());
#else
        const size_t tid = 0;
#endif
        std::vector<double> u_sc(n), bw(n), mw(n), mu_buf(n), r1m_buf(n), psi_buf(n), r_raw_buf(n), xv_buf(n), u_joint(n), psi_phi_buf(n), h_raw_buf(n);
        std::vector<double> y_row(n, 0.0);
        std::vector<uint8_t> seen(n, 0);
        std::vector<int32_t> touched;
        touched.reserve(256);

        std::vector<double> s_p_vec(need_gram ? p_gram : 0, 0.0);
        const bool use_tls_gram = use_tls_gram_all;
        constexpr size_t Z_BATCH_CAP = 16;
        if (use_tls_gram) {
            gram_per_tid[tid].assign(p_gram * p_gram, 0.0);
        }
        double* gram_tls_ptr = use_tls_gram ? gram_per_tid[tid].data() : nullptr;
        std::vector<double> z_batch((!use_tls_gram && out_score_gram && need_gram) ? Z_BATCH_CAP * p_gram : 0, 0.0);
        size_t z_batch_cnt = 0;
        int64_t n_gram_tls = 0;
        auto flush_z_batch = [&]() {
            if (z_batch_cnt == 0) return;
#ifdef _OPENMP
            #pragma omp critical(quickmaffs_score_gram_acc)
#endif
            {
                for (size_t b_i = 0; b_i < z_batch_cnt; ++b_i) {
                    const double* zv = z_batch.data() + b_i * p_gram;
                    for (size_t r = 0; r < p_gram; ++r) {
                        const double zr = zv[r];
                        double* grow = gram_chunk.data() + r * p_gram;
                        for (size_t c = r; c < p_gram; ++c) grow[c] += zr * zv[c];
                    }
                }
            }
            z_batch_cnt = 0;
        };

        std::vector<double> hess(f * f), l(f * f), linv(f * f), b_inv(f * f), v_g(f), v_tilde(f), g_p(f);
        std::vector<double> a_tilde(f * f), a_tilde_t(f * f), aug_m(f * f), aug_b(f);
        std::vector<double> a_bp_all(k_count * f), a_pb_k(f), s_k_vec(k_count);
        std::vector<double> g_sum(f * f), bg_mat(f * f);
        std::vector<double> eig_work(f * f), eig_h(f), u_h(f * f), b_half(f * f), h_half(f * f);
        std::vector<double> m_p(f * f), tmp_f(f * f), s_p_mat(f * f), lam_p(f), q_p(f * f);
        std::vector<double> v_w(f), v_sb(f), bg_p(f), vt(f), vsb_t(f), bg_t(f), b_t(f), b_p(f);
        std::vector<double> cl_psi_k(k_count), direct_beta(k_count*f);
        std::vector<double> bx(use_buckets ? n_buckets * f : n * f), hat_adj(n), dw_eta(n), dw_phi(n);
        std::vector<double> inv_phi_g(k_count);
        std::vector<double> b_sum_mu(n_buckets), b_sum_mw(n_buckets), b_sum_bw(n_buckets), b_sum_usc(n_buckets);
        std::vector<double> b_sum_psi(n_buckets), b_hb(n_buckets), b_hh_phi(n_buckets), b_bw_phi(n_buckets);
        std::vector<double> b_hh_eta(n_buckets), b_bw_eta(n_buckets), grp_mean_psi(k_count);

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t g = 0; g < g_count; ++g) {
            if (!valid_gene[g] || (context && context->cached())) continue;
            scatter_csr_row_perm(indptr, indices, data, g, n, inv_perm_ptr, y_row.data(), seen.data(), touched);
            const double* b_g = beta.data() + g * f;
            const double* phi_g = phi_group.data() + g * k_count;
            const double* phi_raw_g = phi_raw_group.data() + g * k_count;
            const double* off_g = log_offset_ptr + (offset_is_2d ? g * n : 0);
            for (size_t k = 0; k < k_count; ++k) {
                inv_phi_g[k] = (phi_g[k] > 0.0) ? (1.0 / phi_g[k]) : 0.0;
            }
            std::fill(hess.begin(), hess.end(), 0.0);

            double mn_mu = std::numeric_limits<double>::infinity();
            double sm_mu = 0.0;
            if (finite_c && use_lut && use_buckets && sparse_pass4_bucket_kernel(
                    n_buckets, b_x.data(), b_start.data(), b_end.data(), b_grp.data(),
                    f, b_g, phi_g, inv_phi_g.data(), y_row.data(), off_g, sw_hw.data(),
                    c_huber, lut_huber, mu_buf.data(), r_raw_buf.data(), r1m_buf.data(), psi_buf.data(),
                    u_sc.data(), bw.data(), mw.data(),
                    b_sum_mu.data(), b_sum_bw.data(), b_sum_mw.data(), b_sum_usc.data(),
                    hess.data(), within_range[g], sm_mu)) {
            } else {
                for (size_t i = 0; i < n; ++i) {
                    const double* xi = x_ptr + i * f;
                    double eta = off_g[i];
                    for (size_t j = 0; j < f; ++j) eta += b_g[j] * xi[j];
                    if (eta > 40.) within_range[g] = 0;
                    const double mui = std::exp(std::clamp(eta, -20.0, 40.0));
                    mu_buf[i] = mui;
                    sm_mu += mui;
                    const double phii = phi_g[group_inv[i]];
                    const double v_nb = mui + phii * mui * mui;
                    const double sd_nb = std::sqrt(v_nb);

                    const double r_nb = (y_row[i] - mui) / sd_nb;
                    r_raw_buf[i] = r_nb;
                    double psi_adj, m_val, var_psi, r1m_i = 0.0;
                    if (finite_c) {
                        double a_i, m_i, q2_i, r2m_i, m3_i;
                        lut_huber.eval_ext(mui, phii, a_i, m_i, q2_i, r1m_i, r2m_i, m3_i);
                        psi_adj = std::clamp(r_nb, -c_huber, c_huber) - a_i;
                        m_val = std::max(m_i, 1e-8);
                        var_psi = std::max(q2_i - a_i * a_i, 1e-12);
                    } else {
                        psi_adj = r_nb;
                        m_val = 1.0;
                        var_psi = 1.0;
                    }
                    r1m_buf[i] = r1m_i;
                    psi_buf[i] = psi_adj;

                    const double swi = sw_hw[i];
                    u_sc[i] = swi * (mui / sd_nb) * psi_adj;
                    const double bwi = swi * (mui * mui / v_nb) * m_val;
                    bw[i] = bwi;
                    mw[i] = (swi * swi) * (mui * mui / v_nb) * var_psi;

                    for (size_t r = 0; r < f; ++r) {
                        const double bwr = bwi * xi[r];
                        double* h_row = hess.data() + r * f;
                        for (size_t c = r; c < f; ++c) h_row[c] += bwr * xi[c];
                    }
                }
                if (use_buckets) {
                    for (size_t u = 0; u < n_buckets; ++u) {
                        double smu = 0.0, sbw = 0.0, smw = 0.0, susc = 0.0;
                        for (size_t i = b_start[u]; i < b_end[u]; ++i) {
                            smu += mu_buf[i];
                            sbw += bw[i];
                            smw += mw[i];
                            susc += u_sc[i];
                        }
                        b_sum_mu[u] = smu;
                        b_sum_bw[u] = sbw;
                        b_sum_mw[u] = smw;
                        b_sum_usc[u] = susc;
                    }
                }
            }
            mean_mu[g] = sm_mu / static_cast<double>(n);
            for (size_t r = 0; r < f; ++r) {
                for (size_t c = 0; c < r; ++c) hess[r * f + c] = hess[c * f + r];
            }

            invert_spd_with_ridge(hess.data(), f, 1e-8, l, linv, b_inv);
            for (size_t r = 0; r < f; ++r) {
                double sum = 0.0;
                for (size_t c = 0; c < f; ++c) sum += b_inv[r * f + c] * contrast_ptr[c];
                v_g[r] = sum;
            }
            double mvar = 0.0;
            if (use_buckets) {
                for (size_t u = 0; u < n_buckets; ++u) {
                    const double* xu = b_x.data() + u * f;
                    double xvi = 0.0, qform = 0.0;
                    for (size_t r = 0; r < f; ++r) {
                        const double xur = xu[r];
                        xvi += xur * v_g[r];
                        double bxr = 0.0;
                        const double* b_row = b_inv.data() + r * f;
                        for (size_t c = 0; c < f; ++c) bxr += b_row[c] * xu[c];
                        bx[u * f + r] = bxr;
                        qform += xur * bxr;
                    }
                    mvar += b_sum_mw[u] * xvi * xvi;
                    const size_t bs = b_start[u], be = b_end[u];
                    if (!has_clusters) {
                        for (size_t i = bs; i < be; ++i) xv_buf[i] = xvi;
                    }
                    if (qform > 12.0) {
                        for (size_t i = bs; i < be; ++i) {
                            if (y_row[i] == 0.0) mn_mu = std::min(mn_mu, mu_buf[i]);
                        }
                    }
                    sparse_clamp_hat_h_kernel(bw.data(), h_raw_buf.data(), bs, be, qform, 1.0);
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    const double* xi = x_ptr + i * f;
                    double xvi = 0.0;
                    double qform = 0.0;
                    for (size_t r = 0; r < f; ++r) {
                        const double xir = xi[r];
                        xvi += xir * v_g[r];
                        double bxr = 0.0;
                        const double* b_row = b_inv.data() + r * f;
                        for (size_t c = 0; c < f; ++c) bxr += b_row[c] * xi[c];
                        qform += xir * bxr;
                    }
                    xv_buf[i] = xvi;
                    mvar += mw[i] * xvi * xvi;
                    if (y_row[i] == 0.0 && qform > 12.0) mn_mu = std::min(mn_mu, mu_buf[i]);
                    h_raw_buf[i] = std::clamp(bw[i] * qform, 0.0, 1.0);
                }
            }
            if (empty_arm_direction(predictor_basis, y_row.data(), n)) mn_mu = 0.;
            min_mu[g] = mn_mu;
            model_var_raw[g] = std::max(mvar, 1e-18);
            // N1 convergence gate: exclude non-converged fits from CR2, Stefanski-Boos, and score Gram
            // (separated genes detected via min_mu[g] < 1e-3 still enter Firth boundary rescue below).
            if (!converged[g]) {
                cluster_replicated[g] = 0;
                var_sand[g] = 1e12;
                df_eff[g] = 1.0;
                clear_csr_row(y_row.data(), seen.data(), touched);
                continue;
            }
            std::fill(a_tilde.begin(), a_tilde.end(), 0.0);
            if (use_buckets) {
                for (size_t u = 0; u < n_buckets; ++u) {
                    const double* xu = b_x.data() + u * f;
                    const double smu = b_sum_mu[u];
                    for (size_t j = 0; j < f; ++j) {
                        const double sj = smu * xu[j];
                        for (size_t k = j; k < f; ++k) a_tilde[j * f + k] += sj * xu[k];
                    }
                }
                for (size_t j = 0; j < f; ++j) {
                    for (size_t k = 0; k < j; ++k) a_tilde[j * f + k] = a_tilde[k * f + j];
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    const double* xi = x_ptr + i * f;
                    for (size_t j = 0; j < f; ++j) {
                        for (size_t k = 0; k < f; ++k) a_tilde[j*f+k] += mu_buf[i] * xi[j] * xi[k];
                    }
                }
            }
            solve_spd_with_ridge(a_tilde.data(), contrast_ptr, f, 0.0, l, aug_b, v_tilde);
            for (size_t j = 0; j < f; ++j) poisson_var[g] += contrast_ptr[j] * v_tilde[j];
            model_var_raw[g] = std::max(mvar, 1e-18);

            // Full (F+K)x(F+K) block Schur-complement Stefanski-Boos joint M-estimation influence
            // with studentized dispersion residuals consistent with estimate_gene_group_phi!
            bool sb_active = false;
            if (finite_c) {
                a_tilde = hess;
                for (size_t r = 0; r < f; ++r) a_tilde[r * f + r] += 1e-8;
                std::fill(s_k_vec.begin(), s_k_vec.end(), 0.0);

                constexpr double step = 1e-4;
                static const double EXP_POS = std::exp(step);
                static const double EXP_NEG = std::exp(-step);
                constexpr double INV_2STEP = 1.0 / (2.0 * step);
                auto log_weight = [&](double mu, double phi) {
                    double m;
                    if (use_lut) {
                        const double pm = phi * mu;
                        const double inv_den = 1.0 / (1.0 + pm);
                        const double v_nb = mu * (1.0 + pm);
                        const double sd_nb = std::sqrt(v_nb);
                        const double inv_phi_l = (phi > 0.0) ? (1.0 / phi) : 0.0;
                        m = lut_huber.eval_m_precomp(mu, phi, inv_phi_l, pm, inv_den, v_nb, sd_nb, 1.0 / sd_nb);
                    } else {
                        double a, q2;
                        lut_huber.eval(mu, phi, a, m, q2);
                    }
                    return std::log(mu * std::max(m, 1e-8) / (1.0 + mu*phi));
                };
                auto dispersion_q2 = [&](double mu, double phi, double cutoff) {
                    double a, m, q2;
                    if (cutoff == C_DISP) lut_disp.eval(mu, phi, a, m, q2);
                    else nb_huber_moments_scalar(mu, phi, cutoff, a, m, q2, use_lut);
                    return q2;
                };
                if (use_lut && use_buckets && sparse_pass4_sb_dw_bucket_kernel(
                        n_buckets, b_start.data(), b_end.data(), b_grp.data(),
                        phi_g, inv_phi_g.data(), c_huber, lut_huber, mu_buf.data(),
                        dw_eta.data(), dw_phi.data(), EXP_POS, EXP_NEG, INV_2STEP)) {
                } else {
                    for (size_t i = 0; i < n; ++i) {
                        const double m = mu_buf[i], p = phi_g[group_inv[i]];
                        dw_eta[i] = (log_weight(m * EXP_POS, p) - log_weight(m * EXP_NEG, p)) * INV_2STEP;
                        dw_phi[i] = (log_weight(m, p * EXP_POS) - log_weight(m, p * EXP_NEG)) / (2 * step * p);
                        if (!use_buckets) {
                            for (size_t r = 0; r < f; ++r) {
                                double val = 0.0;
                                for (size_t j = 0; j < f; ++j) val += b_inv[r*f+j] * x_ptr[i*f+j];
                                bx[i*f+r] = val;
                            }
                        }
                    }
                }
                std::vector<size_t> active_groups;
                for (size_t k = 0; k < k_count; ++k) {
                    const auto& idxs = group_members[k];
                    const size_t nk = idxs.size();
                    double* abp_k = a_bp_all.data() + k * f;
                    std::fill(abp_k, abp_k + f, 0.0);
                    if (nk < 2) continue;

                    std::fill(a_pb_k.begin(), a_pb_k.end(), 0.0);
                    const bool has_w_k = (obs_weights_ptr != nullptr && grp_has_w[k] != 0);
                    const double n_eff_k = has_w_k ? grp_n_eff[k] : static_cast<double>(nk);
                    const double pk = phi_g[k];
                    const double dp = std::max(1e-3 * pk, 1e-5);
                    const double p_hi = pk + dp;
                    const double p_lo = std::max(pk - dp, 1e-6);
                    const double inv_d2 = 1.0 / (p_hi - p_lo);
                    const double w_emp = n_eff_k / (n_eff_k + 20.0);
                    const double w_nb = 1.0 - w_emp;

                    double sum_hpp_nb = 0.0;
                    double sum_hpp_emp = 0.0;
                    double sum_psi_phi = 0.0;
                    const double inv_nk = 1.0 / static_cast<double>(nk);

                    if (use_lut && use_buckets && sparse_pass4_sb_grp_bucket_kernel(
                            grp_buckets[k], b_start, b_end, b_x.data(), f, b_g, y_row.data(), off_g,
                            c_huber, C_DISP, lut_huber, lut_disp, pk, p_hi, p_lo, inv_d2, w_nb, w_emp,
                            inv_nk, EXP_POS, EXP_NEG, INV_2STEP,
                            mu_buf.data(), r_raw_buf.data(), r1m_buf.data(), psi_buf.data(),
                            sw_hw.data(), h_raw_buf.data(), hat_adj.data(), psi_phi_buf.data(),
                            b_sum_psi.data(), abp_k, a_pb_k.data(),
                            sum_hpp_nb, sum_hpp_emp, sum_psi_phi)) {
                    } else {
                        for (size_t i : idxs) {
                            const double mui = mu_buf[i];
                            const double* xi = x_ptr + i * f;
                            const double denom_p = 1.0 + pk * mui;
                            const double vk = mui * denom_p;
                            const double sdk = std::sqrt(vk);
                            const double r_raw = r_raw_buf[i];
                            const double sf_i = 1.0 / std::sqrt(std::max(1.0 - std::min(h_raw_buf[i], 0.75), 0.25));
                            const double r_disp = sf_i * r_raw;

                            double a_hi, m_tmp, q2_tmp, a_lo;
                            lut_huber.eval(mui, p_hi, a_hi, m_tmp, q2_tmp);
                            lut_huber.eval(mui, p_lo, a_lo, m_tmp, q2_tmp);
                            const double da_dphi = (a_hi - a_lo) * inv_d2;
                            const double in_b = (std::abs(r_raw) <= c_huber) ? 1.0 : 0.0;
                            const double r1_blend = w_nb * r1m_buf[i] + w_emp * (in_b * r_raw + psi_buf[i]);
                            const double abp_sc = sw_hw[i] * (mui / sdk) *
                                                  ((mui / (2.0 * denom_p)) * r1_blend + da_dphi);
                            for (size_t r = 0; r < f; ++r) abp_k[r] += abp_sc * xi[r];

                            const double ci = disp_c_eff(mui, C_DISP);
                            const double q2_d = dispersion_q2(mui, pk, ci);
                            const double dq2_dphi = (dispersion_q2(mui, p_hi, ci) -
                                                     dispersion_q2(mui, p_lo, ci)) * inv_d2;
                            double a_d, m_d, cut_q2, r1m_d, r2m_d, m3_d;
                            nb_huber_moments_ext_scalar(mui, pk, ci/sf_i, a_d, m_d, cut_q2, r1m_d, r2m_d, m3_d, use_lut);
                            r2m_d *= sf_i*sf_i;
                            const double in_d = (std::abs(r_disp) <= ci) ? 1.0 : 0.0;
                            const double r2_obs = in_d * r_disp * r_disp;

                            const double mu_hi = mui * EXP_POS, mu_lo = mui * EXP_NEG;
                            const double c_hi = disp_c_eff(mu_hi, C_DISP), c_lo = disp_c_eff(mu_lo, C_DISP);
                            const double dq_eta = (dispersion_q2(mu_hi, pk, c_hi) -
                                                   dispersion_q2(mu_lo, pk, c_lo)) * INV_2STEP;
                            const double dc_eta = (c_hi - c_lo) * INV_2STEP;
                            const double fac = (1.0 + 2.0*pk*mui) / denom_p;
                            const double p_out = std::clamp((cut_q2*sf_i*sf_i - r2m_d)/(ci*ci), 0.0, 1.0);
                            const double apb_nb = 2*mui/sdk*sf_i*sf_i*r1m_d + fac*r2m_d + dq_eta - 2*ci*dc_eta*p_out;
                            const double apb_emp = 2*mui/sdk*sf_i*in_d*r_disp + fac*r2_obs + dq_eta - 2*ci*dc_eta*(1-in_d);
                            const double apb_i = w_nb*apb_nb + w_emp*apb_emp;

                            const double rk_d = std::clamp(r_disp, -ci, ci);
                            const double pp_i = rk_d * rk_d - q2_d;
                            psi_phi_buf[i] = pp_i;
                            if (has_w_k) {
                                const double w_i = cell_wk_norm[i];
                                sum_hpp_nb += w_i * ((mui / denom_p) * r2m_d + dq2_dphi);
                                sum_hpp_emp += w_i * ((mui / denom_p) * r2_obs + dq2_dphi);
                                hat_adj[i] = h_raw_buf[i] < 0.75 ? (r2_obs / (1.0 - h_raw_buf[i])) * w_i : 0.0;
                                const double w_apb = w_i * apb_i;
                                for (size_t r = 0; r < f; ++r) a_pb_k[r] += w_apb * xi[r];
                                sum_psi_phi += w_i * pp_i;
                            } else {
                                sum_hpp_nb += (mui / denom_p) * r2m_d + dq2_dphi;
                                sum_hpp_emp += (mui / denom_p) * r2_obs + dq2_dphi;
                                hat_adj[i] = h_raw_buf[i] < 0.75 ? r2_obs / ((1-h_raw_buf[i])*nk) : 0.0;
                                for (size_t r = 0; r < f; ++r) a_pb_k[r] += apb_i * xi[r];
                                sum_psi_phi += pp_i;
                            }
                        }
                        if (use_buckets) {
                            for (size_t u : grp_buckets[k]) {
                                double s = 0.0;
                                for (size_t i = b_start[u]; i < b_end[u]; ++i) s += psi_phi_buf[i];
                                b_sum_psi[u] = s;
                            }
                        }
                    }
                    const double h_pp_nb = has_w_k ? sum_hpp_nb : (sum_hpp_nb * inv_nk);
                    const double h_pp_blend = has_w_k
                        ? (w_nb * sum_hpp_nb + w_emp * sum_hpp_emp)
                        : ((w_nb * sum_hpp_nb + w_emp * sum_hpp_emp) * inv_nk);
                    const double h_pp = (h_pp_nb > 1e-4) ? std::max(h_pp_blend, 0.20 * h_pp_nb) : 0.0;
                    const double mean_psi = has_w_k ? sum_psi_phi : (sum_psi_phi * inv_nk);
                    grp_mean_psi[k] = mean_psi;
                    if (!use_buckets || !has_clusters) {
                        for (size_t i : idxs) psi_phi_buf[i] -= mean_psi;
                    }
                    if (!has_w_k) {
                        for (size_t r = 0; r < f; ++r) a_pb_k[r] *= inv_nk;
                    }

                    const double w_prior = (n_eff_k < 100.0 && PRIOR_DF > 0.0)
                        ? (PRIOR_DF / (PRIOR_DF + std::max(n_eff_k - 1.0, 1.0)))
                        : 0.0;
                    const bool bnd_ok = (phi_raw_g[k] > 1e-4) && (phi_raw_g[k] < 20.0) &&
                                        (h_pp_nb > 1e-3) && (h_pp > 1e-6);
                    const double jac = (1 - w_prior) * (pk / std::max(phi_raw_g[k], 1e-4));
                    s_k_vec[k] = bnd_ok ? jac/h_pp : 0.0;
                    if (s_k_vec[k] > 0.0) active_groups.push_back(k);
                    std::copy(a_pb_k.begin(), a_pb_k.end(), direct_beta.begin() + k*f);
                }
                // Chain the whole leverage Jacobian through the moderated dispersions.
                // d h_i/d log w_j = delta_ij h_i - w_i w_j (x_i' B x_j)^2.
                const size_t na = active_groups.size();
                std::vector<double> system(na*na, 0.0);
                std::vector<size_t> active_column(k_count, na);
                for (size_t q = 0; q < na; ++q) active_column[active_groups[q]] = q;
                if (na > 0 && use_buckets) {
                    for (size_t u = 0; u < n_buckets; ++u) {
                        double hb = 0.0, hhp = 0.0, bwp = 0.0, hhe = 0.0, bwe = 0.0;
                        const size_t bs = b_start[u], be = b_end[u];
                        for (size_t i = bs; i < be; ++i) {
                            const double ha = hat_adj[i];
                            const double bwi = bw[i];
                            const double hh = ha * h_raw_buf[i];
                            const double dp_i = dw_phi[i];
                            const double de_i = dw_eta[i];
                            hb += ha * bwi;
                            hhp += hh * dp_i;
                            bwp += bwi * dp_i;
                            hhe += hh * de_i;
                            bwe += bwi * de_i;
                        }
                        b_hb[u] = hb;
                        b_hh_phi[u] = hhp;
                        b_bw_phi[u] = bwp;
                        b_hh_eta[u] = hhe;
                        b_bw_eta[u] = bwe;
                    }
                    for (size_t q = 0; q < na; ++q) {
                        const size_t k = active_groups[q];
                        std::fill(g_sum.begin(), g_sum.end(), 0.0);
                        for (size_t u : grp_buckets[k]) {
                            const double hbu = b_hb[u];
                            const double* bxu = bx.data() + u * f;
                            for (size_t r = 0; r < f; ++r) {
                                const double hr = hbu * bxu[r];
                                for (size_t j = r; j < f; ++j) g_sum[r * f + j] += hr * bxu[j];
                            }
                        }
                        for (size_t r = 0; r < f; ++r) {
                            for (size_t j = 0; j < r; ++j) g_sum[r * f + j] = g_sum[j * f + r];
                        }
                        system[q * na + q] = 1.0;
                        for (size_t u = 0; u < n_buckets; ++u) {
                            const double* xu = b_x.data() + u * f;
                            double quadratic = 0.0;
                            for (size_t r = 0; r < f; ++r) {
                                const double xur = xu[r];
                                quadratic += g_sum[r * f + r] * xur * xur;
                                double off = 0.0;
                                for (size_t j = r + 1; j < f; ++j) off += g_sum[r * f + j] * xu[j];
                                quadratic += 2.0 * xur * off;
                            }
                            const bool in_k = (b_grp[u] == k);
                            const size_t col = active_column[b_grp[u]];
                            if (col < na) {
                                const double g_phi = (in_k ? b_hh_phi[u] : 0.0) - b_bw_phi[u] * quadratic;
                                system[col * na + q] -= s_k_vec[k] * g_phi;
                            }
                            const double g_eta = (in_k ? b_hh_eta[u] : 0.0) - b_bw_eta[u] * quadratic;
                            for (size_t j = 0; j < f; ++j) direct_beta[k * f + j] -= g_eta * xu[j];
                        }
                    }
                } else {
                    for (size_t q = 0; q < na; ++q) {
                        const size_t k = active_groups[q];
                        std::fill(g_sum.begin(), g_sum.end(), 0.0);
                        for (size_t i : group_members[k]) {
                            const double hbw = hat_adj[i] * bw[i];
                            const double* bxi = bx.data() + i * f;
                            for (size_t r = 0; r < f; ++r) {
                                const double hr = hbw * bxi[r];
                                for (size_t j = r; j < f; ++j) g_sum[r * f + j] += hr * bxi[j];
                            }
                        }
                        for (size_t r = 0; r < f; ++r) {
                            for (size_t j = 0; j < r; ++j) g_sum[r * f + j] = g_sum[j * f + r];
                        }
                        system[q*na+q] = 1.0;
                        for (size_t i = 0; i < n; ++i) {
                            const double* xi = x_ptr + i*f;
                            double quadratic = 0.0;
                            for (size_t r = 0; r < f; ++r) {
                                const double xir = xi[r];
                                quadratic += g_sum[r * f + r] * xir * xir;
                                double off = 0.0;
                                for (size_t j = r + 1; j < f; ++j) off += g_sum[r * f + j] * xi[j];
                                quadratic += 2.0 * xir * off;
                            }
                            const double grad = (group_inv[i] == k ? hat_adj[i]*h_raw_buf[i] : 0.0) - bw[i]*quadratic;
                            const size_t col = active_column[group_inv[i]];
                            if (col < na) system[col*na+q] -= s_k_vec[k]*grad*dw_phi[i];
                            for (size_t j = 0; j < f; ++j) direct_beta[k*f+j] -= grad*dw_eta[i]*xi[j];
                        }
                    }
                }
                if (na) {
                    std::vector<double> rhs(na), sol(na), work(na*na), work_b(na);
                    for (size_t j = 0; j < f; ++j) {
                        for (size_t q = 0; q < na; ++q) rhs[q] = a_bp_all[active_groups[q]*f+j];
                        if (!solve_linear_pp(system.data(), rhs.data(), na, work, work_b, sol)) {
                            std::fill(s_k_vec.begin(), s_k_vec.end(), 0.0);
                            break;
                        }
                        for (size_t q = 0; q < na; ++q) a_bp_all[active_groups[q]*f+j] = sol[q];
                    }
                    for (size_t k : active_groups) {
                        for (size_t j = 0; j < f; ++j) {
                            for (size_t r = 0; r < f; ++r) a_tilde[j*f+r] -= s_k_vec[k]*a_bp_all[k*f+j]*direct_beta[k*f+r];
                        }
                    }
                }

                for (size_t r = 0; r < f; ++r) {
                    for (size_t c = 0; c < f; ++c) a_tilde_t[r * f + c] = a_tilde[c * f + r];
                }
                bool solved = solve_linear_pp(a_tilde_t.data(), contrast_ptr, f, aug_m, aug_b, v_tilde);
                if (solved) {
                    double nv_g = 0.0, nv_t = 0.0;
                    for (size_t r = 0; r < f; ++r) {
                        nv_g += v_g[r] * v_g[r];
                        nv_t += v_tilde[r] * v_tilde[r];
                    }
                    if (nv_t > 100.0 * std::max(nv_g, 1e-24)) solved = false;
                }
                if (solved) {
                    sb_active = true;
                    if (!has_clusters) {
                        for (size_t i = 0; i < n; ++i) {
                            const double* xi = x_ptr + i * f;
                            double xvt = 0.0;
                            for (size_t r = 0; r < f; ++r) xvt += xi[r] * v_tilde[r];
                            u_joint[i] = u_sc[i] * xvt;
                        }
                        for (size_t k = 0; k < k_count; ++k) {
                            const double s_k = s_k_vec[k];
                            if (s_k <= 0.0) continue;
                            const auto& idxs = group_members[k];
                            const double* abp_k = a_bp_all.data() + k * f;
                            double v_dot_abp = 0.0;
                            for (size_t r = 0; r < f; ++r) v_dot_abp += v_tilde[r] * abp_k[r];
                            if (obs_weights_ptr && grp_has_w[k]) {
                                const double coef = -s_k * v_dot_abp;
                                for (size_t i : idxs) u_joint[i] += (coef * cell_wk_norm[i]) * psi_phi_buf[i];
                            } else {
                                const double coef = (-s_k * v_dot_abp) / static_cast<double>(idxs.size());
                                for (size_t i : idxs) u_joint[i] += coef * psi_phi_buf[i];
                            }
                        }
                    }
                } else if (!has_clusters) {
                    for (size_t i = 0; i < n; ++i) u_joint[i] = u_sc[i] * xv_buf[i];
                }
            } else if (!has_clusters) {
                for (size_t i = 0; i < n; ++i) u_joint[i] = u_sc[i] * xv_buf[i];
            }

            if (!has_clusters) {
                // Exact unbiased HC2 (= m_p = 1 special case of Bell-McCaffrey CR2)
                double sum_z2 = 0.0, tr_k = 0.0, diag_corr = 0.0, m_lev_hc2 = 0.0;
                std::fill(g_sum.begin(), g_sum.end(), 0.0);
                for (size_t i = 0; i < n; ++i) {
                    const double* xi = x_ptr + i * f;
                    const double xvi = xv_buf[i];
                    const double h_raw = h_raw_buf[i];
                    if (h_raw > m_lev_hc2) m_lev_hc2 = h_raw;
                    const double denom_sq = std::max(1.0 - h_raw, 1e-6);
                    const double denom = std::sqrt(denom_sq);
                    const double z_i = u_joint[i] / denom;
                    if (need_gram) {
                        const size_t orig_i = use_buckets ? static_cast<size_t>(perm[i]) : i;
                        const size_t gram_col = hc2_gram_idx.empty() ? orig_i : hc2_gram_idx[orig_i];
                        s_p_vec[gram_col] = z_i;
                    }
                    sum_z2 += z_i * z_i;

                    const double d_i = bw[i] * xvi * xvi;
                    if (d_i > 1e-30) {
                        const double a_i_sq = 1.0 / denom_sq;
                        const double k_ii = a_i_sq * d_i * std::max(1.0 - h_raw, 0.0);
                        tr_k += k_ii;
                        const double gBg = d_i * h_raw;
                        diag_corr += k_ii * k_ii - (a_i_sq * a_i_sq) * (gBg * gBg);
                        const double gw = a_i_sq * bw[i] * d_i;
                        for (size_t r = 0; r < f; ++r) {
                            const double gwr = gw * xi[r];
                            double* gs_row = g_sum.data() + r * f;
                            for (size_t c = r; c < f; ++c) gs_row[c] += gwr * xi[c];
                        }
                    }
                }
                for (size_t r = 0; r < f; ++r) {
                    for (size_t c = 0; c < r; ++c) g_sum[r * f + c] = g_sum[c * f + r];
                }
                for (size_t r = 0; r < f; ++r) {
                    for (size_t c = 0; c < f; ++c) {
                        double s = 0.0;
                        const double* b_row = b_inv.data() + r * f;
                        for (size_t m = 0; m < f; ++m) s += b_row[m] * g_sum[m * f + c];
                        bg_mat[r * f + c] = s;
                    }
                }
                double tr_bg2 = 0.0;
                for (size_t r = 0; r < f; ++r) {
                    for (size_t c = 0; c < f; ++c) tr_bg2 += bg_mat[r * f + c] * bg_mat[c * f + r];
                }
                const double tr_k2 = std::max(diag_corr + tr_bg2, 1e-30);
                var_sand[g] = std::max(sum_z2, 1e-6 * model_var_raw[g]);
                const double df_raw = (tr_k > 1e-30) ? ((tr_k * tr_k) / tr_k2) : 1.0;
                symmetric_eigh(hess.data(), f, eig_work, eig_h, u_h);
                const double cutoff = 1e-12 * *std::max_element(eig_h.begin(), eig_h.end());
                size_t rank = 0;
                double null_energy = 0.0, norm2 = 0.0;
                for (size_t j = 0; j < f; ++j) {
                    norm2 += contrast_ptr[j]*contrast_ptr[j];
                    if (eig_h[j] > cutoff) {
                        ++rank;
                    } else {
                        double proj = 0.0;
                        for (size_t r = 0; r < f; ++r) proj += contrast_ptr[r]*u_h[r*f+j];
                        null_energy += proj*proj;
                    }
                }
                double info = 0.0, unit_info = 0.0, high_info = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    const double d = bw[i] * xv_buf[i] * xv_buf[i];
                    info += d;
                    if (h_raw_buf[i] >= 1.0 - 1e-6) unit_info = std::max(unit_info, d);
                    if (h_raw_buf[i] > 0.99) high_info = std::max(high_info, d);
                }
                cluster_replicated[g] = df_raw >= 1.0 - 1e-5 && rank < n && null_energy <= 1e-16*norm2
                                        && unit_info <= 1e-8*info && high_info <= 0.5*info;
                df_eff[g] = std::clamp(df_raw, 1.0, std::max(1.0, static_cast<double>(n) - rank_x));
                if (out_max_cl_lev) max_cl_lev[g] = std::clamp(m_lev_hc2, 0.0, 1.0);
            } else {
                // Exact O(P F^2 + F^3) Full-Matrix Bell-McCaffrey CR2 + Pustejovsky-Tipton df_BM
                // + Exact Contrast-Specific Independent-Donor Replication Guard!
                symmetric_eigh(hess.data(), f, eig_work, eig_h, u_h);
                double d_max = 0.0;
                for (size_t j = 0; j < f; ++j) d_max = std::max(d_max, eig_h[j]);
                bool replicated = (d_max > 1e-30) && std::isfinite(d_max);
                const double tol_rank = 1e-12 * d_max;
                if (replicated) {
                    double c_norm2 = 0.0, c_null2 = 0.0;
                    for (size_t r = 0; r < f; ++r) c_norm2 += contrast_ptr[r] * contrast_ptr[r];
                    for (size_t j = 0; j < f; ++j) {
                        if (eig_h[j] <= tol_rank) {
                            double proj = 0.0;
                            for (size_t r = 0; r < f; ++r) proj += u_h[r * f + j] * contrast_ptr[r];
                            c_null2 += proj * proj;
                        }
                    }
                    if (c_null2 > 1e-16 * std::max(c_norm2, 1e-30)) replicated = false;
                }

                double v_norm2 = 0.0;
                if (replicated) {
                    std::fill(b_half.begin(), b_half.end(), 0.0);
                    std::fill(h_half.begin(), h_half.end(), 0.0);
                    for (size_t j = 0; j < f; ++j) {
                        if (eig_h[j] <= tol_rank) continue;
                        const double sq = std::sqrt(eig_h[j]);
                        const double inv_sq = 1.0 / sq;
                        for (size_t r = 0; r < f; ++r) {
                            const double urj = u_h[r * f + j];
                            for (size_t c = r; c < f; ++c) {
                                const double ucj = u_h[c * f + j];
                                b_half[r * f + c] += inv_sq * urj * ucj;
                                h_half[r * f + c] += sq * urj * ucj;
                            }
                        }
                    }
                    for (size_t r = 0; r < f; ++r) {
                        for (size_t c = 0; c < r; ++c) {
                            b_half[r * f + c] = b_half[c * f + r];
                            h_half[r * f + c] = h_half[c * f + r];
                        }
                    }
                    for (size_t r = 0; r < f; ++r) {
                        double vw_r = 0.0, vsb_r = 0.0;
                        const double* bh_row = b_half.data() + r * f;
                        const double* hh_row = h_half.data() + r * f;
                        for (size_t c = 0; c < f; ++c) {
                            vw_r += bh_row[c] * contrast_ptr[c];
                            if (sb_active) vsb_r += hh_row[c] * v_tilde[c];
                        }
                        v_w[r] = vw_r;
                        v_sb[r] = sb_active ? vsb_r : vw_r;
                        v_norm2 += vw_r * vw_r;
                    }
                    if (!(v_norm2 > 1e-30)) replicated = false;
                }

                double sum_z2 = 0.0, tr_k = 0.0, sum_ab2 = 0.0, sum_ab_b2 = 0.0, m_lev_cr2 = 0.0;
                size_t n_active_cl = 0;
                std::fill(g_sum.begin(), g_sum.end(), 0.0);

                if (replicated) {
                    for (size_t p_idx = 0; p_idx < p_clusters; ++p_idx) {
                        const auto& members = cluster_members[p_idx];
                        std::fill(m_p.begin(), m_p.end(), 0.0);
                        std::fill(g_p.begin(), g_p.end(), 0.0);
                        if (sb_active) std::fill(cl_psi_k.begin(), cl_psi_k.end(), 0.0);
                        bool has_w = false;
                        if (use_buckets) {
                            for (size_t u : cl_buckets[p_idx]) {
                                const double* xu = b_x.data() + u * f;
                                const double bwu = b_sum_bw[u];
                                const double uscu = b_sum_usc[u];
                                if (bwu > 0.0) {
                                    has_w = true;
                                    for (size_t r = 0; r < f; ++r) {
                                        const double bwr = bwu * xu[r];
                                        double* mr = m_p.data() + r * f;
                                        for (size_t c = r; c < f; ++c) mr[c] += bwr * xu[c];
                                    }
                                }
                                for (size_t r = 0; r < f; ++r) g_p[r] += uscu * xu[r];
                                if (sb_active) {
                                    const size_t gk = b_grp[u];
                                    if (s_k_vec[gk] > 0.0) {
                                        const double cnt_u = static_cast<double>(b_end[u] - b_start[u]);
                                        cl_psi_k[gk] += b_sum_psi[u] - cnt_u * grp_mean_psi[gk];
                                    }
                                }
                            }
                        } else {
                            for (size_t i : members) {
                                const double* xi = x_ptr + i * f;
                                const double bwi = bw[i];
                                const double usi = u_sc[i];
                                if (bwi > 0.0) {
                                    has_w = true;
                                    for (size_t r = 0; r < f; ++r) {
                                        const double bwr = bwi * xi[r];
                                        double* mr = m_p.data() + r * f;
                                        for (size_t c = r; c < f; ++c) mr[c] += bwr * xi[c];
                                    }
                                }
                                for (size_t r = 0; r < f; ++r) g_p[r] += usi * xi[r];
                                if (sb_active) {
                                    const size_t gk = group_inv[i];
                                    if (s_k_vec[gk] > 0.0) {
                                        cl_psi_k[gk] += (obs_weights_ptr && grp_has_w[gk])
                                            ? (cell_wk_norm[i] * psi_phi_buf[i])
                                            : psi_phi_buf[i];
                                    }
                                }
                            }
                        }
                        if (sb_active) {
                            for (size_t k = 0; k < k_count; ++k) {
                                if (s_k_vec[k] > 0.0 && cl_psi_k[k] != 0.0) {
                                    const double fac = (obs_weights_ptr && grp_has_w[k])
                                        ? (-s_k_vec[k] * cl_psi_k[k])
                                        : (-(s_k_vec[k] / static_cast<double>(group_members[k].size())) * cl_psi_k[k]);
                                    const double* abp_k = a_bp_all.data() + k * f;
                                    for (size_t r = 0; r < f; ++r) g_p[r] += fac * abp_k[r];
                                }
                            }
                        }
                        for (size_t r = 0; r < f; ++r) {
                            double s = 0.0;
                            const double* bh_row = b_half.data() + r * f;
                            for (size_t c = 0; c < f; ++c) s += bh_row[c] * g_p[c];
                            bg_p[r] = s;
                        }
                        if (!has_w) {
                            double s_p = 0.0;
                            for (size_t r = 0; r < f; ++r) s_p += v_sb[r] * bg_p[r];
                            if (need_gram) s_p_vec[p_idx] = s_p;
                            sum_z2 += s_p * s_p;
                            continue;
                        }
                        for (size_t r = 0; r < f; ++r) {
                            for (size_t c = 0; c < r; ++c) m_p[r * f + c] = m_p[c * f + r];
                        }
                        for (size_t r = 0; r < f; ++r) {
                            const double* mr = m_p.data() + r * f;
                            for (size_t c = 0; c < f; ++c) {
                                double s = 0.0;
                                for (size_t m = 0; m < f; ++m) s += mr[m] * b_half[m * f + c];
                                tmp_f[r * f + c] = s;
                            }
                        }
                        for (size_t r = 0; r < f; ++r) {
                            const double* bhr = b_half.data() + r * f;
                            for (size_t c = r; c < f; ++c) {
                                double s = 0.0;
                                for (size_t m = 0; m < f; ++m) s += bhr[m] * tmp_f[m * f + c];
                                s_p_mat[r * f + c] = s;
                                s_p_mat[c * f + r] = s;
                            }
                        }
                        symmetric_eigh(s_p_mat.data(), f, eig_work, lam_p, q_p);

                        double proj_unit_sq = 0.0;
                        double cl_info = 0.0;
                        double eig_c_p = 0.0;
                        for (size_t j = 0; j < f; ++j) {
                            double vtj = 0.0, vsbj = 0.0, bgj = 0.0;
                            for (size_t r = 0; r < f; ++r) {
                                const double qrj = q_p[r * f + j];
                                vtj += qrj * v_w[r];
                                vsbj += qrj * v_sb[r];
                                bgj += qrj * bg_p[r];
                            }
                            vt[j] = vtj;
                            vsb_t[j] = vsbj;
                            bg_t[j] = bgj;
                            if (lam_p[j] >= 1.0 - 1e-6) proj_unit_sq += vtj * vtj;
                            if (lam_p[j] > 0.0) {
                                cl_info += lam_p[j] * vtj * vtj;
                                if (vtj * vtj > 1e-8 * v_norm2 && lam_p[j] > eig_c_p) eig_c_p = lam_p[j];
                            }
                        }
                        if (eig_c_p > m_lev_cr2) m_lev_cr2 = eig_c_p;
                        if (proj_unit_sq > 1e-8 * v_norm2) {
                            replicated = false;
                            break;
                        }
                        if (p_clusters == n && cl_info > 0.5*v_norm2 &&
                            *std::max_element(lam_p.begin(), lam_p.end()) > 0.99) {
                            replicated = false;
                            break;
                        }
                        if (obs_weights_ptr && eig_c_p > 0.99 && cl_info > 0.5 * v_norm2) {
                            replicated = false;
                            break;
                        }
                        if (cl_info > 1e-30 * v_norm2) ++n_active_cl;

                        double s_p = 0.0, ab = 0.0, b2 = 0.0;
                        for (size_t j = 0; j < f; ++j) {
                            const bool is_unit = (lam_p[j] >= 1.0 - 1e-6);
                            const double lj = std::clamp(lam_p[j], 0.0, 1.0 - 1e-12);
                            const double inv_s = is_unit ? 0.0 : (1.0 / std::sqrt(1.0 - lj));
                            const double d_sb = is_unit ? (sb_active ? 1.0 : 0.0) : inv_s;
                            s_p += d_sb * vsb_t[j] * bg_t[j];
                            const double aj = inv_s * vt[j];
                            const double bj = lj * aj;
                            b_t[j] = bj;
                            ab += aj * bj;
                            b2 += bj * bj;
                        }
                        if (need_gram) s_p_vec[p_idx] = s_p;
                        sum_z2 += s_p * s_p;
                        tr_k += ab - b2;
                        sum_ab2 += ab * ab;
                        sum_ab_b2 += ab * b2;

                        for (size_t r = 0; r < f; ++r) {
                            double s = 0.0;
                            const double* qr = q_p.data() + r * f;
                            for (size_t j = 0; j < f; ++j) s += qr[j] * b_t[j];
                            b_p[r] = s;
                        }
                        for (size_t r = 0; r < f; ++r) {
                            const double bpr = b_p[r];
                            double* gs_row = g_sum.data() + r * f;
                            for (size_t c = r; c < f; ++c) gs_row[c] += bpr * b_p[c];
                        }
                    }
                }

                double df_raw = 0.0;
                if (replicated) {
                    double g_frob2 = 0.0;
                    for (size_t r = 0; r < f; ++r) {
                        const double diag = g_sum[r * f + r];
                        g_frob2 += diag * diag;
                        for (size_t c = r + 1; c < f; ++c) {
                            const double off = g_sum[r * f + c];
                            g_frob2 += 2.0 * off * off;
                        }
                    }
                    const double tr_k2 = std::max(sum_ab2 - 2.0 * sum_ab_b2 + g_frob2, 0.0);
                    df_raw = (tr_k > 1e-30 && tr_k2 > 1e-30) ? ((tr_k * tr_k) / tr_k2) : 0.0;
                    replicated = (n_active_cl >= 2) && (df_raw >= 1.0 - 1e-5);
                }

                if (!replicated) {
                    cluster_replicated[g] = 0;
                    var_sand[g] = 1e12;
                    df_eff[g] = 1.0;
                    if (out_max_cl_lev) max_cl_lev[g] = 0.0;
                } else {
                    var_sand[g] = std::max(sum_z2, 1e-6 * model_var_raw[g]);
                    const double pf = static_cast<double>(p_clusters);
                    const double max_df = std::max(pf - 1.0, 1.0);
                    df_eff[g] = std::clamp(df_raw, 1.0, max_df);
                    if (out_max_cl_lev) max_cl_lev[g] = std::clamp(m_lev_cr2, 0.0, 1.0);
                }
            }
            if (need_gram && (!context || context->owns(g)) && within_range[g] && converged[g] && cluster_replicated[g] && !(min_mu[g] < 1e-3) && p_gram >= 2) {
                double s_mean = 0.0;
                bool all_fin = true;
                for (size_t p = 0; p < p_gram; ++p) {
                    if (!std::isfinite(s_p_vec[p])) {
                        all_fin = false;
                        break;
                    }
                    s_mean += s_p_vec[p];
                }
                if (all_fin) {
                    s_mean /= static_cast<double>(p_gram);
                    double nrm2 = 0.0;
                    for (size_t p = 0; p < p_gram; ++p) {
                        const double d = s_p_vec[p] - s_mean;
                        s_p_vec[p] = d;
                        nrm2 += d * d;
                    }
                    const double ref_v = std::max(var_sand[g], model_var_raw[g]);
                    if (std::isfinite(nrm2) && nrm2 > 0.0 && nrm2 > 1e-24 * ref_v) {
                        const double inv_nrm = 1.0 / std::sqrt(nrm2);
                        for (size_t p = 0; p < p_gram; ++p) s_p_vec[p] *= inv_nrm;
                        if (use_tls_gram) {
                            for (size_t r = 0; r < p_gram; ++r) {
                                const double zr = s_p_vec[r];
                                double* grow = gram_tls_ptr + r * p_gram;
                                for (size_t c = r; c < p_gram; ++c) grow[c] += zr * s_p_vec[c];
                            }
                        } else if (out_score_gram) {
                            std::copy_n(s_p_vec.data(), p_gram, z_batch.data() + z_batch_cnt * p_gram);
                            ++z_batch_cnt;
                            if (z_batch_cnt == Z_BATCH_CAP) flush_z_batch();
                        }
                        ++n_gram_tls;
                    }
                }
            }
            clear_csr_row(y_row.data(), seen.data(), touched);
        }
        if (need_gram) {
            if (!use_tls_gram && out_score_gram) flush_z_batch();
            n_gram_per_tid[tid] = n_gram_tls;
        }
    }
    if (need_gram) {
        for (size_t tid = 0; tid < static_cast<size_t>(eff_threads); ++tid) {
            n_gram_chunk += n_gram_per_tid[tid];
            if (use_tls_gram_all && !gram_per_tid[tid].empty()) {
                const double* src_base = gram_per_tid[tid].data();
                for (size_t r = 0; r < p_gram; ++r) {
                    const double* src = src_base + r * p_gram;
                    double* dst = gram_chunk.data() + r * p_gram;
                    for (size_t c = r; c < p_gram; ++c) dst[c] += src[c];
                }
            }
        }
    }

    // Flag boundary-separated genes BEFORE Pass 5 so separated genes NEVER poison Smyth EB!
    const double inv_ln2 = 1.0 / LN_2;
    if (!has_clusters) {
        cluster_members.resize(n);
        for (size_t i = 0; i < n; ++i) cluster_members[i].push_back(i);
    }
    bool design_rep = orthogonal.estimable && check_design_cluster_replicated(x_ptr, contrast_ptr, cluster_members, n, f);
    if (obs_weights_ptr && has_clusters && design_rep) {
        design_rep = design_rep && check_cluster_design_leverage(
            x_ptr, contrast_ptr, cluster_members, obs_weights_ptr, n, f);
    }
    const std::vector<double>& xtx_inv_design = obs_weights_ptr ? xtx_inv_unw : xtx_inv;
    std::vector<double> design_load(n);
    double mass[2]{}, energy[2]{}, max_leverage_energy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double* xi = x_ptr + i * f;
        double load = 0.0, hat = 0.0;
        for (size_t j = 0; j < f; ++j) {
            double bx = 0.0;
            for (size_t k = 0; k < f; ++k) bx += xtx_inv_design[j * f + k] * xi[k];
            load += bx * contrast_ptr[j];
            hat += bx * xi[j];
        }
        design_load[i] = load;
        const size_t side = load < 0.0;
        mass[side] += std::abs(load);
        energy[side] += load * load;
        if (hat > 0.99) max_leverage_energy = std::max(max_leverage_energy, load * load);
    }
    const double total_energy = energy[0] + energy[1];
    design_rep = design_rep && max_leverage_energy <= 0.5 * total_energy;
    double small_arm = static_cast<double>(n), large_arm = 0.0;
    for (size_t side = 0; side < 2; ++side) {
        if (energy[side] <= 1e-12 * total_energy) continue;
        const double support = mass[side] * mass[side] / energy[side];
        small_arm = std::min(small_arm, support);
        large_arm = std::max(large_arm, support);
    }
    const bool asymmetric = small_arm <= 3.000001 && large_arm > (1.5 + 1e-9) * small_arm;
    const std::vector<double> arm_eff = compute_active_arm_supports(design_load, total_energy, group_inv, k_count, small_arm);
    const bool two_sided_eb = (eb_two_sided != 0);
    std::vector<double> lfc_raw_log2(g_count, 0.0);
    std::vector<uint8_t> is_separated(g_count, 0);
    size_t n_sep = 0;
    for (size_t g = 0; g < g_count; ++g) {
        if (!valid_gene[g]) continue;
        const double* b_g = beta.data() + g * f;
        double lfc_nat = 0.0;
        for (size_t j = 0; j < f; ++j) lfc_nat += b_g[j] * contrast_ptr[j];
        const double lfc = lfc_nat * inv_ln2;
        lfc_raw_log2[g] = lfc;
        if (!within_range[g]) {
            converged[g] = 0;
            cluster_replicated[g] = 0;
            var_sand[g] = 1e12;
            df_eff[g] = 1.0;
            continue;
        }
        if (min_mu[g] < 1e-3) {
            is_separated[g] = 1;
            ++n_sep;
        }
        if (!converged[g] && !is_separated[g]) {
            cluster_replicated[g] = 0;
            var_sand[g] = 1e12;
            df_eff[g] = 1.0;
            continue;
        }
        cluster_replicated[g] &= design_rep;
    }

    if (!(context && context->cached())) {
        const double c2 = contrast_scale * contrast_scale;
        const double qnan_v6 = std::numeric_limits<double>::quiet_NaN();
        if (out_var_sand_raw || out_mean_mu || out_poisson_var || out_is_separated || out_df_raw || out_max_cl_lev) {
            for (size_t g = 0; g < g_count; ++g) {
                if (context && !context->owns(g)) continue;
                if (invalid_input[g]) {
                    if (out_var_sand_raw) out_var_sand_raw[g] = qnan_v6;
                    if (out_mean_mu) out_mean_mu[g] = qnan_v6;
                    if (out_poisson_var) out_poisson_var[g] = qnan_v6;
                    if (out_is_separated) out_is_separated[g] = 0;
                    if (out_df_raw) out_df_raw[g] = qnan_v6;
                    if (out_max_cl_lev) out_max_cl_lev[g] = 0.0;
                } else if (!valid_gene[g]) {
                    if (out_var_sand_raw) out_var_sand_raw[g] = 1e12;
                    if (out_mean_mu) out_mean_mu[g] = 0.0;
                    if (out_poisson_var) out_poisson_var[g] = 0.0;
                    if (out_is_separated) out_is_separated[g] = 0;
                    if (out_df_raw) out_df_raw[g] = 1.0;
                    if (out_max_cl_lev) out_max_cl_lev[g] = 0.0;
                } else {
                    if (out_var_sand_raw) out_var_sand_raw[g] = cluster_replicated[g] ? (var_sand[g] * c2) : 1e12;
                    if (out_mean_mu) out_mean_mu[g] = mean_mu[g];
                    if (out_poisson_var) out_poisson_var[g] = poisson_var[g] * c2;
                    if (out_is_separated) out_is_separated[g] = is_separated[g];
                    if (out_df_raw) out_df_raw[g] = cluster_replicated[g] ? df_eff[g] : 1.0;
                    if (out_max_cl_lev) out_max_cl_lev[g] = cluster_replicated[g] ? max_cl_lev[g] : 0.0;
                }
            }
        }
        if (need_gram) {
            if (!context) {
                if (out_score_gram) std::fill_n(out_score_gram, p_gram * p_gram, 0.0);
                if (out_score_gram_diag_norm) *out_score_gram_diag_norm = 0.0;
                if (out_score_gram_n_genes) *out_score_gram_n_genes = 0;
            }
            if (design_rep && n_gram_chunk > 0) {
                if (out_score_gram) {
                    for (size_t r = 0; r < p_gram; ++r) {
                        out_score_gram[r * p_gram + r] += gram_chunk[r * p_gram + r];
                        for (size_t c = r + 1; c < p_gram; ++c) {
                            const double v = gram_chunk[r * p_gram + c];
                            out_score_gram[r * p_gram + c] += v;
                            out_score_gram[c * p_gram + r] += v;
                        }
                    }
                }
                if (out_score_gram_diag_norm) *out_score_gram_diag_norm += static_cast<double>(n_gram_chunk);
                if (out_score_gram_n_genes) *out_score_gram_n_genes += n_gram_chunk;
            }
        }
    }

    if (context && context->mixed) {
        context->pool({&var_sand, &model_var_raw, &df_eff, &mean_mu, &phi_group,
                       &beta, &lfc_raw_log2, &poisson_var},
                      {&valid_gene, &cluster_replicated, &is_separated, &converged}, {&n_iter});
        n_sep = std::count(is_separated.begin(), is_separated.end(), uint8_t(1));
    }
    // PASS 5: Exact Smyth (2004) digamma/trigamma EB variance moderation
    std::vector<double> ratio_sm(g_count, 1.0);
    std::vector<uint8_t> eb_apply_mask(g_count, 0);
    std::vector<double> valid_df;
    valid_df.reserve(g_count);
    for (size_t g = 0; g < g_count; ++g) {
        if (valid_gene[g] && converged[g] && cluster_replicated[g] && !is_separated[g]) {
            ratio_sm[g] = std::clamp(var_sand[g] / std::max(model_var_raw[g], 1e-18), 1e-4, 1e4);
            eb_apply_mask[g] = 1;
            valid_df.push_back(df_eff[g]);
        }
    }
    const size_t n_apply = valid_df.size();
    const double med_df = (n_apply > 0) ? median_vec(valid_df) : 1.0;
    auto model_prior = model_var_raw;
    if (!has_clusters && n_apply > 1 && med_df < eb_small_n_threshold) {
        auto fitted = [&](size_t g, size_t i) {
            double eta = log_offset_ptr[(offset_is_2d ? g*n : 0) + i];
            for (size_t j = 0; j < f; ++j) eta += beta[g*f+j] * x_ptr[i*f+j];
            return std::exp(std::clamp(eta, -20., 40.));
        };
        trended_model_variance(mean_mu, eb_apply_mask, phi_group, group_inv, sw_hw,
                               x_ptr, contrast_ptr, f, k_count, fitted, model_prior);
        for (size_t g = 0; g < g_count; ++g)
            if (eb_apply_mask[g]) ratio_sm[g] = var_sand[g]/std::max(model_prior[g], 1e-18);
    }
    if (context && context->mixed) context->pool({&ratio_sm, &model_prior});
    std::vector<uint8_t> eb_fit_mask = eb_apply_mask;
    size_t n_fit = n_apply;
    if (n_apply > 20) {
        size_t cnt_clean = 0;
        for (size_t g = 0; g < g_count; ++g) {
            if (eb_apply_mask[g]) {
                if (ratio_sm[g] > 1e-3 && ratio_sm[g] < 1e3) {
                    ++cnt_clean;
                } else {
                    eb_fit_mask[g] = 0;
                }
            }
        }
        if (cnt_clean >= 2) {
            n_fit = cnt_clean;
        } else {
            eb_fit_mask = eb_apply_mask;
            n_fit = n_apply;
        }
    }
    std::vector<double> var_final = var_sand;
    std::vector<double> df_post = df_eff;
    std::vector<double> typical_phi_k(k_count, 0.0);
    double typ_shape = small_arm / 0.1;
    bool eb_ran = false;
    double eb_d0 = 1e6, eb_prior_ratio = 1.0;
    bool eb_d0_inf = true;

    auto gene_active_shape = [&](size_t g) -> double {
        double s = std::numeric_limits<double>::infinity();
        const double* row = phi_group.data() + g * k_count;
        for (size_t kk = 0; kk < k_count; ++kk) {
            if (std::isfinite(arm_eff[kk])) {
                s = std::min(s, arm_eff[kk] / std::max(row[kk], 1e-4));
            }
        }
        return std::isfinite(s) ? s : (small_arm / 0.1);
    };

    if (med_df < eb_small_n_threshold && n_fit > 1) {
        eb_ran = true;
        smyth_eb_fit(ratio_sm, df_eff, eb_fit_mask, 0.01, 100.0, eb_d0, eb_prior_ratio, eb_d0_inf);
        std::vector<double> prior_ratio(g_count, eb_prior_ratio), abundance;
        std::vector<std::vector<double>> group_phis_k(k_count);
        for (size_t g = 0; g < g_count; ++g) {
            if (!eb_fit_mask[g]) continue;
            abundance.push_back(mean_mu[g]);
            const double* row = phi_group.data() + g*k_count;
            for (size_t kk = 0; kk < k_count; ++kk) {
                group_phis_k[kk].push_back(row[kk]);
            }
        }
        if (has_clusters) {
            // Use comparable mean abundance when learning a between-donor variance ratio.
            std::sort(abundance.begin(), abundance.end());
            const size_t bins = std::max<size_t>(1, std::min<size_t>(10, n_fit / 50));
            std::vector<double> edges;
            for (size_t j = 1; j < bins; ++j) {
                const double pos = static_cast<double>(j)*(n_fit - 1)/bins;
                const size_t lo = static_cast<size_t>(pos);
                edges.push_back(abundance[lo] + (pos-lo)*(abundance[lo+1]-abundance[lo]));
            }
            std::vector<size_t> stratum(g_count);
            for (size_t g = 0; g < g_count; ++g)
                stratum[g] = std::lower_bound(edges.begin(), edges.end(), mean_mu[g]) - edges.begin();
            for (size_t j = 0; j < bins; ++j) {
                std::vector<uint8_t> train(g_count);
                size_t count = 0;
                for (size_t g = 0; g < g_count; ++g) {
                    train[g] = eb_fit_mask[g] && stratum[g] == j;
                    count += train[g];
                }
                if (count < 2) continue;
                double nu, ratio;
                bool infinite;
                smyth_eb_fit(ratio_sm, df_eff, train, 0.01, 100.0, nu, ratio, infinite);
                for (size_t g = 0; g < g_count; ++g)
                    if (stratum[g] == j) prior_ratio[g] = ratio;
            }
        }
        typ_shape = std::numeric_limits<double>::infinity();
        for (size_t kk = 0; kk < k_count; ++kk) {
            if (!group_phis_k[kk].empty()) {
                typical_phi_k[kk] = median_vec(group_phis_k[kk]);
                if (std::isfinite(arm_eff[kk])) {
                    typ_shape = std::min(typ_shape, arm_eff[kk] / std::max(typical_phi_k[kk], 1e-4));
                }
            }
        }
        if (!std::isfinite(typ_shape)) typ_shape = small_arm / 0.1;

        if (two_sided_eb) {
            const double prior_df = std::min(eb_d0, 50.0);
            for (size_t g = 0; g < g_count; ++g) {
                if (!eb_apply_mask[g]) continue;
                const double post = (df_eff[g]*var_sand[g] + prior_df*prior_ratio[g]*model_prior[g]) /
                                    (df_eff[g] + prior_df);
                var_final[g] = post;
                df_post[g] = df_eff[g] + prior_df;
            }
        } else if (has_clusters) {
            const double prior_df = std::min({eb_d0, 50.0, typ_shape});
            for (size_t g = 0; g < g_count; ++g) {
                if (!eb_apply_mask[g]) continue;
                const double weight = std::min(df_eff[g], prior_df);
                const double post = (df_eff[g]*var_sand[g] + weight*prior_ratio[g]*model_prior[g]) /
                                    (df_eff[g] + weight);
                var_final[g] = std::max(var_sand[g], post);
            }
        } else {
            const double prior_df = std::min({eb_d0, 50.0, 4.0 + 3.0 * typ_shape});
            for (size_t g = 0; g < g_count; ++g) {
                if (!eb_apply_mask[g]) continue;
                const bool limited = small_arm <= 3.000001 || df_eff[g] < small_arm - 1.0 - 1e-6;
                const double g_shape = gene_active_shape(g);
                const double cap = std::min(prior_df, 4.0 + 3.0 * g_shape);
                const double weight = limited ? std::min(1.0, cap) : cap;
                const double post = (df_eff[g]*var_sand[g] + weight*prior_ratio[g]*model_prior[g]) /
                                    (df_eff[g] + weight);
                var_final[g] = std::max(var_sand[g], post);
                const double effective = post >= var_sand[g] ? weight :
                    std::min(weight, df_eff[g]*post/std::max(var_sand[g], 1e-18));
                const double shape_eff = std::min(g_shape, typ_shape);
                df_post[g] += std::min(effective, 4.0 + 3.0 * shape_eff);
                if (asymmetric) df_post[g] = std::min(df_post[g], std::max(df_eff[g], small_arm));
            }
        }
    }

    const bool use_kurtosis_bound = eb_ran || (n_apply > 1 && med_df >= 20.0);
    for (size_t g = 0; g < g_count; ++g) {
        if (!valid_gene[g]) {
            out_lfc_log2[g] = 0.0;
            out_se_log2[g] = 1e6;
            out_se_model_log2[g] = 1e6;
            out_t_stat[g] = 0.0;
            out_df_eff[g] = 1.0;
            out_p_raw[g] = 1.0;
            continue;
        }
        const double lfc = lfc_raw_log2[g];
        const double se_m = std::sqrt(std::max(model_var_raw[g], 1e-18)) * inv_ln2;
        if (!cluster_replicated[g] || (!converged[g] && !is_separated[g])) {
            out_lfc_log2[g] = 0.0;
            out_se_log2[g] = 1e6;
            out_se_model_log2[g] = se_m;
            out_t_stat[g] = 0.0;
            out_df_eff[g] = 1.0;
            out_p_raw[g] = 1.0;
            continue;
        }
        const double pvar_floor = allow_underdispersion ? (0.05 * poisson_var[g]) : poisson_var[g];
        var_final[g] = std::max(var_final[g], pvar_floor);
        if (!has_clusters && !(two_sided_eb && eb_ran)) {
            if (use_kurtosis_bound) {
                const double g_shape = gene_active_shape(g);
                const double k = std::max(eb_ran ? std::min(g_shape, typ_shape) : g_shape, 0.25);
                correct_arm_variance(k, var_final[g], df_post[g], true);
            } else {
                std::vector<double> sum_mu(k_count, 0.0);
                std::vector<size_t> cnt_k(k_count, 0);
                for (size_t i = 0; i < n; ++i) {
                    double eta = log_offset_ptr[(offset_is_2d ? g*n : 0) + i];
                    for (size_t j = 0; j < f; ++j) eta += beta[g*f+j] * x_ptr[i*f+j];
                    const size_t kk = group_inv[i];
                    sum_mu[kk] += std::exp(std::clamp(eta, -20.0, 40.0));
                    ++cnt_k[kk];
                }
                double cv2 = 0.0;
                for (size_t kk = 0; kk < k_count; ++kk) {
                    if (cnt_k[kk] > 0 && std::isfinite(arm_eff[kk]) && arm_eff[kk] > 0.0) {
                        const double mu_k = sum_mu[kk] / static_cast<double>(cnt_k[kk]);
                        const double w_k = small_arm / arm_eff[kk];
                        cv2 = std::max(cv2, w_k * (1.0 / std::max(mu_k, 1e-4) + phi_group[g*k_count + kk]));
                    }
                }
                const double k = std::max(std::max(small_arm - 1.0, 1.0) / std::max(cv2, 1e-4), 0.25);
                correct_arm_variance(k, var_final[g], df_post[g], false);
            }
        }
        const double se = std::sqrt(std::max(var_final[g], 1e-18)) * inv_ln2;
        const double t_val = lfc / std::max(se, 1e-12);
        out_lfc_log2[g] = lfc;
        out_se_log2[g] = se;
        out_se_model_log2[g] = se_m;
        out_t_stat[g] = t_val;
        out_df_eff[g] = df_post[g];
        out_p_raw[g] = student_t_two_sided_p(t_val, df_post[g]);
    }

    // Test the constrained null at the recovered dispersions. The working
    // model or CR2 SE floors the uncertainty returned for shifted hypotheses.
    if (n_sep > 0) {
        std::vector<uint8_t> valid_conv(g_count, 0);
        for (size_t g = 0; g < g_count; ++g) valid_conv[g] = valid_gene[g] && converged[g];
        GlobalDispTrend disp_trend;
        disp_trend.build(mean_mu, phi_group, valid_conv, is_separated, g_count, k_count);

        std::vector<double> multiplicity(n, 1.0), unit_w(n);
        for (size_t i = 0; i < n; ++i) unit_w[i] = sample_w[i] * h_w[i];
        for (const auto& members : cluster_members) {
            for (size_t i : members) {
                multiplicity[i] = static_cast<double>(members.size());
                unit_w[i] /= multiplicity[i];
            }
        }
        std::vector<double> group_prior(k_count, disp_trend.med_all);
        for (size_t k = 0; k < k_count; ++k) {
            std::vector<double> prior;
            for (size_t g = 0; g < g_count; ++g) {
                if (valid_conv[g] && !is_separated[g]) prior.push_back(phi_group[g*k_count+k]);
            }
            if (!prior.empty()) group_prior[k] = median_vec(prior);
        }

        // Preserve an empty arm's dispersion when the public ABI specifies one
        // common column. Identify arms only for a genuine two-design-row fit.
        std::vector<std::vector<size_t>> design_arms;
        std::vector<double> arm_prior;
        const bool mixed = context && context->mixed;
        std::vector<double> arm_raw(mixed ? g_count*2 : 0), icc_num(mixed ? g_count : 0), icc_den(icc_num);
        bool use_arm_prior = false;
        if (!groups_ptr) {
            design_arms.resize(2);
            for (size_t i = 0; i < n; ++i) {
                const double* xi = x_ptr + i*f;
                const size_t side = std::equal(xi, xi + f, x_ptr) ? 0 : 1;
                if (side && !design_arms[1].empty() &&
                    !std::equal(xi, xi + f, x_ptr + design_arms[1].front()*f)) {
                    design_arms.clear();
                    break;
                }
                design_arms[side].push_back(i);
            }
            if (!design_arms.empty() && !design_arms[1].empty() &&
                (mixed || std::min(design_arms[0].size(), design_arms[1].size()) <= 3) &&
                std::max(design_arms[0].size(), design_arms[1].size()) >
                    1.5 * std::min(design_arms[0].size(), design_arms[1].size())) {
                use_arm_prior = std::min(design_arms[0].size(), design_arms[1].size()) <= 3;
                std::vector<double> observed[2], mu(n), raw(2), mbar(2);
                PhiScratch scratch;
                std::vector<double> y_row(n, 0.0);
                std::vector<uint8_t> seen(n, 0);
                std::vector<int32_t> touched;
                for (size_t g = 0; g < g_count; ++g) {
                    if (!valid_conv[g] || is_separated[g] || (mixed && !context->owns(g))) continue;
                    scatter_csr_row_perm(indptr, indices, data, g, n, inv_perm_ptr, y_row.data(), seen.data(), touched);
                    for (size_t i = 0; i < n; ++i) {
                        double eta = log_offset_ptr[(offset_is_2d ? g*n : 0) + i];
                        for (size_t j = 0; j < f; ++j) eta += beta[g*f+j] * x_ptr[i*f+j];
                        mu[i] = std::exp(std::clamp(eta, -20.0, 40.0));
                    }
                    estimate_gene_group_phi(y_row.data(), mu.data(), h_ols.data(), design_arms,
                                            C_DISP, lut_disp, nullptr, raw.data(), mbar.data(), scratch);
                    for (size_t j = 0; j < 2; ++j) {
                        if (mixed) arm_raw[g*2+j] = raw[j];
                        else observed[j].push_back(raw[j]);
                    }
                    clear_csr_row(y_row.data(), seen.data(), touched);
                }
                if (!observed[0].empty()) arm_prior = {median_vec(observed[0]), median_vec(observed[1])};
            }
        }
        // Estimate the correlation of bounded Pearson residuals using
        // between- and within-donor mean squares, conditional on the design.
        double rho = 1.0;
        if (has_clusters && p_clusters < n) {
            std::vector<double> centers(p_clusters*f), gram(f*f), inv(f*f), work(f*f), eig(f), basis(f*f);
            for (size_t j = 0; j < p_clusters; ++j) {
                const auto& members = cluster_members[j];
                for (size_t i : members) {
                    for (size_t k = 0; k < f; ++k) centers[j*f+k] += x_ptr[i*f+k];
                }
                for (size_t k = 0; k < f; ++k) centers[j*f+k] /= std::sqrt(static_cast<double>(members.size()));
                for (size_t k = 0; k < f; ++k) {
                    for (size_t l = 0; l < f; ++l) gram[k*f+l] += centers[j*f+k]*centers[j*f+l];
                }
            }
            symmetric_eigh(gram.data(), f, work, eig, basis);
            const double largest = *std::max_element(eig.begin(), eig.end());
            size_t rank = 0;
            for (size_t l = 0; l < f; ++l) {
                if (eig[l] <= largest*1e-12) continue;
                ++rank;
                for (size_t k = 0; k < f; ++k)
                    for (size_t m = 0; m < f; ++m) inv[k*f+m] += basis[k*f+l]*basis[m*f+l]/eig[l];
            }
            if (p_clusters > rank) {
                double within = 0.0, between = 0.0, size_factor = 0.0;
                for (size_t j = 0; j < p_clusters; ++j) {
                    double h = 0.0;
                    for (size_t k = 0; k < f; ++k)
                        for (size_t l = 0; l < f; ++l) h += centers[j*f+k]*inv[k*f+l]*centers[j*f+l];
                    size_factor += (1.0-h)*cluster_members[j].size();
                }
                size_factor /= p_clusters-rank;
                std::vector<double> w_gene(g_count, 0.0), b_gene(g_count, 0.0);
#ifdef _OPENMP
                #pragma omp parallel num_threads(eff_threads)
#endif
                {
                    std::vector<double> residual(n), means(p_clusters), coef(f), rhs(f);
                    std::vector<double> row(n, 0.0); std::vector<uint8_t> seen(n, 0); std::vector<int32_t> touched;
                    touched.reserve(256);
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (size_t g = 0; g < g_count; ++g) {
                        if (!valid_conv[g] || is_separated[g] || (mixed && !context->owns(g))) continue;
                        scatter_csr_row_perm(indptr, indices, data, g, n, inv_perm_ptr, row.data(), seen.data(), touched);
                        const double* y_g = row.data();
                        const double* off_g = log_offset_ptr + (offset_is_2d ? g * n : 0);
                        const double* b_g = beta.data() + g * f;
                        const double* phi_g = phi_group.data() + g * k_count;
                        if (use_buckets) {
                            for (size_t u = 0; u < n_buckets; ++u) {
                                const double* xu = b_x.data() + u * f;
                                double xb = 0.0;
                                for (size_t k = 0; k < f; ++k) xb += xu[k] * b_g[k];
                                const double ph = phi_g[b_grp[u]];
                                sparse_icc_resid_bucket_kernel(
                                    y_g, off_g, b_start[u], b_end[u], xb, ph, C_DISP, residual.data());
                            }
                        } else {
                            for (size_t i = 0; i < n; ++i) {
                                double eta = off_g[i];
                                for (size_t k = 0; k < f; ++k) eta += x_ptr[i*f+k]*b_g[k];
                                const double m = std::exp(std::clamp(eta,-20.0, 40.0));
                                const double ph = phi_g[group_inv[i]];
                                residual[i] = std::clamp((y_g[i]-m)/std::sqrt(m*(1.0+ph*m)), -C_DISP, C_DISP);
                            }
                        }
                        clear_csr_row(row.data(), seen.data(), touched);
                        std::fill(rhs.begin(), rhs.end(), 0.0);
                        double wg = 0.0, bg = 0.0;
                        for (size_t j = 0; j < p_clusters; ++j) {
                            const auto& members = cluster_members[j];
                            double mean = 0.0;
                            for (size_t i : members) mean += residual[i];
                            mean /= members.size();
                            for (size_t i : members) wg += (residual[i]-mean)*(residual[i]-mean);
                            means[j] = mean*std::sqrt(static_cast<double>(members.size()));
                            for (size_t k = 0; k < f; ++k) rhs[k] += centers[j*f+k]*means[j];
                        }
                        for (size_t k = 0; k < f; ++k) {
                            coef[k] = 0.0;
                            for (size_t l = 0; l < f; ++l) coef[k] += inv[k*f+l]*rhs[l];
                        }
                        for (size_t j = 0; j < p_clusters; ++j) {
                            double error = means[j];
                            for (size_t k = 0; k < f; ++k) error -= centers[j*f+k]*coef[k];
                            bg += error*error;
                        }
                        w_gene[g] = wg;
                        b_gene[g] = bg;
                        if (mixed) {
                            const double w = wg / (n-p_clusters), b = bg / (p_clusters-rank);
                            icc_num[g] = b-w;
                            icc_den[g] = b+(size_factor-1.)*w;
                        }
                    }
                }
                for (size_t g = 0; g < g_count; ++g) {
                    within += w_gene[g];
                    between += b_gene[g];
                }
                within /= n-p_clusters;
                between /= p_clusters-rank;
                const double denom = between + (size_factor-1.0)*within;
                if (denom > 0.0) rho = std::clamp((between-within)/denom,0.0,1.0);
            }
        }
        if (mixed) {
            context->pool({&arm_raw, &icc_num, &icc_den});
            const double num = std::accumulate(icc_num.begin(), icc_num.end(), 0.);
            const double den = std::accumulate(icc_den.begin(), icc_den.end(), 0.);
            rho = den > 0. ? std::clamp(num/den, 0., 1.) : 1.;
            if (use_arm_prior) {
                std::vector<double> observed[2];
                for (size_t g = 0; g < g_count; ++g) {
                    if (valid_conv[g] && !is_separated[g])
                        for (size_t k = 0; k < 2; ++k) observed[k].push_back(arm_raw[2*g+k]);
                }
                if (!observed[0].empty()) arm_prior = {median_vec(observed[0]), median_vec(observed[1])};
            }
        }
        std::vector<size_t> sep_targets;
        sep_targets.reserve(n_sep);
        for (size_t g = 0; g < g_count; ++g) {
            if (is_separated[g] && (!mixed || context->owns(g))) sep_targets.push_back(g);
        }

#ifdef _OPENMP
        #pragma omp parallel num_threads(eff_threads)
#endif
        {
            std::vector<double> y_row(n, 0.0);
            std::vector<uint8_t> seen(n, 0);
            std::vector<int32_t> touched;
            touched.reserve(256);

            std::vector<double> b_f(f), rhs(f), grad(f), hess_f(f * f), hess_b(f * f);
            std::vector<double> l_f(f * f), b_fish(f * f), y_tmp(f), delta(f);
            std::vector<double> mu_1(n), h_1(n), phi_f(n), b0(f), mu0(n), info(n), robust(n);
            std::vector<double> bw_1(n), mw_1(n), u_1(n);
            std::vector<double> eigenvalues(f), eigenvectors(f*f), eig_work(f*f);
            auto fisher_pseudoinverse = [&]() {
                symmetric_eigh(hess_f.data(), f, eig_work, eigenvalues, eigenvectors);
                const double cutoff = 1e-12 * *std::max_element(eigenvalues.begin(), eigenvalues.end());
                std::fill(b_fish.begin(), b_fish.end(), 0.0);
                for (size_t k = 0; k < f; ++k) {
                    if (eigenvalues[k] <= cutoff) continue;
                    for (size_t i = 0; i < f; ++i)
                        for (size_t j = 0; j < f; ++j)
                            b_fish[i*f+j] += eigenvectors[i*f+k] * eigenvectors[j*f+k] / eigenvalues[k];
                }
            };
            auto fit_firth = [&](size_t g, const double* y_g, int max_it) -> bool {
                const double* off_g = log_offset_ptr + (offset_is_2d ? g * n : 0);
                bool firth_ok = false;
                for (int it = 0; it < max_it; ++it) {
                    std::fill(hess_f.begin(), hess_f.end(), 0.0);
                    if (use_buckets) {
                        for (size_t u = 0; u < n_buckets; ++u) {
                            const double* xu = b_x.data() + u * f;
                            double xb = 0.0;
                            for (size_t j = 0; j < f; ++j) xb += b_f[j] * xu[j];
                            const size_t bs = b_start[u], be = b_end[u];
                            const double ph = phi_f[bs];
                            const double s_wf = sparse_firth_info_bucket_kernel(
                                off_g, unit_w.data(), bs, be, xb, ph, mu_1.data(), nullptr);
                            for (size_t r = 0; r < f; ++r) {
                                const double wr = s_wf * xu[r];
                                for (size_t c = r; c < f; ++c) hess_f[r * f + c] += wr * xu[c];
                            }
                        }
                    } else {
                        for (size_t i = 0; i < n; ++i) {
                            const double* xi = x_ptr + i * f;
                            double eta = off_g[i];
                            for (size_t j = 0; j < f; ++j) eta += b_f[j] * xi[j];
                            const double mui = std::exp(std::clamp(eta, -20.0, 40.0));
                            mu_1[i] = mui;
                            const double w_fish = unit_w[i] * (mui / (1.0 + phi_f[i] * mui));
                            for (size_t r = 0; r < f; ++r) {
                                const double wr = w_fish * xi[r];
                                for (size_t c = r; c < f; ++c) hess_f[r * f + c] += wr * xi[c];
                            }
                        }
                    }
                    for (size_t r = 0; r < f; ++r) {
                        for (size_t c = 0; c < r; ++c) hess_f[r * f + c] = hess_f[c * f + r];
                    }
                    fisher_pseudoinverse();

                    std::fill(grad.begin(), grad.end(), 0.0);
                    std::fill(hess_b.begin(), hess_b.end(), 0.0);
                    if (use_buckets) {
                        for (size_t u = 0; u < n_buckets; ++u) {
                            const double* xu = b_x.data() + u * f;
                            double qf = 0.0;
                            for (size_t r = 0; r < f; ++r) {
                                double bxr = 0.0;
                                const double* b_row = b_fish.data() + r * f;
                                for (size_t c = 0; c < f; ++c) bxr += b_row[c] * xu[c];
                                qf += xu[r] * bxr;
                            }
                            const size_t bs = b_start[u], be = b_end[u];
                            const double ph = phi_f[bs];
                            double s_g = 0.0, s_b = 0.0;
                            size_t i = bs;
                            if (finite_c && use_lut) {
                                double xb_u = 0.0;
                                for (size_t j = 0; j < f; ++j) xb_u += b_f[j] * xu[j];
                                i = sparse_firth_grad_bucket_kernel(
                                    y_g, off_g, unit_w.data(), bs, be, xb_u, ph, qf, c_huber, lut_huber,
                                    mu_1.data(), h_1.data(), s_g, s_b);
                            }
                            for (; i < be; ++i) {
                                const double mui = mu_1[i];
                                const double denom_1 = 1.0 + ph * mui;
                                const double v_1 = mui * denom_1;
                                const double sd_1 = std::sqrt(v_1);
                                const double w_fish = unit_w[i] * (mui / denom_1);
                                const double hi = std::clamp(w_fish * qf, 0.0, 1.0);
                                h_1[i] = hi;
                                double psi_1, m_1;
                                const double r_1 = (std::max(y_g[i], 0.0) - mui) / sd_1;
                                if (finite_c) {
                                    double a_i, m_i, q2_i;
                                    lut_huber.eval(mui, ph, a_i, m_i, q2_i);
                                    psi_1 = std::clamp(r_1, -c_huber, c_huber) - a_i;
                                    m_1 = std::max(m_i, 1e-8);
                                } else {
                                    psi_1 = r_1;
                                    m_1 = 1.0;
                                }
                                s_g += unit_w[i] * (mui / sd_1) * psi_1 + 0.5 * hi / denom_1;
                                s_b += w_fish * m_1;
                            }
                            for (size_t r = 0; r < f; ++r) {
                                const double xur = xu[r];
                                grad[r] += s_g * xur;
                                const double bwr = s_b * xur;
                                for (size_t c = r; c < f; ++c) hess_b[r * f + c] += bwr * xu[c];
                            }
                        }
                    } else {
                        for (size_t i = 0; i < n; ++i) {
                            const double* xi = x_ptr + i * f;
                            const double mui = mu_1[i];
                            const double denom_1 = 1.0 + phi_f[i] * mui;
                            const double v_1 = mui * denom_1;
                            const double sd_1 = std::sqrt(v_1);
                            const double w_fish = unit_w[i] * (mui / denom_1);
                            double qf = 0.0;
                            for (size_t r = 0; r < f; ++r) {
                                double bxr = 0.0;
                                const double* b_row = b_fish.data() + r * f;
                                for (size_t c = 0; c < f; ++c) bxr += b_row[c] * xi[c];
                                qf += xi[r] * bxr;
                            }
                            const double hi = std::clamp(w_fish * qf, 0.0, 1.0);
                            h_1[i] = hi;
                            double psi_1, m_1;
                            const double r_1 = (std::max(y_g[i], 0.0) - mui) / sd_1;
                            if (finite_c) {
                                double a_i, m_i, q2_i;
                                lut_huber.eval(mui, phi_f[i], a_i, m_i, q2_i);
                                psi_1 = std::clamp(r_1, -c_huber, c_huber) - a_i;
                                m_1 = std::max(m_i, 1e-8);
                            } else {
                                psi_1 = r_1;
                                m_1 = 1.0;
                            }
                            const double g_sc = unit_w[i] * (mui / sd_1) * psi_1 + 0.5 * hi / denom_1;
                            const double bwi = unit_w[i] * (mui / denom_1) * m_1;
                            for (size_t r = 0; r < f; ++r) {
                                const double xir = xi[r];
                                grad[r] += g_sc * xir;
                                const double bwr = bwi * xir;
                                for (size_t c = r; c < f; ++c) hess_b[r * f + c] += bwr * xi[c];
                            }
                        }
                    }
                    for (size_t r = 0; r < f; ++r) {
                        for (size_t c = 0; c < r; ++c) hess_b[r * f + c] = hess_b[c * f + r];
                    }
                    solve_spd_with_ridge(hess_b.data(), grad.data(), f, 1e-10, l_f, y_tmp, delta);
                    const double max_step = use_buckets
                        ? predictor_step(b_x.data(), n_buckets, delta)
                        : predictor_step(x_ptr, n, delta);
                    if (max_step > 2.0) {
                        const double sc = 2.0 / max_step;
                        for (double& d : delta) d *= sc;
                    }
                    const double max_app = std::min(max_step, 2.0);
                    for (size_t j = 0; j < f; ++j) {
                        b_f[j] += delta[j];
                    }
                    if (std::isfinite(max_app) && max_app < 1e-6) {
                        firth_ok = true;
                        break;
                    }
                }
                std::fill(hess_f.begin(), hess_f.end(), 0.0);
                if (use_buckets) {
                    for (size_t u = 0; u < n_buckets; ++u) {
                        const double* xu = b_x.data() + u * f;
                        double xb = 0.0;
                        for (size_t j = 0; j < f; ++j) xb += b_f[j] * xu[j];
                        const size_t bs = b_start[u], be = b_end[u];
                        const double ph = phi_f[bs];
                        double s_wf = 0.0;
                        for (size_t i = bs; i < be; ++i) {
                            const double mui = std::exp(std::clamp(off_g[i] + xb, -20.0, 40.0));
                            mu_1[i] = mui;
                            s_wf += unit_w[i] * (mui / (1.0 + ph * mui));
                        }
                        for (size_t r = 0; r < f; ++r) {
                            const double wr = s_wf * xu[r];
                            for (size_t c = r; c < f; ++c) hess_f[r * f + c] += wr * xu[c];
                        }
                    }
                    for (size_t r = 0; r < f; ++r) {
                        for (size_t c = 0; c < r; ++c) hess_f[r * f + c] = hess_f[c * f + r];
                    }
                    fisher_pseudoinverse();
                    for (size_t u = 0; u < n_buckets; ++u) {
                        const double* xu = b_x.data() + u * f;
                        double qf = 0.0;
                        for (size_t r = 0; r < f; ++r) {
                            double bxr = 0.0;
                            const double* b_row = b_fish.data() + r * f;
                            for (size_t c = 0; c < f; ++c) bxr += b_row[c] * xu[c];
                            qf += xu[r] * bxr;
                        }
                        const size_t bs = b_start[u], be = b_end[u];
                        const double ph = phi_f[bs];
                        for (size_t i = bs; i < be; ++i) {
                            const double w_fish = unit_w[i] * (mu_1[i] / (1.0 + ph * mu_1[i]));
                            h_1[i] = std::clamp(w_fish * qf, 0.0, 1.0);
                        }
                    }
                } else {
                    for (size_t i = 0; i < n; ++i) {
                        const double* xi = x_ptr + i * f;
                        double eta = off_g[i];
                        for (size_t j = 0; j < f; ++j) eta += b_f[j] * xi[j];
                        const double mui = std::exp(std::clamp(eta, -20.0, 40.0));
                        mu_1[i] = mui;
                        const double w_fish = unit_w[i] * (mui / (1.0 + phi_f[i] * mui));
                        for (size_t r = 0; r < f; ++r) {
                            const double wr = w_fish * xi[r];
                            for (size_t c = r; c < f; ++c) hess_f[r * f + c] += wr * xi[c];
                        }
                    }
                    for (size_t r = 0; r < f; ++r) {
                        for (size_t c = 0; c < r; ++c) hess_f[r * f + c] = hess_f[c * f + r];
                    }
                    fisher_pseudoinverse();
                    for (size_t i = 0; i < n; ++i) {
                        const double* xi = x_ptr + i * f;
                        const double w_fish = unit_w[i] * (mu_1[i] / (1.0 + phi_f[i] * mu_1[i]));
                        double qf = 0.0;
                        for (size_t r = 0; r < f; ++r) {
                            double bxr = 0.0;
                            const double* b_row = b_fish.data() + r * f;
                            for (size_t c = 0; c < f; ++c) bxr += b_row[c] * xi[c];
                            qf += xi[r] * bxr;
                        }
                        h_1[i] = std::clamp(w_fish * qf, 0.0, 1.0);
                    }
                }
                for (double bj : b_f) {
                    if (!std::isfinite(bj)) firth_ok = false;
                }
                return firth_ok;
            };

#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 16)
#endif
            for (size_t ti = 0; ti < sep_targets.size(); ++ti) {
                const size_t g = sep_targets[ti];
                scatter_csr_row_perm(indptr, indices, data, g, n, inv_perm_ptr, y_row.data(), seen.data(), touched);
                const double* y_g = y_row.data();
                std::fill(rhs.begin(), rhs.end(), 0.0);
                double sum_y = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    const double yi = std::max(y_g[i], 0.0);
                    sum_y += yi;
                    const double ly = std::log(yi + 0.5) - log_offset_ptr[(offset_is_2d ? g*n : 0) + i];
                    const double* xi = x_ptr + i * f;
                    for (size_t j = 0; j < f; ++j) rhs[j] += ly * xi[j];
                }
                for (size_t r = 0; r < f; ++r) {
                    double s = 0.0;
                    for (size_t c = 0; c < f; ++c) s += xtx_inv[r * f + c] * rhs[c];
                    b_f[r] = s;
                }
                const double pilot = std::clamp(disp_trend.lookup(sum_y / n), 1e-4, 20.0);
                std::fill(phi_f.begin(), phi_f.end(), pilot);
                fit_firth(g, y_g, 20);
                for (size_t k = 0; k < k_count; ++k) {
                    double sum_m = 0.0, num = 0.0, den = 0.0, d = 0.0;
                    size_t n_pos = 0;
                    bool expressed = false;
                    for (size_t i : group_members[k]) {
                        expressed |= y_g[i] > 0.0;
                        const double m = mu_1[i];
                        if (m <= 0.5) continue;
                        ++n_pos;
                        sum_m += m;
                        const double diff = y_g[i] - m;
                        const double r2 = std::min(diff * diff / std::max(1.0 - h_1[i], 0.25),
                                                   C_DISP * C_DISP * (m + pilot*m*m));
                        num += (r2 - m) / multiplicity[i];
                        den += m*m / multiplicity[i];
                        d += 1.0 / multiplicity[i] - h_1[i];
                    }
                    double pk = group_prior[k];
                    if (expressed && n_pos) {
                        d = std::max(d, 1.0);
                        const double emp = std::clamp(num / den, 1e-4, 20.0);
                        pk = std::clamp((d * emp + PRIOR_DF * disp_trend.lookup(sum_m / n_pos)) /
                                        (d + PRIOR_DF), 1e-4, 20.0);
                    }
                    phi_group[g*k_count+k] = pk;
                    for (size_t i : group_members[k]) phi_f[i] = pk;
                }
                for (size_t j = 0; j < arm_prior.size(); ++j) {
                    const auto& arm = design_arms[j];
                    if (std::none_of(arm.begin(), arm.end(), [&](size_t i) { return y_g[i] > 0.0; })) {
                        double& pk = phi_group[g*k_count];
                        pk = std::max(pk, arm_prior[j]);
                        std::fill(phi_f.begin(), phi_f.end(), pk);
                    }
                }
                const bool firth_conv = fit_firth(g, y_g, 25);
                double sum_r2 = 0.0, d = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    const double m = mu_1[i], sd = std::sqrt(m * (1.0 + phi_f[i]*m));
                    const double r = (y_g[i] - m) / sd, sc = unit_w[i] * m / sd;
                    double a, mf, q2;
                    lut_huber.eval(m, phi_f[i], a, mf, q2);
                    bw_1[i] = sc * (m / sd) * std::max(mf, 1e-8);
                    mw_1[i] = multiplicity[i] * sc * sc * std::max(q2 - a*a, 1e-12);
                    u_1[i] = sc * (std::clamp(r, -c_huber, c_huber) - a);
                    d += 1.0 - h_1[i];
                    sum_r2 += std::min(r*r, C_DISP*C_DISP);
                }
                std::copy(b_f.begin(), b_f.end(), beta.data() + g*f);
                double mvar = 1e-18, variance = 1e12, df = 1.0;
                bool replicated = true;
                if (has_clusters) {
                    double vcr;
                    cr2_single_gene_firth(x_ptr, contrast_ptr, cluster_members, bw_1.data(),
                                          u_1.data(), mw_1.data(), n, f, replicated, vcr, mvar, df,
                                          use_buckets, &b_x, &b_start, &b_end, &cl_buckets);
                    variance = std::max(mvar, vcr);
                } else {
                    std::fill(hess_b.begin(), hess_b.end(), 0.0);
                    for (size_t i = 0; i < n; ++i) {
                        const double* xi = x_ptr + i*f;
                        for (size_t j = 0; j < f; ++j) {
                            for (size_t k = 0; k < f; ++k) hess_b[j*f+k] += bw_1[i] * xi[j] * xi[k];
                        }
                    }
                    solve_spd_with_ridge(hess_b.data(), contrast_ptr, f, 1e-8, l_f, y_tmp, delta);
                    double mv = 0.0;
                    for (size_t i = 0; i < n; ++i) {
                        double xv = 0.0;
                        for (size_t j = 0; j < f; ++j) xv += x_ptr[i*f+j] * delta[j];
                        mv += mw_1[i] * xv*xv;
                    }
                    mvar = std::max(mv, 1e-18);
                    d = std::max(d, 1.0);
                    const double d0 = eb_ran && small_arm > 3.000001 ? std::min(eb_d0, 50.0) : 0.0;
                    variance = mvar * std::max(1.0, (sum_r2 + d0) / (d + d0));
                    df = asymmetric ? std::max(1.0, small_arm - 1.0) : d + d0;
                }
                if (!design_rep || !replicated || !firth_conv) {
                    cluster_replicated[g] = 0;
                    out_lfc_log2[g] = out_t_stat[g] = 0.0;
                    out_se_log2[g] = 1e6;
                    out_se_model_log2[g] = std::sqrt(mvar) * inv_ln2;
                    out_df_eff[g] = out_p_raw[g] = 1.0;
                    clear_csr_row(y_row.data(), seen.data(), touched);
                    continue;
                }
                double effect = 0.0;
                for (size_t j = 0; j < f; ++j) effect += b_f[j] * contrast_ptr[j];
                // Freeze alternative Huber weights for the nested comparison.
                // Project the full-design Jeffreys update into c'b=0 at each step.
                double norm2 = 0.0;
                for (size_t j = 0; j < f; ++j) norm2 += contrast_ptr[j]*contrast_ptr[j];
                for (size_t j = 0; j < f; ++j) b0[j] = b_f[j]-contrast_ptr[j]*effect/norm2;
                for (size_t i = 0; i < n; ++i) {
                    const double m = mu_1[i], resid = (y_g[i]-m)/std::sqrt(m*(1.0+phi_f[i]*m));
                    robust[i] = unit_w[i]*std::min(1.0, c_huber/std::max(std::abs(resid), 1e-15));
                }
                const double* off_g_sep = log_offset_ptr + (offset_is_2d ? g * n : 0);
                double last_null_step = std::numeric_limits<double>::infinity();
                for (int it = 0; it < 80; ++it) {
                    std::fill(hess_f.begin(), hess_f.end(), 0.0);
                    if (use_buckets) {
                        for (size_t u = 0; u < n_buckets; ++u) {
                            const double* xu = b_x.data() + u * f;
                            double xb = 0.0;
                            for (size_t j = 0; j < f; ++j) xb += xu[j] * b0[j];
                            const size_t bs = b_start[u], be = b_end[u];
                            const double ph = phi_f[bs];
                            const double s_info = sparse_firth_info_bucket_kernel(
                                off_g_sep, robust.data(), bs, be, xb, ph, mu0.data(), info.data());
                            for (size_t k = 0; k < f; ++k) {
                                const double sk = s_info * xu[k];
                                for (size_t l = k; l < f; ++l) hess_f[k * f + l] += sk * xu[l];
                            }
                        }
                        for (size_t k = 0; k < f; ++k) {
                            for (size_t l = 0; l < k; ++l) hess_f[k * f + l] = hess_f[l * f + k];
                        }
                        fisher_pseudoinverse();
                        std::fill(grad.begin(), grad.end(), 0.0);
                        for (size_t u = 0; u < n_buckets; ++u) {
                            const double* xu = b_x.data() + u * f;
                            double qf = 0.0;
                            for (size_t k = 0; k < f; ++k) {
                                double bk = 0.0;
                                for (size_t l = 0; l < f; ++l) bk += b_fish[k * f + l] * xu[l];
                                qf += xu[k] * bk;
                            }
                            const size_t bs = b_start[u], be = b_end[u];
                            const double ph = phi_f[bs];
                            const double s_sc = sparse_firth_null_score_bucket_kernel(
                                y_g, mu0.data(), info.data(), robust.data(), bs, be, qf, ph);
                            for (size_t k = 0; k < f; ++k) grad[k] += xu[k] * s_sc;
                        }
                    } else {
                        for (size_t i = 0; i < n; ++i) {
                            const double* xi = x_ptr+i*f;
                            double eta = off_g_sep[i];
                            for (size_t j = 0; j < f; ++j) eta += xi[j]*b0[j];
                            const double m = std::exp(std::clamp(eta,-20.0, 40.0));
                            mu0[i] = m;
                            info[i] = robust[i]*m/(1.0+phi_f[i]*m);
                            for (size_t k = 0; k < f; ++k)
                                for (size_t l = 0; l < f; ++l) hess_f[k*f+l] += info[i]*xi[k]*xi[l];
                        }
                        fisher_pseudoinverse();
                        std::fill(grad.begin(), grad.end(), 0.0);
                        for (size_t i = 0; i < n; ++i) {
                            const double* xi = x_ptr+i*f;
                            double h = 0.0;
                            for (size_t k = 0; k < f; ++k)
                                for (size_t l = 0; l < f; ++l) h += xi[k]*b_fish[k*f+l]*xi[l];
                            h = std::clamp(info[i]*h,0.0,1.0);
                            const double score = (robust[i]*(y_g[i]-mu0[i]) + 0.5*h)/(1.0+phi_f[i]*mu0[i]);
                            for (size_t k = 0; k < f; ++k) grad[k] += xi[k]*score;
                        }
                    }
                    double cd = 0.0, cb = 0.0;
                    for (size_t k = 0; k < f; ++k) {
                        delta[k] = 0.0; rhs[k] = 0.0;
                        for (size_t l = 0; l < f; ++l) {
                            delta[k] += b_fish[k*f+l]*grad[l];
                            rhs[k] += b_fish[k*f+l]*contrast_ptr[l];
                        }
                        cd += contrast_ptr[k]*delta[k];
                        cb += contrast_ptr[k]*rhs[k];
                    }
                    if (!(cb > 0.0) || !std::isfinite(cb) || !std::isfinite(cd)) {
                        last_null_step = std::numeric_limits<double>::infinity();
                        break;
                    }
                    for (size_t k = 0; k < f; ++k) {
                        delta[k] -= rhs[k]*cd/cb;
                    }
                    const double step = use_buckets
                        ? predictor_step(b_x.data(), n_buckets, delta)
                        : predictor_step(x_ptr, n, delta);
                    last_null_step = step;
                    for (size_t k = 0; k < f; ++k) b0[k] += delta[k]/std::max(1.0,step/2.0);
                    if (std::isfinite(step) && step < 1e-9) break;
                }
                bool null_conv = std::isfinite(last_null_step) && last_null_step < 1e-6;
                for (double b0j : b0) {
                    if (!std::isfinite(b0j)) null_conv = false;
                }
                if (!null_conv) {
                    replicated = false;
                }
                double dev = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    double eta = off_g_sep[i];
                    for (size_t k = 0; k < f; ++k) eta += x_ptr[i*f+k]*b0[k];
                    const double m0 = std::exp(std::clamp(eta,-20.0, 40.0)), m1 = mu_1[i], ph = phi_f[i];
                    const double change = 2.0*(y_g[i]*std::log(m1/m0) -
                        (y_g[i]+1.0/ph)*std::log1p(ph*(m1-m0)/(1.0+ph*m0)));
                    const double independent = multiplicity[i];
                    dev += robust[i]*independent/(1.0+(independent-1.0)*rho)*change;
                    if (has_clusters) {
                        double a, mf, q2;
                        lut_huber.eval(m0,ph,a,mf,q2);
                        bw_1[i] = unit_w[i]*m0/(1.0+ph*m0)*std::max(mf,1e-8);
                    }
                }
                if (has_clusters && replicated) {
                    double ignored_cr, ignored_mv;
                    cr2_single_gene_firth(x_ptr, contrast_ptr, cluster_members, bw_1.data(),
                                          u_1.data(), mw_1.data(), n, f, replicated, ignored_cr, ignored_mv, df,
                                          use_buckets, &b_x, &b_start, &b_end, &cl_buckets);
                } else if (!has_clusters) {
                    double weight_sum[2]{}, weight_sq[2]{};
                    for (size_t i = 0; i < n; ++i) {
                        const size_t side = design_load[i] < 0.0;
                        const double load = std::abs(design_load[i]) * robust[i];
                        weight_sum[side] += load;
                        weight_sq[side] += load*load;
                    }
                    double effective_arm = small_arm;
                    for (size_t side = 0; side < 2; ++side) {
                        if (energy[side] > 1e-12*total_energy && weight_sq[side] > 0.0)
                            effective_arm = std::min(effective_arm, weight_sum[side]*weight_sum[side]/weight_sq[side]);
                    }
                    const double arm_ratio = (small_arm > 0.0) ? (effective_arm / small_arm) : 1.0;
                    double shape_sep = std::numeric_limits<double>::infinity();
                    for (size_t kk = 0; kk < k_count; ++kk) {
                        if (std::isfinite(arm_eff[kk])) {
                            const double pb = std::max({group_prior[kk], phi_group[g*k_count + kk], 1e-4});
                            shape_sep = std::min(shape_sep, (arm_ratio * arm_eff[kk]) / pb);
                        }
                    }
                    if (std::isfinite(shape_sep)) {
                        df = std::min(df, std::max(1.0, shape_sep));
                    }
                }
                if (!has_clusters) {
                    double k = std::numeric_limits<double>::infinity();
                    for (size_t kk = 0; kk < k_count; ++kk) {
                        if (std::isfinite(arm_eff[kk])) {
                            const double ph = std::max({phi_group[g*k_count + kk], eb_ran ? typical_phi_k[kk] : 0.0, 1e-4});
                            k = std::min(k, arm_eff[kk] / ph);
                        }
                    }
                    if (std::isfinite(k)) {
                        correct_arm_variance(k, variance, df, false);
                    }
                }
                const double t_abs = std::sqrt(std::max(0.0,dev)*mvar/variance);
                cluster_replicated[g] = replicated;
                out_lfc_log2[g] = replicated ? effect * inv_ln2 : 0.0;
                out_se_model_log2[g] = std::sqrt(mvar) * inv_ln2;
                out_se_log2[g] = replicated ? std::sqrt(variance) * inv_ln2 : 1e6;
                if (replicated && t_abs >= 1e-12 && out_lfc_log2[g] != 0.) out_se_log2[g] = std::max(out_se_log2[g], std::abs(out_lfc_log2[g])/t_abs);
                out_t_stat[g] = (replicated && effect != 0.0) ? std::copysign(t_abs,effect) : 0.0;
                out_df_eff[g] = replicated ? df : 1.0;
                out_p_raw[g] = replicated ? student_t_two_sided_p(out_t_stat[g], out_df_eff[g]) : 1.0;
                clear_csr_row(y_row.data(), seen.data(), touched);
            }
        }
    }

    for (size_t g = 0; g < g_count; ++g) {
        if (invalid_input[g]) {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            std::fill_n(beta.data() + g * f, f, nan);
            std::fill_n(phi_group.data() + g * k_count, k_count, nan);
            out_lfc_log2[g] = out_se_log2[g] = out_se_model_log2[g] = nan;
            out_t_stat[g] = out_df_eff[g] = out_p_raw[g] = nan;
            converged[g] = 0;
        } else if (valid_gene[g]) {
            out_lfc_log2[g] *= contrast_scale;
            if (cluster_replicated[g]) out_se_log2[g] *= contrast_scale;
            out_se_model_log2[g] *= contrast_scale;
        }
    }
    for (size_t g = 0; g < g_count; ++g) {
        orthogonal.restore(beta.data()+g*f);
        orthogonal.minimum_norm(beta.data()+g*f);
    }
    for (size_t i = 0; i < beta.size(); ++i) out_beta[i] = beta[i] / col_scale[i%f];
    if (intercept != f) {
        for (size_t g = 0; g < g_count; ++g) {
            double correction = 0.0;
            for (size_t j = 0; j < f; ++j) correction += out_beta[g*f+j] * shift_ratio[j];
            out_beta[g*f+intercept] -= correction;
            if (!implicit.empty()) {
                const double level = out_beta[g*f+intercept];
                out_beta[g*f+intercept] = 0.;
                for (size_t j = 0; j < f; ++j) out_beta[g*f+j] += level * implicit[j];
            }
        }
    }
    if (out_testable) {
        for (size_t g = 0; g < g_count; ++g) {
            out_testable[g] = valid_gene[g] && cluster_replicated[g] && (converged[g] || is_separated[g]);
        }
    }
    if (out_phi_group && out_phi_group_cols == k_count) {
        std::copy(phi_group.begin(), phi_group.end(), out_phi_group);
    }
    if (out_sample_weights) {
        if (use_buckets) {
            for (size_t pi = 0; pi < n; ++pi) out_sample_weights[perm[pi]] = sample_w[pi];
        } else {
            std::copy(sample_w.begin(), sample_w.end(), out_sample_weights);
        }
    }
    if (out_converged) std::copy(converged.begin(), converged.end(), out_converged);
    if (out_n_iter) std::copy(n_iter.begin(), n_iter.end(), out_n_iter);

    return 0;
}

int quickmaffs_fit_huber_nb_csr_f64_v7(
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x_ptr,
    const double* log_offset_ptr,
    const double* contrast_ptr,
    const int32_t* groups_ptr,
    const int32_t* clusters_ptr,
    size_t g_count,
    size_t n,
    size_t f,
    double c_huber,
    int use_sample_weights,
    size_t max_iter,
    double tol,
    double eb_small_n_threshold,
    size_t n_threads,
    int fast_moments,
    double* out_beta,
    double* out_lfc_log2,
    double* out_se_log2,
    double* out_se_model_log2,
    double* out_t_stat,
    double* out_df_eff,
    double* out_p_raw,
    double* out_phi_group,
    size_t out_phi_group_cols,
    double* out_sample_weights,
    uint8_t* out_converged,
    int32_t* out_n_iter,
    uint8_t* out_testable,
    int offset_is_2d,
    int eb_two_sided,
    int allow_underdispersion,
    double* out_var_sand_raw,
    double* out_mean_mu,
    double* out_poisson_var,
    uint8_t* out_is_separated,
    double* out_df_raw,
    double* out_score_gram,
    size_t score_gram_dim,
    double* out_score_gram_diag_norm,
    int64_t* out_score_gram_n_genes,
    const double* obs_weights,
    double* out_max_cl_lev
) {
    return fit_nb_layout(
        indptr, indices, data, x_ptr, log_offset_ptr,
        contrast_ptr, groups_ptr, clusters_ptr, g_count, n,
        f, c_huber, use_sample_weights, max_iter, tol,
        eb_small_n_threshold, n_threads, fast_moments, out_beta, out_lfc_log2,
        out_se_log2, out_se_model_log2, out_t_stat, out_df_eff, out_p_raw,
        out_phi_group, out_phi_group_cols, out_sample_weights, out_converged, out_n_iter,
        out_testable, offset_is_2d, nullptr, nullptr, nullptr, eb_two_sided, allow_underdispersion,
        out_var_sand_raw, out_mean_mu, out_poisson_var, out_is_separated, out_df_raw,
        out_score_gram, score_gram_dim, out_score_gram_diag_norm, out_score_gram_n_genes,
        false, obs_weights, out_max_cl_lev);
}

int quickmaffs_fit_huber_nb_csr_f64_v6(
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x_ptr,
    const double* log_offset_ptr,
    const double* contrast_ptr,
    const int32_t* groups_ptr,
    const int32_t* clusters_ptr,
    size_t g_count,
    size_t n,
    size_t f,
    double c_huber,
    int use_sample_weights,
    size_t max_iter,
    double tol,
    double eb_small_n_threshold,
    size_t n_threads,
    int fast_moments,
    double* out_beta,
    double* out_lfc_log2,
    double* out_se_log2,
    double* out_se_model_log2,
    double* out_t_stat,
    double* out_df_eff,
    double* out_p_raw,
    double* out_phi_group,
    size_t out_phi_group_cols,
    double* out_sample_weights,
    uint8_t* out_converged,
    int32_t* out_n_iter,
    uint8_t* out_testable,
    int offset_is_2d,
    int eb_two_sided,
    int allow_underdispersion,
    double* out_var_sand_raw,
    double* out_mean_mu,
    double* out_poisson_var,
    uint8_t* out_is_separated,
    double* out_df_raw,
    double* out_score_gram,
    size_t score_gram_dim,
    double* out_score_gram_diag_norm,
    int64_t* out_score_gram_n_genes
) {
    return fit_nb_layout(
        indptr, indices, data, x_ptr, log_offset_ptr,
        contrast_ptr, groups_ptr, clusters_ptr, g_count, n,
        f, c_huber, use_sample_weights, max_iter, tol,
        eb_small_n_threshold, n_threads, fast_moments, out_beta, out_lfc_log2,
        out_se_log2, out_se_model_log2, out_t_stat, out_df_eff, out_p_raw,
        out_phi_group, out_phi_group_cols, out_sample_weights, out_converged, out_n_iter,
        out_testable, offset_is_2d, nullptr, nullptr, nullptr, eb_two_sided, allow_underdispersion,
        out_var_sand_raw, out_mean_mu, out_poisson_var, out_is_separated, out_df_raw,
        out_score_gram, score_gram_dim, out_score_gram_diag_norm, out_score_gram_n_genes);
}

int quickmaffs_fit_huber_nb_csr_f64_v5(
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x_ptr,
    const double* log_offset_ptr,
    const double* contrast_ptr,
    const int32_t* groups_ptr,
    const int32_t* clusters_ptr,
    size_t g_count,
    size_t n,
    size_t f,
    double c_huber,
    int use_sample_weights,
    size_t max_iter,
    double tol,
    double eb_small_n_threshold,
    size_t n_threads,
    int fast_moments,
    double* out_beta,
    double* out_lfc_log2,
    double* out_se_log2,
    double* out_se_model_log2,
    double* out_t_stat,
    double* out_df_eff,
    double* out_p_raw,
    double* out_phi_group,
    size_t out_phi_group_cols,
    double* out_sample_weights,
    uint8_t* out_converged,
    int32_t* out_n_iter,
    uint8_t* out_testable,
    int offset_is_2d,
    int eb_two_sided,
    int allow_underdispersion
) {
    return fit_nb_layout(
        indptr, indices, data, x_ptr, log_offset_ptr,
        contrast_ptr, groups_ptr, clusters_ptr, g_count, n,
        f, c_huber, use_sample_weights, max_iter, tol,
        eb_small_n_threshold, n_threads, fast_moments, out_beta, out_lfc_log2,
        out_se_log2, out_se_model_log2, out_t_stat, out_df_eff, out_p_raw,
        out_phi_group, out_phi_group_cols, out_sample_weights, out_converged, out_n_iter,
        out_testable, offset_is_2d, nullptr, nullptr, nullptr, eb_two_sided, allow_underdispersion);
}

int quickmaffs_fit_huber_nb_csr_f64_v4(
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x_ptr,
    const double* log_offset_ptr,
    const double* contrast_ptr,
    const int32_t* groups_ptr,
    const int32_t* clusters_ptr,
    size_t g_count,
    size_t n,
    size_t f,
    double c_huber,
    int use_sample_weights,
    size_t max_iter,
    double tol,
    double eb_small_n_threshold,
    size_t n_threads,
    int fast_moments,
    double* out_beta,
    double* out_lfc_log2,
    double* out_se_log2,
    double* out_se_model_log2,
    double* out_t_stat,
    double* out_df_eff,
    double* out_p_raw,
    double* out_phi_group,
    size_t out_phi_group_cols,
    double* out_sample_weights,
    uint8_t* out_converged,
    int32_t* out_n_iter,
    uint8_t* out_testable,
    int offset_is_2d,
    int eb_two_sided
) {
    return quickmaffs_fit_huber_nb_csr_f64_v5(
        indptr, indices, data, x_ptr, log_offset_ptr,
        contrast_ptr, groups_ptr, clusters_ptr, g_count, n,
        f, c_huber, use_sample_weights, max_iter, tol,
        eb_small_n_threshold, n_threads, fast_moments, out_beta, out_lfc_log2,
        out_se_log2, out_se_model_log2, out_t_stat, out_df_eff, out_p_raw,
        out_phi_group, out_phi_group_cols, out_sample_weights, out_converged, out_n_iter,
        out_testable, offset_is_2d, eb_two_sided, 0);
}

int quickmaffs_fit_huber_nb_csr_f64_v3(
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x_ptr,
    const double* log_offset_ptr,
    const double* contrast_ptr,
    const int32_t* groups_ptr,
    const int32_t* clusters_ptr,
    size_t g_count,
    size_t n,
    size_t f,
    double c_huber,
    int use_sample_weights,
    size_t max_iter,
    double tol,
    double eb_small_n_threshold,
    size_t n_threads,
    int fast_moments,
    double* out_beta,
    double* out_lfc_log2,
    double* out_se_log2,
    double* out_se_model_log2,
    double* out_t_stat,
    double* out_df_eff,
    double* out_p_raw,
    double* out_phi_group,
    size_t out_phi_group_cols,
    double* out_sample_weights,
    uint8_t* out_converged,
    int32_t* out_n_iter,
    uint8_t* out_testable,
    int offset_is_2d
) {
    return quickmaffs_fit_huber_nb_csr_f64_v4(
        indptr, indices, data, x_ptr, log_offset_ptr,
        contrast_ptr, groups_ptr, clusters_ptr, g_count, n,
        f, c_huber, use_sample_weights, max_iter, tol,
        eb_small_n_threshold, n_threads, fast_moments, out_beta, out_lfc_log2,
        out_se_log2, out_se_model_log2, out_t_stat, out_df_eff, out_p_raw,
        out_phi_group, out_phi_group_cols, out_sample_weights, out_converged, out_n_iter,
        out_testable, offset_is_2d, 0);
}

int quickmaffs_fit_huber_nb_csr_f64_v2(
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x_ptr,
    const double* log_offset_ptr,
    const double* contrast_ptr,
    const int32_t* groups_ptr,
    const int32_t* clusters_ptr,
    size_t g_count,
    size_t n,
    size_t f,
    double c_huber,
    int use_sample_weights,
    size_t max_iter,
    double tol,
    double eb_small_n_threshold,
    size_t n_threads,
    int fast_moments,
    double* out_beta,
    double* out_lfc_log2,
    double* out_se_log2,
    double* out_se_model_log2,
    double* out_t_stat,
    double* out_df_eff,
    double* out_p_raw,
    double* out_phi_group,
    size_t out_phi_group_cols,
    double* out_sample_weights,
    uint8_t* out_converged,
    int32_t* out_n_iter,
    uint8_t* out_testable
) {
    return quickmaffs_fit_huber_nb_csr_f64_v3(
        indptr, indices, data, x_ptr, log_offset_ptr, contrast_ptr,
        groups_ptr, clusters_ptr, g_count, n, f, c_huber,
        use_sample_weights, max_iter, tol, eb_small_n_threshold, n_threads, fast_moments,
        out_beta, out_lfc_log2, out_se_log2, out_se_model_log2, out_t_stat, out_df_eff,
        out_p_raw, out_phi_group, out_phi_group_cols, out_sample_weights, out_converged, out_n_iter,
        out_testable, 0);
}

int quickmaffs_fit_huber_nb_csr_f64(
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x_ptr,
    const double* log_offset_ptr,
    const double* contrast_ptr,
    const int32_t* groups_ptr,
    const int32_t* clusters_ptr,
    size_t g_count,
    size_t n,
    size_t f,
    double c_huber,
    int use_sample_weights,
    size_t max_iter,
    double tol,
    double eb_small_n_threshold,
    size_t n_threads,
    int fast_moments,
    double* out_beta,
    double* out_lfc_log2,
    double* out_se_log2,
    double* out_se_model_log2,
    double* out_t_stat,
    double* out_df_eff,
    double* out_p_raw,
    double* out_phi_group,
    size_t out_phi_group_cols,
    double* out_sample_weights,
    uint8_t* out_converged,
    int32_t* out_n_iter
) {
    return quickmaffs_fit_huber_nb_csr_f64_v2(
        indptr, indices, data, x_ptr, log_offset_ptr, contrast_ptr, groups_ptr, clusters_ptr, g_count, n,
        f, c_huber, use_sample_weights, max_iter, tol, eb_small_n_threshold, n_threads, fast_moments,
        out_beta, out_lfc_log2, out_se_log2, out_se_model_log2, out_t_stat, out_df_eff, out_p_raw,
        out_phi_group, out_phi_group_cols, out_sample_weights, out_converged, out_n_iter, nullptr);
}

int quickmaffs_fit_huber_nb_glm_only_csr_f64(
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x_ptr,
    const double* log_offset_ptr,
    const double* contrast_ptr,
    const int32_t* clusters_ptr,
    size_t g_count,
    size_t n,
    size_t f,
    double c_huber,
    size_t max_iter,
    double tol,
    size_t n_threads,
    int fast_moments,
    double* out_beta,
    double* out_phi_group,
    uint8_t* out_converged,
    int32_t* out_n_iter
) {
    (void)clusters_ptr;
    return fit_nb_layout(
        indptr, indices, data, x_ptr, log_offset_ptr,
        contrast_ptr, nullptr, nullptr, g_count, n,
        f, c_huber, 0, max_iter, tol,
        0.0, n_threads, fast_moments, out_beta, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        out_phi_group, 1, nullptr, out_converged, out_n_iter,
        nullptr, 0, nullptr, nullptr, nullptr, 0, 0,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, 0, nullptr, nullptr, true);
}

#if QUICKMAFFS_HAS_AVX512_INTRINSICS
QUICKMAFFS_NOINLINE QUICKMAFFS_TARGET_AVX512DQ
static void mc_cr2_bucket_avx512(
    const double* y_row, const double* off_perm, size_t bs, size_t be,
    double xb, double phi_g, double c_huber,
    double& out_sum_mu, double& out_s_u, double& out_s_bw, double& out_s_mw
) {
    const __m512d vxb = _mm512_set1_pd(xb);
    const __m512d vlo_e = _mm512_set1_pd(-20.0);
    const __m512d vhi_e = _mm512_set1_pd(20.0);
    const __m512d vphi = _mm512_set1_pd(phi_g);
    const __m512d vinv_phi = _mm512_set1_pd((phi_g > 0.0) ? (1.0 / phi_g) : 0.0);
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d vc = _mm512_set1_pd(c_huber);
    const __m512d vneg_c = _mm512_set1_pd(-c_huber);
    const __m512d vc2 = _mm512_set1_pd(c_huber * c_huber);
    const __m512d vm_cap = _mm512_set1_pd(std::min(1.0, c_huber));
    const __m512d vq2_cap = _mm512_set1_pd(std::min(1.0, c_huber * c_huber));
    const __m512d vfloor_w = _mm512_set1_pd(1e-8);
    const __m512d vfloor_v = _mm512_set1_pd(1e-18);

    __m512d acc_mu = _mm512_setzero_pd();
    __m512d acc_u = _mm512_setzero_pd();
    __m512d acc_bw = _mm512_setzero_pd();
    __m512d acc_mw = _mm512_setzero_pd();

    size_t pi = bs;
    if (phi_g > 0.0) {
        for (; pi + 8 <= be; pi += 8) {
            const __m512d veta = _mm512_min_pd(_mm512_max_pd(_mm512_add_pd(_mm512_loadu_pd(off_perm + pi), vxb), vlo_e), vhi_e);
            const __m512d vmu = avx512_exp_clamped_exact(veta);
            const __m512d vpm = _mm512_mul_pd(vphi, vmu);
            const __m512d vden = _mm512_add_pd(v1, vpm);
            const __m512d vv = _mm512_max_pd(_mm512_mul_pd(vmu, vden), vfloor_v);
            const __m512d visd = avx512_rsqrt_exact(vv);
            const __m512d vsd = _mm512_mul_pd(vv, visd);
            const __m512d vcs = _mm512_mul_pd(vc, vsd);
            const __m512d vlo = _mm512_sub_pd(vmu, vcs);
            const __m512d vhi = _mm512_add_pd(vmu, vcs);
            const __mmask8 safe = avx512_small_k_safe_mask(vlo, vhi);
            if (__builtin_expect(safe == 0xFF, 1)) {
                const __m512d viden = avx512_rcp_exact(vden);
                __m512d va, vm, vq2, vr1m;
                avx512_nb_huber_ext4_small_k(
                    vmu, vphi, vinv_phi, vpm, viden, visd, vhi, vc, vc2, vm_cap, vq2_cap,
                    va, vm, vq2, vr1m);
                const __m512d vy = _mm512_loadu_pd(y_row + pi);
                const __m512d vr = _mm512_mul_pd(_mm512_sub_pd(vy, vmu), visd);
                const __m512d vpsi = _mm512_min_pd(_mm512_max_pd(vr, vneg_c), vc);
                const __m512d vmu_isd = _mm512_mul_pd(vmu, visd);
                const __m512d vmu2_iv = _mm512_mul_pd(vmu_isd, vmu_isd);
                acc_mu = _mm512_add_pd(acc_mu, vmu);
                acc_u = _mm512_fmadd_pd(vmu_isd, _mm512_sub_pd(vpsi, va), acc_u);
                acc_bw = _mm512_fmadd_pd(vmu2_iv, _mm512_max_pd(vm, vfloor_w), acc_bw);
                acc_mw = _mm512_fmadd_pd(vmu2_iv, _mm512_max_pd(_mm512_fnmadd_pd(va, va, vq2), vfloor_w), acc_mw);
                continue;
            }
            alignas(64) double mu_arr[8];
            _mm512_store_pd(mu_arr, vmu);
            for (size_t k = 0; k < 8; ++k) {
                const double mu_i = mu_arr[k];
                const double var_nb = std::max(mu_i + phi_g * (mu_i * mu_i), 1e-18);
                const double sd_nb = std::sqrt(var_nb);
                const double r_i = (y_row[pi + k] - mu_i) / sd_nb;
                double a_i = 0.0, m_i = 1.0, q2_i = 1.0;
                const double psi_i = std::clamp(r_i, -c_huber, c_huber);
                nb_huber_moments_scalar(mu_i, phi_g, c_huber, a_i, m_i, q2_i, false);
                const double mu2_inv_v = (mu_i * mu_i) / var_nb;
                out_sum_mu += mu_i;
                out_s_u += (mu_i / sd_nb) * (psi_i - a_i);
                out_s_bw += mu2_inv_v * std::max(m_i, 1e-8);
                out_s_mw += mu2_inv_v * std::max(q2_i - a_i * a_i, 1e-8);
            }
        }
    }
    out_sum_mu += _mm512_reduce_add_pd(acc_mu);
    out_s_u += _mm512_reduce_add_pd(acc_u);
    out_s_bw += _mm512_reduce_add_pd(acc_bw);
    out_s_mw += _mm512_reduce_add_pd(acc_mw);
    for (; pi < be; ++pi) {
        const double mu_i = std::exp(std::clamp(off_perm[pi] + xb, -20.0, 20.0));
        const double var_nb = std::max(mu_i + phi_g * (mu_i * mu_i), 1e-18);
        const double sd_nb = std::sqrt(var_nb);
        const double r_i = (y_row[pi] - mu_i) / sd_nb;
        double a_i = 0.0, m_i = 1.0, q2_i = 1.0;
        const double psi_i = std::clamp(r_i, -c_huber, c_huber);
        nb_huber_moments_scalar(mu_i, phi_g, c_huber, a_i, m_i, q2_i, false);
        const double mu2_inv_v = (mu_i * mu_i) / var_nb;
        out_sum_mu += mu_i;
        out_s_u += (mu_i / sd_nb) * (psi_i - a_i);
        out_s_bw += mu2_inv_v * std::max(m_i, 1e-8);
        out_s_mw += mu2_inv_v * std::max(q2_i - a_i * a_i, 1e-8);
    }
}
#endif

int quickmaffs_csr_multicontrast_cr2_f64(
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x_ptr,
    const double* log_offset_ptr,
    const double* c_ptr,
    const int32_t* cl_inv_ptr,
    const double* beta_ptr,
    const double* phi_ptr,
    const uint8_t* fit_valid_ptr,
    size_t g_count,
    size_t n,
    size_t f,
    size_t q,
    size_t p_clusters,
    double c_huber,
    int design_rep,
    size_t n_threads,
    double* out_v_sand,
    double* out_v_mod,
    double* out_eta_raw,
    uint8_t* out_rep,
    uint8_t* out_valid_input,
    double* out_mean_mu,
    double* out_z_cluster
) {
    if (!indptr || !indices || !data || !x_ptr || !log_offset_ptr || !c_ptr || !cl_inv_ptr ||
        !beta_ptr || !phi_ptr || !fit_valid_ptr || !out_v_sand || !out_v_mod || !out_eta_raw ||
        !out_rep || !out_valid_input || !out_mean_mu) {
        return -1;
    }
    if (g_count == 0) return 0;
    if (n == 0 || f == 0 || q == 0 || p_clusters == 0) return -2;
    if (n > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) return -2;
    if (indptr[0] != 0) return -2;

    [[maybe_unused]] int eff_threads = resolve_omp_threads(n_threads);

    // Validate cluster indices and build exact (X_row, cluster) buckets when discrete (U <= 256),
    // otherwise cluster-contiguous spot layout. Exact bit-identical memcmp grouping!
    std::vector<size_t> cl_counts(p_clusters, 0);
    for (size_t i = 0; i < n; ++i) {
        const int32_t ci = cl_inv_ptr[i];
        if (ci < 0 || static_cast<size_t>(ci) >= p_clusters) return -3;
        ++cl_counts[static_cast<size_t>(ci)];
    }

    constexpr size_t MAX_MC_BUCKETS = 256;
    bool use_mc_buckets = false;
    size_t n_buckets = 0;
    std::vector<double> b_x;
    std::vector<size_t> b_cl, b_start, b_end;
    std::vector<uint32_t> perm(n), inv_perm(n);
    std::vector<size_t> cl_start(p_clusters, 0), cl_end(p_clusters, 0);

    if (n >= 64) {
        std::vector<size_t> cell_b(n, 0);
        std::vector<size_t> b_counts;
        b_x.reserve(MAX_MC_BUCKETS * f);
        b_cl.reserve(MAX_MC_BUCKETS);
        b_counts.reserve(MAX_MC_BUCKETS);
        bool ok_b = true;
        for (size_t i = 0; i < n; ++i) {
            const double* xi = x_ptr + i * f;
            const size_t ci = static_cast<size_t>(cl_inv_ptr[i]);
            size_t found = n_buckets;
            for (size_t u = 0; u < n_buckets; ++u) {
                if (b_cl[u] == ci && std::memcmp(b_x.data() + u * f, xi, f * sizeof(double)) == 0) {
                    found = u;
                    break;
                }
            }
            if (found == n_buckets) {
                if (n_buckets >= MAX_MC_BUCKETS || (n_buckets + 1) * 4 > n) {
                    ok_b = false;
                    break;
                }
                b_x.insert(b_x.end(), xi, xi + f);
                b_cl.push_back(ci);
                b_counts.push_back(0);
                ++n_buckets;
            }
            cell_b[i] = found;
            ++b_counts[found];
        }
        if (ok_b && n_buckets >= 1) {
            use_mc_buckets = true;
            b_start.resize(n_buckets);
            b_end.resize(n_buckets);
            size_t acc = 0;
            for (size_t u = 0; u < n_buckets; ++u) {
                b_start[u] = acc;
                acc += b_counts[u];
                b_end[u] = acc;
            }
            std::vector<size_t> cursor = b_start;
            for (size_t i = 0; i < n; ++i) {
                const size_t pi = cursor[cell_b[i]]++;
                perm[pi] = static_cast<uint32_t>(i);
                inv_perm[i] = static_cast<uint32_t>(pi);
            }
        } else {
            b_x.clear();
            b_cl.clear();
            n_buckets = 0;
        }
    }
    if (!use_mc_buckets) {
        size_t acc = 0;
        for (size_t p = 0; p < p_clusters; ++p) {
            cl_start[p] = acc;
            acc += cl_counts[p];
            cl_end[p] = acc;
        }
        std::vector<size_t> cursor = cl_start;
        for (size_t i = 0; i < n; ++i) {
            const size_t p = static_cast<size_t>(cl_inv_ptr[i]);
            const size_t pi = cursor[p]++;
            perm[pi] = static_cast<uint32_t>(i);
            inv_perm[i] = static_cast<uint32_t>(pi);
        }
    }

    std::vector<double> x_perm(use_mc_buckets ? 0 : (n * f));
    std::vector<double> off_perm(n);
    for (size_t pi = 0; pi < n; ++pi) {
        const size_t orig = static_cast<size_t>(perm[pi]);
        if (!use_mc_buckets) {
            std::memcpy(x_perm.data() + pi * f, x_ptr + orig * f, f * sizeof(double));
        }
        off_perm[pi] = log_offset_ptr[orig];
    }

    double c_norm2 = 0.0;
    for (size_t i = 0; i < q * f; ++i) c_norm2 += c_ptr[i] * c_ptr[i];
    if (c_norm2 < 1e-30) c_norm2 = 1e-30;

    // Spec 08.1 (N2): Equilibrate contrast rows onto an exact orthonormal basis Q_c of rowspace(C)
    // with C = T_c * Q_c using overflow/underflow-safe row scaling + row-pivoted 2-pass Modified
    // Gram-Schmidt (DGKS) directly on C_eq (no row-Gram squaring of condition numbers!).
    // Ensures rank, Omega = C B C^T conditioning, cluster replication, and Loewner flooring are
    // strictly invariant to arbitrary row rescaling (e.g., diag(1, 1e-15)*C, [0, 1e-180, 0]) and
    // near-collinear full-rank contrasts (e.g., [[0, 1, 0], [0, 1, 1e-9]]).
    std::vector<double> Q_c(q * f, 0.0);
    std::vector<double> T_c(q * q, 0.0);
    bool c_full_rank = (q <= f);
    {
        std::vector<double> C_eq(q * f, 0.0);
        for (size_t r = 0; r < q; ++r) {
            double max_abs = 0.0;
            for (size_t j = 0; j < f; ++j) {
                const double v = c_ptr[r * f + j];
                if (!std::isfinite(v)) {
                    c_full_rank = false;
                    break;
                }
                const double av = std::fabs(v);
                if (av > max_abs) max_abs = av;
            }
            if (!c_full_rank || !(max_abs > 0.0)) {
                c_full_rank = false;
                break;
            }
            double s2 = 0.0;
            const double inv_m = 1.0 / max_abs;
            for (size_t j = 0; j < f; ++j) {
                const double u = c_ptr[r * f + j] * inv_m;
                C_eq[r * f + j] = u;
                s2 += u * u;
            }
            const double inv_un = 1.0 / std::sqrt(s2);
            for (size_t j = 0; j < f; ++j) {
                C_eq[r * f + j] *= inv_un;
            }
        }
        if (c_full_rank) {
            std::vector<double> work = C_eq;
            std::vector<uint8_t> used(q, 0);
            for (size_t k = 0; k < q; ++k) {
                size_t piv = q;
                double best_n2 = -1.0;
                for (size_t r = 0; r < q; ++r) {
                    if (used[r]) continue;
                    double n2 = 0.0;
                    for (size_t j = 0; j < f; ++j) {
                        const double w = work[r * f + j];
                        n2 += w * w;
                    }
                    if (n2 > best_n2) {
                        best_n2 = n2;
                        piv = r;
                    }
                }
                if (piv == q || !std::isfinite(best_n2) || std::sqrt(best_n2) <= 1e-12) {
                    c_full_rank = false;
                    break;
                }
                used[piv] = 1;
                // Two-pass DGKS reorthogonalization against previous Q_c[0..k-1]
                double* vp = &work[piv * f];
                for (int pass = 0; pass < 2; ++pass) {
                    for (size_t p = 0; p < k; ++p) {
                        const double* qp = &Q_c[p * f];
                        double dot = 0.0;
                        for (size_t j = 0; j < f; ++j) dot += vp[j] * qp[j];
                        for (size_t j = 0; j < f; ++j) vp[j] -= dot * qp[j];
                    }
                }
                double n2 = 0.0;
                for (size_t j = 0; j < f; ++j) n2 += vp[j] * vp[j];
                const double rn = std::sqrt(n2);
                if (!std::isfinite(rn) || rn <= 1e-12) {
                    c_full_rank = false;
                    break;
                }
                const double inv_rn = 1.0 / rn;
                double* qk = &Q_c[k * f];
                for (size_t j = 0; j < f; ++j) qk[j] = vp[j] * inv_rn;
                // Orthogonalize remaining unused rows against qk
                for (size_t r = 0; r < q; ++r) {
                    if (used[r]) continue;
                    double* wr = &work[r * f];
                    double dot = 0.0;
                    for (size_t j = 0; j < f; ++j) dot += wr[j] * qk[j];
                    for (size_t j = 0; j < f; ++j) wr[j] -= dot * qk[j];
                }
            }
            if (c_full_rank) {
                for (size_t r = 0; r < q; ++r) {
                    for (size_t k = 0; k < q; ++k) {
                        double dot = 0.0;
                        for (size_t j = 0; j < f; ++j) dot += c_ptr[r * f + j] * Q_c[k * f + j];
                        T_c[r * q + k] = dot;
                    }
                }
            }
        }
        if (!c_full_rank) {
            std::memcpy(Q_c.data(), c_ptr, q * f * sizeof(double));
            for (size_t r = 0; r < q; ++r) T_c[r * q + r] = 1.0;
        }
    }
    const double* c_use = Q_c.data();
    const double c_use_norm2 = c_full_rank ? static_cast<double>(q) : c_norm2;

    const bool finite_c = std::isfinite(c_huber);
    [[maybe_unused]] const bool use_avx512 = quickmaffs_runtime_has_avx512dq();
    const size_t fq = f * q;
    const bool use_direct_htz = (p_clusters <= 256);
    const double inv_n = 1.0 / static_cast<double>(n);

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
#endif
    {
        std::vector<double> y_row(n, 0.0);
        std::vector<uint8_t> seen(n, 0);
        std::vector<size_t> touched;
        touched.reserve(std::min<size_t>(n, 4096));

        std::vector<double> g_cl(p_clusters * f);
        std::vector<double> M_cl(p_clusters * f * f);
        std::vector<double> H(f * f);
        std::vector<double> M_mod(f * f);
        std::vector<double> eigh_work(std::max(f, q) * std::max(f, q));
        std::vector<double> eig_h(f), U_h(f * f);
        std::vector<uint8_t> pos_h(f);
        std::vector<double> inv_eig(f), inv_sq(f);
        std::vector<double> B_mat(f * f), B_half(f * f);
        std::vector<double> V_g(f * q), tmp_fq(f * q), V_mod(q * q);
        std::vector<double> Vw(q * f), Omega(q * q);
        std::vector<double> eo(q), U_o(q * q), Om_ih(q * q), Vtw(q * f);
        std::vector<double> V_sand(q * q), E_V(q * q), G4_mat(use_direct_htz ? 0 : fq * fq);
        std::vector<double> D_all(use_direct_htz ? p_clusters * fq : 0);
        std::vector<uint8_t> has_w_cl(use_direct_htz ? p_clusters : 0, 0);
        std::vector<double> S_p(f * f), tmp_ff(f * f), lam_p(f), Q_p(f * f);
        std::vector<double> bg_p(f), vt(q * f), vw_t(q * f), bg_t(f);
        std::vector<uint8_t> is_unit(f);
        std::vector<double> lj(f), inv_s(f), z_p(q);
        std::vector<double> a_t(q * f), b_t(q * f), G_pp(q * q), M_htz(q * q), DtD_p(q * q), D_p(fq), C_pp(q * q);
        std::vector<double> ev_vm(q), U_vm(q * q), V_mod_sq(q * q), V_mod_ih(q * q);
        std::vector<double> S_wh(q * q), tmp_qq(q * q), lam_s(q), U_s(q * q), T_s(q * q);

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 16)
#endif
        for (size_t g = 0; g < g_count; ++g) {
            // 1. Scatter CSR row g into permuted spot order & validate stored entries
            touched.clear();
            bool row_valid = true;
            const int64_t r_start = indptr[g];
            const int64_t r_end = indptr[g + 1];
            if (r_start < 0 || r_end < r_start) {
                row_valid = false;
            } else {
                for (int64_t k = r_start; k < r_end; ++k) {
                    const double val = data[k];
                    if (!std::isfinite(val) || val < 0.0) {
                        row_valid = false;
                    }
                    const int32_t col = indices[k];
                    if (col < 0 || static_cast<size_t>(col) >= n) {
                        row_valid = false;
                        continue;
                    }
                    const size_t pc = static_cast<size_t>(inv_perm[static_cast<size_t>(col)]);
                    if (!seen[pc]) {
                        seen[pc] = 1;
                        touched.push_back(pc);
                    }
                    if (std::isfinite(val)) {
                        y_row[pc] += val;
                    }
                }
            }
            double row_sum = 0.0;
            size_t nnz_pos = 0;
            for (size_t pc : touched) {
                const double yv = y_row[pc];
                if (!std::isfinite(yv) || yv < 0.0) {
                    row_valid = false;
                } else {
                    row_sum += yv;
                    if (yv > 0.0) ++nnz_pos;
                }
            }
            out_valid_input[g] = row_valid ? 1 : 0;

            const double* beta_g = beta_ptr + g * f;
            const double phi_g = (std::isfinite(phi_ptr[g]) && phi_ptr[g] > 0.0) ? phi_ptr[g] : 0.0;
            const bool valid_g = (fit_valid_ptr[g] != 0) && row_valid && (row_sum > 0.0) && (nnz_pos >= 2);

            if (!valid_g) {
                double sum_mu = 0.0;
                if (fit_valid_ptr[g] != 0) {
                    if (use_mc_buckets) {
                        for (size_t u = 0; u < n_buckets; ++u) {
                            const double* xu = b_x.data() + u * f;
                            double xb = 0.0;
                            for (size_t j = 0; j < f; ++j) xb += beta_g[j] * xu[j];
                            for (size_t pi = b_start[u]; pi < b_end[u]; ++pi) {
                                sum_mu += std::exp(std::clamp(off_perm[pi] + xb, -20.0, 20.0));
                            }
                        }
                    } else {
                        for (size_t pi = 0; pi < n; ++pi) {
                            const double* xi = x_perm.data() + pi * f;
                            double eta = off_perm[pi];
                            for (size_t j = 0; j < f; ++j) eta += beta_g[j] * xi[j];
                            sum_mu += std::exp(std::clamp(eta, -20.0, 20.0));
                        }
                    }
                }
                out_mean_mu[g] = sum_mu * inv_n;
                double* vs_out = out_v_sand + g * q * q;
                double* vm_out = out_v_mod + g * q * q;
                std::fill_n(vs_out, q * q, 0.0);
                std::fill_n(vm_out, q * q, 0.0);
                for (size_t r = 0; r < q; ++r) {
                    vm_out[r * q + r] = 1e-18;
                    vs_out[r * q + r] = 1e-24;
                }
                out_eta_raw[g] = static_cast<double>(q);
                out_rep[g] = 0;
                if (out_z_cluster) {
                    std::fill_n(out_z_cluster + g * p_clusters * q, p_clusters * q, 0.0);
                }
                for (size_t pc : touched) {
                    y_row[pc] = 0.0;
                    seen[pc] = 0;
                }
                touched.clear();
                continue;
            }

            // 2. Single pass accumulating g_cl, M_cl, and M_mod (exact bucketed or cluster-contiguous)
            std::fill(g_cl.begin(), g_cl.end(), 0.0);
            std::fill(M_cl.begin(), M_cl.end(), 0.0);
            std::fill(M_mod.begin(), M_mod.end(), 0.0);
            double sum_mu = 0.0;

            if (use_mc_buckets) {
                for (size_t u = 0; u < n_buckets; ++u) {
                    const double* xu = b_x.data() + u * f;
                    double xb = 0.0;
                    for (size_t j = 0; j < f; ++j) xb += beta_g[j] * xu[j];
                    const size_t bs = b_start[u];
                    const size_t be = b_end[u];
                    double s_u = 0.0, s_bw = 0.0, s_mw = 0.0;
#if QUICKMAFFS_HAS_AVX512_INTRINSICS
                    if (finite_c && use_avx512) {
                        mc_cr2_bucket_avx512(
                            y_row.data(), off_perm.data(), bs, be, xb, phi_g, c_huber,
                            sum_mu, s_u, s_bw, s_mw);
                    } else
#endif
                    {
                        for (size_t pi = bs; pi < be; ++pi) {
                            const double mu_i = std::exp(std::clamp(off_perm[pi] + xb, -20.0, 20.0));
                            sum_mu += mu_i;
                            const double var_nb = std::max(mu_i + phi_g * (mu_i * mu_i), 1e-18);
                            const double sd_nb = std::sqrt(var_nb);
                            const double r_i = (y_row[pi] - mu_i) / sd_nb;
                            double a_i = 0.0, m_i = 1.0, q2_i = 1.0, psi_i = r_i;
                            if (finite_c) {
                                psi_i = std::clamp(r_i, -c_huber, c_huber);
                                nb_huber_moments_scalar(mu_i, phi_g, c_huber, a_i, m_i, q2_i, false);
                            }
                            const double mu2_inv_v = (mu_i * mu_i) / var_nb;
                            s_u += (mu_i / sd_nb) * (psi_i - a_i);
                            s_bw += mu2_inv_v * std::max(m_i, 1e-8);
                            s_mw += mu2_inv_v * std::max(q2_i - a_i * a_i, 1e-8);
                        }
                    }
                    const size_t p = b_cl[u];
                    double* gp = g_cl.data() + p * f;
                    double* mp = M_cl.data() + p * f * f;
                    for (size_t r = 0; r < f; ++r) {
                        const double xur = xu[r];
                        gp[r] += s_u * xur;
                        const double bwr = s_bw * xur;
                        const double mwr = s_mw * xur;
                        for (size_t c = r; c < f; ++c) {
                            const double xuc = xu[c];
                            mp[r * f + c] += bwr * xuc;
                            M_mod[r * f + c] += mwr * xuc;
                        }
                    }
                }
                for (size_t p = 0; p < p_clusters; ++p) {
                    double* mp = M_cl.data() + p * f * f;
                    for (size_t r = 0; r < f; ++r) {
                        for (size_t c = 0; c < r; ++c) mp[r * f + c] = mp[c * f + r];
                    }
                }
            } else {
                for (size_t p = 0; p < p_clusters; ++p) {
                    double* gp = g_cl.data() + p * f;
                    double* mp = M_cl.data() + p * f * f;
                    const size_t ps = cl_start[p];
                    const size_t pe = cl_end[p];
                    for (size_t pi = ps; pi < pe; ++pi) {
                        const double* xi = x_perm.data() + pi * f;
                        double eta = off_perm[pi];
                        for (size_t j = 0; j < f; ++j) eta += beta_g[j] * xi[j];
                        const double mu_i = std::exp(std::clamp(eta, -20.0, 20.0));
                        sum_mu += mu_i;
                        const double var_nb = std::max(mu_i + phi_g * (mu_i * mu_i), 1e-18);
                        const double sd_nb = std::sqrt(var_nb);
                        const double r_i = (y_row[pi] - mu_i) / sd_nb;
                        double a_i = 0.0, m_i = 1.0, q2_i = 1.0, psi_i = r_i;
                        if (finite_c) {
                            psi_i = std::clamp(r_i, -c_huber, c_huber);
                            nb_huber_moments_scalar(mu_i, phi_g, c_huber, a_i, m_i, q2_i, false);
                        }
                        const double u_i = (mu_i / sd_nb) * (psi_i - a_i);
                        const double mu2_inv_v = (mu_i * mu_i) / var_nb;
                        const double bw_i = mu2_inv_v * std::max(m_i, 1e-8);
                        const double mw_i = mu2_inv_v * std::max(q2_i - a_i * a_i, 1e-8);

                        for (size_t r = 0; r < f; ++r) {
                            const double xir = xi[r];
                            gp[r] += u_i * xir;
                            const double bwr = bw_i * xir;
                            const double mwr = mw_i * xir;
                            for (size_t c = r; c < f; ++c) {
                                const double xic = xi[c];
                                mp[r * f + c] += bwr * xic;
                                M_mod[r * f + c] += mwr * xic;
                            }
                        }
                    }
                    for (size_t r = 0; r < f; ++r) {
                        for (size_t c = 0; c < r; ++c) {
                            mp[r * f + c] = mp[c * f + r];
                        }
                    }
                }
            }
            for (size_t pc : touched) {
                y_row[pc] = 0.0;
                seen[pc] = 0;
            }
            touched.clear();
            out_mean_mu[g] = sum_mu * inv_n;

            for (size_t r = 0; r < f; ++r) {
                for (size_t c = 0; c < r; ++c) {
                    M_mod[r * f + c] = M_mod[c * f + r];
                }
            }
            std::fill(H.begin(), H.end(), 0.0);
            for (size_t p = 0; p < p_clusters; ++p) {
                const double* mp = M_cl.data() + p * f * f;
                for (size_t idx = 0; idx < f * f; ++idx) H[idx] += mp[idx];
            }
            for (size_t r = 0; r < f; ++r) {
                for (size_t c = r + 1; c < f; ++c) {
                    const double v = 0.5 * (H[r * f + c] + H[c * f + r]);
                    H[r * f + c] = v;
                    H[c * f + r] = v;
                }
            }

            // 3. Bread eigendecomposition -> B_mat, B_half, V_mod, estimability
            symmetric_eigh(H.data(), f, eigh_work, eig_h, U_h);
            double d_max = 0.0;
            for (size_t i = 0; i < f; ++i) d_max = std::max(d_max, eig_h[i]);
            const double h_thresh = 1e-10 * std::max(d_max, 1e-30);
            for (size_t i = 0; i < f; ++i) {
                pos_h[i] = (eig_h[i] > h_thresh) ? 1 : 0;
                const double ev = std::max(eig_h[i], 1e-30);
                inv_eig[i] = pos_h[i] ? (1.0 / ev) : 0.0;
                inv_sq[i] = pos_h[i] ? (1.0 / std::sqrt(ev)) : 0.0;
            }
            for (size_t r = 0; r < f; ++r) {
                for (size_t c = r; c < f; ++c) {
                    double sb = 0.0, sbh = 0.0;
                    for (size_t k = 0; k < f; ++k) {
                        const double uu = U_h[r * f + k] * U_h[c * f + k];
                        sb += uu * inv_eig[k];
                        sbh += uu * inv_sq[k];
                    }
                    B_mat[r * f + c] = B_mat[c * f + r] = sb;
                    B_half[r * f + c] = B_half[c * f + r] = sbh;
                }
            }

            // V_g = B_mat * Q_c^T (f x q), V_mod = V_g^T * M_mod * V_g (q x q) in orthonormal rowspace
            for (size_t i = 0; i < f; ++i) {
                for (size_t r = 0; r < q; ++r) {
                    double s = 0.0;
                    for (size_t j = 0; j < f; ++j) s += B_mat[i * f + j] * c_use[r * f + j];
                    V_g[i * q + r] = s;
                }
            }
            for (size_t i = 0; i < f; ++i) {
                for (size_t r = 0; r < q; ++r) {
                    double s = 0.0;
                    for (size_t j = 0; j < f; ++j) s += M_mod[i * f + j] * V_g[j * q + r];
                    tmp_fq[i * q + r] = s;
                }
            }
            for (size_t r = 0; r < q; ++r) {
                for (size_t c = r; c < q; ++c) {
                    double s = 0.0;
                    for (size_t i = 0; i < f; ++i) s += V_g[i * q + r] * tmp_fq[i * q + c];
                    V_mod[r * q + c] = V_mod[c * q + r] = s;
                }
                if (V_mod[r * q + r] < 1e-18) V_mod[r * q + r] = 1e-18;
            }

            // Contrast null-space check (on orthonormal Q_c)
            double c_null2 = 0.0;
            for (size_t r = 0; r < q; ++r) {
                for (size_t k = 0; k < f; ++k) {
                    if (!pos_h[k]) {
                        double s = 0.0;
                        for (size_t j = 0; j < f; ++j) s += c_use[r * f + j] * U_h[j * f + k];
                        c_null2 += s * s;
                    }
                }
            }
            bool rep_g = c_full_rank && (design_rep != 0) && (d_max > 1e-30) && (c_null2 <= 1e-14 * c_use_norm2);

            // Vw = Q_c * B_half (q x f), Omega = Vw * Vw^T (q x q)
            for (size_t r = 0; r < q; ++r) {
                for (size_t j = 0; j < f; ++j) {
                    double s = 0.0;
                    for (size_t k = 0; k < f; ++k) s += c_use[r * f + k] * B_half[k * f + j];
                    Vw[r * f + j] = s;
                }
            }
            for (size_t r = 0; r < q; ++r) {
                for (size_t c = r; c < q; ++c) {
                    double s = 0.0;
                    for (size_t j = 0; j < f; ++j) s += Vw[r * f + j] * Vw[c * f + j];
                    Omega[r * q + c] = Omega[c * q + r] = s;
                }
            }
            symmetric_eigh(Omega.data(), q, eigh_work, eo, U_o);
            double eo_min = eo[0], eo_max = eo[0];
            for (size_t r = 1; r < q; ++r) {
                eo_min = std::min(eo_min, eo[r]);
                eo_max = std::max(eo_max, eo[r]);
            }
            rep_g = rep_g && (eo_min > 1e-12 * std::max(eo_max, 1e-30)) && (eo_min > 1e-30);
            const double eo_floor = 1e-12 * std::max(eo_max, 1e-300);
            for (size_t r = 0; r < q; ++r) {
                for (size_t c = r; c < q; ++c) {
                    double s = 0.0;
                    for (size_t k = 0; k < q; ++k) {
                        const double inv_sk = 1.0 / std::sqrt(std::max(eo[k], eo_floor));
                        s += U_o[r * q + k] * inv_sk * U_o[c * q + k];
                    }
                    Om_ih[r * q + c] = Om_ih[c * q + r] = s;
                }
            }
            // Vtw = Om_ih * Vw (q x f)
            for (size_t r = 0; r < q; ++r) {
                for (size_t j = 0; j < f; ++j) {
                    double s = 0.0;
                    for (size_t k = 0; k < q; ++k) s += Om_ih[r * q + k] * Vw[k * f + j];
                    Vtw[r * f + j] = s;
                }
            }

            // 4. Per-cluster Bell-McCaffrey CR2 & Pustejovsky-Tipton HTZ accumulation
            std::fill(V_sand.begin(), V_sand.end(), 0.0);
            std::fill(E_V.begin(), E_V.end(), 0.0);
            std::fill(G4_mat.begin(), G4_mat.end(), 0.0);
            double diag_part = 0.0;
            size_t n_active_cl = 0;

            for (size_t p = 0; p < p_clusters; ++p) {
                const double* gp = g_cl.data() + p * f;
                const double* mp = M_cl.data() + p * f * f;

                // S_p = B_half * M_p * B_half
                for (size_t r = 0; r < f; ++r) {
                    for (size_t c = 0; c < f; ++c) {
                        double s = 0.0;
                        for (size_t k = 0; k < f; ++k) s += B_half[r * f + k] * mp[k * f + c];
                        tmp_ff[r * f + c] = s;
                    }
                }
                for (size_t r = 0; r < f; ++r) {
                    for (size_t c = r; c < f; ++c) {
                        double s = 0.0;
                        for (size_t k = 0; k < f; ++k) s += tmp_ff[r * f + k] * B_half[k * f + c];
                        S_p[r * f + c] = S_p[c * f + r] = s;
                    }
                }
                symmetric_eigh(S_p.data(), f, eigh_work, lam_p, Q_p);
                double lam_max_p = lam_p[0];
                for (size_t i = 1; i < f; ++i) lam_max_p = std::max(lam_max_p, lam_p[i]);
                const bool has_w = (lam_max_p > 1e-12);

                // bg_p = B_half * g_p
                for (size_t r = 0; r < f; ++r) {
                    double s = 0.0;
                    for (size_t j = 0; j < f; ++j) s += B_half[r * f + j] * gp[j];
                    bg_p[r] = s;
                }
                // vt = Vtw * Q_p (q x f), vw_t = Vw * Q_p (q x f)
                for (size_t r = 0; r < q; ++r) {
                    for (size_t i = 0; i < f; ++i) {
                        double sv = 0.0, sw = 0.0;
                        for (size_t j = 0; j < f; ++j) {
                            const double qji = Q_p[j * f + i];
                            sv += Vtw[r * f + j] * qji;
                            sw += Vw[r * f + j] * qji;
                        }
                        vt[r * f + i] = sv;
                        vw_t[r * f + i] = sw;
                    }
                }
                // bg_t = Q_p^T * bg_p (f)
                for (size_t i = 0; i < f; ++i) {
                    double s = 0.0;
                    for (size_t j = 0; j < f; ++j) s += Q_p[j * f + i] * bg_p[j];
                    bg_t[i] = s;
                }

                double proj_unit_sq = 0.0;
                double cl_info = 0.0;
                for (size_t i = 0; i < f; ++i) {
                    const double lp = lam_p[i];
                    is_unit[i] = (lp >= 1.0 - 1e-6) ? 1 : 0;
                    const double lp_pos = std::max(lp, 0.0);
                    double vt_col2 = 0.0;
                    for (size_t r = 0; r < q; ++r) {
                        const double vri = vt[r * f + i];
                        vt_col2 += vri * vri;
                    }
                    if (is_unit[i]) proj_unit_sq += vt_col2;
                    cl_info += lp_pos * vt_col2;
                    lj[i] = std::clamp(lp, 0.0, 1.0 - 1e-12);
                    inv_s[i] = is_unit[i] ? 0.0 : (1.0 / std::sqrt(1.0 - lj[i]));
                }
                if (has_w && proj_unit_sq > 1e-8 * static_cast<double>(q)) rep_g = false;
                if (has_w && cl_info > 1e-30 * static_cast<double>(q)) ++n_active_cl;

                for (size_t r = 0; r < q; ++r) {
                    double s = 0.0;
                    if (has_w) {
                        for (size_t i = 0; i < f; ++i) s += vw_t[r * f + i] * (inv_s[i] * bg_t[i]);
                    } else {
                        for (size_t j = 0; j < f; ++j) s += Vw[r * f + j] * bg_p[j];
                    }
                    z_p[r] = s;
                }
                if (out_z_cluster) {
                    double* z_dst = out_z_cluster + (g * p_clusters + p) * q;
                    for (size_t r = 0; r < q; ++r) {
                        double sz = 0.0;
                        for (size_t k = 0; k < q; ++k) sz += T_c[r * q + k] * z_p[k];
                        z_dst[r] = sz;
                    }
                }
                for (size_t r = 0; r < q; ++r) {
                    for (size_t c = r; c < q; ++c) {
                        V_sand[r * q + c] += z_p[r] * z_p[c];
                    }
                }

                if (has_w) {
                    // Exact cancellation-free diagonal cluster block:
                    // G_pp = M_htz - DtD_p = sum_{!is_unit[i]} lj[i] * vt[:,i] vt[:,i]^T
                    double trG = 0.0, sumG2 = 0.0;
                    for (size_t r = 0; r < q; ++r) {
                        for (size_t c = r; c < q; ++c) {
                            double sg = 0.0;
                            for (size_t i = 0; i < f; ++i) {
                                if (!is_unit[i]) sg += lj[i] * vt[r * f + i] * vt[c * f + i];
                            }
                            G_pp[r * q + c] = G_pp[c * q + r] = sg;
                            E_V[r * q + c] += sg;
                            if (c != r) E_V[c * q + r] += sg;
                        }
                    }
                    for (size_t r = 0; r < q; ++r) {
                        trG += G_pp[r * q + r];
                        for (size_t c = 0; c < q; ++c) {
                            const double gv = G_pp[r * q + c];
                            sumG2 += gv * gv;
                        }
                    }

                    for (size_t r = 0; r < q; ++r) {
                        for (size_t i = 0; i < f; ++i) {
                            const double ai = inv_s[i] * vt[r * f + i];
                            a_t[r * f + i] = ai;
                            b_t[r * f + i] = lj[i] * ai;
                        }
                    }
                    // D_p = Q_p * b_t^T (f x q) -> flat length fq
                    for (size_t fi = 0; fi < f; ++fi) {
                        for (size_t r = 0; r < q; ++r) {
                            double s = 0.0;
                            for (size_t i = 0; i < f; ++i) s += Q_p[fi * f + i] * b_t[r * f + i];
                            D_p[fi * q + r] = s;
                        }
                    }
                    if (use_direct_htz) {
                        diag_part += trG * trG + sumG2;
                        has_w_cl[p] = 1;
                        std::memcpy(D_all.data() + p * fq, D_p.data(), fq * sizeof(double));
                    } else {
                        double trM = 0.0, trDtD = 0.0, sumM2 = 0.0, sumMD = 0.0;
                        for (size_t r = 0; r < q; ++r) {
                            for (size_t c = r; c < q; ++c) {
                                double sm = 0.0, sd = 0.0;
                                for (size_t i = 0; i < f; ++i) {
                                    sm += a_t[r * f + i] * b_t[c * f + i];
                                    sd += b_t[r * f + i] * b_t[c * f + i];
                                }
                                M_htz[r * q + c] = M_htz[c * q + r] = sm;
                                DtD_p[r * q + c] = DtD_p[c * q + r] = sd;
                            }
                        }
                        for (size_t r = 0; r < q; ++r) {
                            trM += M_htz[r * q + r];
                            trDtD += DtD_p[r * q + r];
                            for (size_t c = 0; c < q; ++c) {
                                const double mv = M_htz[r * q + c];
                                sumM2 += mv * mv;
                                sumMD += mv * DtD_p[r * q + c];
                            }
                        }
                        diag_part += trM * trM - 2.0 * trM * trDtD + sumM2 - 2.0 * sumMD;
                        for (size_t u = 0; u < fq; ++u) {
                            const double du = D_p[u];
                            for (size_t v = u; v < fq; ++v) {
                                G4_mat[u * fq + v] += du * D_p[v];
                            }
                        }
                    }
                } else if (use_direct_htz) {
                    has_w_cl[p] = 0;
                }
            }

            // Mirror upper triangles of V_sand (and G4_mat when P > 256)
            for (size_t r = 0; r < q; ++r) {
                for (size_t c = 0; c < r; ++c) V_sand[r * q + c] = V_sand[c * q + r];
            }

            // HTZ Frobenius trace terms
            double S_htz = 0.0;
            if (use_direct_htz) {
                double off_part = 0.0;
                for (size_t p1 = 0; p1 < p_clusters; ++p1) {
                    if (!has_w_cl[p1]) continue;
                    const double* D1 = D_all.data() + p1 * fq;
                    for (size_t p2 = p1 + 1; p2 < p_clusters; ++p2) {
                        if (!has_w_cl[p2]) continue;
                        const double* D2 = D_all.data() + p2 * fq;
                        for (size_t r = 0; r < q; ++r) {
                            for (size_t c = 0; c < q; ++c) {
                                double sc = 0.0;
                                for (size_t fi = 0; fi < f; ++fi) {
                                    sc += D1[fi * q + r] * D2[fi * q + c];
                                }
                                C_pp[r * q + c] = sc;
                            }
                        }
                        double trC = 0.0, trC2 = 0.0;
                        for (size_t r = 0; r < q; ++r) {
                            trC += C_pp[r * q + r];
                            for (size_t c = 0; c < q; ++c) {
                                trC2 += C_pp[r * q + c] * C_pp[c * q + r];
                            }
                        }
                        off_part += 2.0 * (trC * trC + trC2);
                    }
                }
                S_htz = std::max(diag_part + off_part, 0.0);
            } else {
                for (size_t u = 0; u < fq; ++u) {
                    for (size_t v = 0; v < u; ++v) G4_mat[u * fq + v] = G4_mat[v * fq + u];
                }
                double cross_1 = 0.0, cross_2 = 0.0;
                for (size_t f1 = 0; f1 < f; ++f1) {
                    for (size_t q1 = 0; q1 < q; ++q1) {
                        const size_t u = f1 * q + q1;
                        for (size_t f2 = 0; f2 < f; ++f2) {
                            for (size_t q2 = 0; q2 < q; ++q2) {
                                const double g1 = G4_mat[u * fq + (f2 * q + q2)];
                                const double g2 = G4_mat[(f1 * q + q2) * fq + (f2 * q + q1)];
                                cross_1 += g1 * g1;
                                cross_2 += g1 * g2;
                            }
                        }
                    }
                }
                S_htz = std::max(diag_part + cross_1 + cross_2, 0.0);
            }
            double tr_EV = 0.0, tr_EV2 = 0.0;
            for (size_t r = 0; r < q; ++r) {
                tr_EV += E_V[r * q + r];
                for (size_t c = 0; c < q; ++c) tr_EV2 += E_V[r * q + c] * E_V[r * q + c];
            }
            const double num_htz = tr_EV * tr_EV + tr_EV2;
            const double eta_raw = (num_htz > 1e-30 && S_htz > 1e-30)
                ? (num_htz / std::max(S_htz, 1e-30))
                : 0.0;

            const double qf = static_cast<double>(q);
            rep_g = rep_g && (n_active_cl >= q + 1) && (eta_raw >= qf - 1e-5);
            const double eta_cap = std::max(qf, static_cast<double>(p_clusters > 0 ? p_clusters - 1 : 0));
            const double eta_eff = rep_g ? std::clamp(eta_raw, qf, eta_cap) : qf;

            // Floor V_sand at 1e-6 * V_mod in exact Loewner sense
            symmetric_eigh(V_mod.data(), q, eigh_work, ev_vm, U_vm);
            double vm_max = ev_vm[0];
            for (size_t r = 1; r < q; ++r) vm_max = std::max(vm_max, ev_vm[r]);
            const double vm_floor = 1e-12 * std::max(vm_max, 1e-300);
            for (size_t r = 0; r < q; ++r) {
                for (size_t c = r; c < q; ++c) {
                    double ssq = 0.0, sih = 0.0;
                    for (size_t k = 0; k < q; ++k) {
                        const double es = std::max(ev_vm[k], vm_floor);
                        const double sqk = std::sqrt(es);
                        const double uprod = U_vm[r * q + k] * U_vm[c * q + k];
                        ssq += uprod * sqk;
                        sih += uprod / sqk;
                    }
                    V_mod_sq[r * q + c] = V_mod_sq[c * q + r] = ssq;
                    V_mod_ih[r * q + c] = V_mod_ih[c * q + r] = sih;
                }
            }
            for (size_t r = 0; r < q; ++r) {
                for (size_t c = 0; c < q; ++c) {
                    double s = 0.0;
                    for (size_t k = 0; k < q; ++k) s += V_mod_ih[r * q + k] * V_sand[k * q + c];
                    tmp_qq[r * q + c] = s;
                }
            }
            for (size_t r = 0; r < q; ++r) {
                for (size_t c = r; c < q; ++c) {
                    double s = 0.0;
                    for (size_t k = 0; k < q; ++k) s += tmp_qq[r * q + k] * V_mod_ih[k * q + c];
                    S_wh[r * q + c] = S_wh[c * q + r] = s;
                }
            }
            symmetric_eigh(S_wh.data(), q, eigh_work, lam_s, U_s);
            for (size_t k = 0; k < q; ++k) lam_s[k] = std::max(lam_s[k], 1e-6);
            for (size_t r = 0; r < q; ++r) {
                for (size_t k = 0; k < q; ++k) {
                    double s = 0.0;
                    for (size_t j = 0; j < q; ++j) s += V_mod_sq[r * q + j] * U_s[j * q + k];
                    T_s[r * q + k] = s;
                }
            }
            // Reconstruct floored V_sand in Q_c coordinates, then transform back to physical C = T_c * Q_c
            for (size_t r = 0; r < q; ++r) {
                for (size_t c = r; c < q; ++c) {
                    double s = 0.0;
                    for (size_t k = 0; k < q; ++k) s += T_s[r * q + k] * lam_s[k] * T_s[c * q + k];
                    V_sand[r * q + c] = V_sand[c * q + r] = s;
                }
            }
            double* vs_out = out_v_sand + g * q * q;
            double* vm_out = out_v_mod + g * q * q;
            for (size_t r = 0; r < q; ++r) {
                for (size_t c = 0; c < q; ++c) {
                    double ss = 0.0, sm = 0.0;
                    for (size_t k = 0; k < q; ++k) {
                        const double trk = T_c[r * q + k];
                        ss += trk * V_sand[k * q + c];
                        sm += trk * V_mod[k * q + c];
                    }
                    tmp_qq[r * q + c] = ss;
                    S_wh[r * q + c] = sm;
                }
            }
            for (size_t r = 0; r < q; ++r) {
                for (size_t c = r; c < q; ++c) {
                    double ss = 0.0, sm = 0.0;
                    for (size_t k = 0; k < q; ++k) {
                        const double tck = T_c[c * q + k];
                        ss += tmp_qq[r * q + k] * tck;
                        sm += S_wh[r * q + k] * tck;
                    }
                    vs_out[r * q + c] = vs_out[c * q + r] = ss;
                    vm_out[r * q + c] = vm_out[c * q + r] = sm;
                }
            }
            out_eta_raw[g] = eta_eff;
            out_rep[g] = rep_g ? 1 : 0;
        }
    }
    return 0;
}

}  // extern "C"

// =============================================================================
// Spec 08.4: Out-of-Core Streaming 100M-Cell Atlas Chunk Accumulators
// =============================================================================

#include <atomic>
#include <climits>
#include <memory>
#include <mutex>

namespace quickmaffs_spec084 {

struct CachedLutEntry {
    double c_val;
    bool enabled;
    std::shared_ptr<const HuberMomentLut> lut;
};

static std::shared_ptr<const HuberMomentLut> get_cached_lut(double c_val, bool use_lut, int eff_threads) {
    static std::mutex mu;
    static std::vector<CachedLutEntry> cache;
    const bool en = use_lut && std::isfinite(c_val) && c_val > 0.0 && c_val < 1e6;
    const double key_c = (std::isfinite(c_val) && c_val > 0.0) ? c_val : 1.8;
    {
        std::lock_guard<std::mutex> lock(mu);
        for (const auto& entry : cache) {
            if (entry.enabled == en && entry.c_val == key_c) {
                return entry.lut;
            }
        }
    }
    auto built = std::make_shared<const HuberMomentLut>(key_c, en, eff_threads);
    {
        std::lock_guard<std::mutex> lock(mu);
        for (const auto& entry : cache) {
            if (entry.enabled == en && entry.c_val == key_c) {
                return entry.lut;
            }
        }
        if (cache.size() >= 8) {
            cache.erase(cache.begin());
        }
        cache.push_back(CachedLutEntry{key_c, en, built});
    }
    return built;
}

static inline int resolve_threads(size_t n_threads, size_t max_work_items = 0) {
    int t = resolve_omp_threads(n_threads);
    if (max_work_items > 0) {
        const int cap = static_cast<int>(std::min<size_t>(max_work_items, static_cast<size_t>(INT_MAX)));
        t = std::max(1, std::min(t, cap));
    }
    return t;
}

}  // namespace quickmaffs_spec084

extern "C" {

int quickmaffs_csr_irls_chunk_accum_f64(
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x_ptr,
    const double* log_offset_ptr,
    const double* obs_weights_ptr,
    const int32_t* groups_ptr,
    const double* beta_ptr,
    const double* phi_ptr,
    const uint8_t* active_mask_ptr,
    size_t g_count,
    size_t n_cells,
    size_t f,
    size_t k_groups,
    double c_huber,
    int fast_moments,
    size_t n_threads,
    double* h_acc,
    double* g_acc,
    double* sum_mu2_acc,
    double* sum_resid2_minus_mu_acc,
    double* sum_mu_acc,
    int64_t* n_nz_acc
) {
    if (!indptr || !x_ptr || !log_offset_ptr || !beta_ptr || !phi_ptr || !h_acc || !g_acc) {
        return -1;
    }
    if (f == 0 || k_groups == 0) return -1;
    if (std::isnan(c_huber) || c_huber <= 0.0) return -1;
    if (g_count == 0 || n_cells == 0) return 0;

    const int rc = validate_csr(indptr, indices, data, g_count, n_cells);
    if (rc != 0) return rc;
    if (groups_ptr) {
        for (size_t i = 0; i < n_cells; ++i) {
            if (groups_ptr[i] < 0 || static_cast<size_t>(groups_ptr[i]) >= k_groups) {
                return -4;
            }
        }
    }

    const int eff_threads = quickmaffs_spec084::resolve_threads(n_threads, g_count);
    const bool finite_c = std::isfinite(c_huber);
    const bool use_lut = (fast_moments != 0);
    const bool want_moments = (sum_mu2_acc != nullptr) || (sum_resid2_minus_mu_acc != nullptr) || (sum_mu_acc != nullptr);
    auto lut_huber = quickmaffs_spec084::get_cached_lut(c_huber, use_lut && finite_c, eff_threads);

    std::atomic<bool> alloc_failed{false};
#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
#endif
    {
        bool thread_ok = true;
        std::vector<double> y_row;
        std::vector<uint8_t> seen;
        std::vector<int32_t> touched;
        std::vector<double> grad_loc;
        std::vector<double> hess_loc;
        std::vector<double> inv_phi_g;
        std::vector<double> smu_loc;
        std::vector<double> smu2_loc;
        std::vector<double> sres_loc;
        try {
            y_row.assign(n_cells, 0.0);
            seen.assign(n_cells, 0);
            touched.reserve(std::min<size_t>(n_cells, 1024));
            grad_loc.resize(f);
            hess_loc.resize(f * f);
            inv_phi_g.resize(k_groups);
            if (want_moments) {
                smu_loc.resize(k_groups);
                smu2_loc.resize(k_groups);
                sres_loc.resize(k_groups);
            }
        } catch (...) {
            thread_ok = false;
            alloc_failed.store(true, std::memory_order_relaxed);
        }

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t g = 0; g < g_count; ++g) {
            if (!thread_ok || alloc_failed.load(std::memory_order_relaxed)) continue;
            if (active_mask_ptr && !active_mask_ptr[g]) continue;

            try {
            scatter_csr_row(indptr, indices, data, g, n_cells, y_row.data(), seen.data(), touched);
            if (n_nz_acc) {
                int64_t nnz_g = 0;
                for (int32_t col : touched) {
                    if (y_row[static_cast<size_t>(col)] > 0.0) ++nnz_g;
                }
                n_nz_acc[g] += nnz_g;
            }

            const double* b_g = beta_ptr + g * f;
            const double* phi_g = phi_ptr + g * k_groups;
            for (size_t k = 0; k < k_groups; ++k) {
                inv_phi_g[k] = (phi_g[k] > 0.0) ? (1.0 / phi_g[k]) : 0.0;
            }

            std::fill(grad_loc.begin(), grad_loc.end(), 0.0);
            std::fill(hess_loc.begin(), hess_loc.end(), 0.0);
            if (want_moments) {
                std::fill(smu_loc.begin(), smu_loc.end(), 0.0);
                std::fill(smu2_loc.begin(), smu2_loc.end(), 0.0);
                std::fill(sres_loc.begin(), sres_loc.end(), 0.0);
            }

            for (size_t i = 0; i < n_cells; ++i) {
                const double* xi = x_ptr + i * f;
                double eta = log_offset_ptr[i];
                for (size_t j = 0; j < f; ++j) eta += b_g[j] * xi[j];
                const double mui = std::exp(std::clamp(eta, -20.0, 40.0));
                const size_t gk = groups_ptr ? static_cast<size_t>(groups_ptr[i]) : 0;
                const double phii = phi_g[gk];
                const double swi = obs_weights_ptr ? obs_weights_ptr[i] : 1.0;
                const double yi = std::max(y_row[i], 0.0);

                double g_sc, bw;
                if (finite_c && use_lut) {
                    const double pm = phii * mui;
                    const double denom_nb = 1.0 + pm;
                    const double inv_denom_nb = 1.0 / denom_nb;
                    const double v_nb = mui * denom_nb;
                    const double sd_nb = std::sqrt(v_nb);
                    const double inv_sd_nb = 1.0 / sd_nb;
                    double a_i, m_i;
                    lut_huber->eval_am_precomp(
                        mui, phii, inv_phi_g[gk], pm, inv_denom_nb, v_nb, sd_nb, inv_sd_nb, a_i, m_i);
                    const double r_nb = (yi - mui) * inv_sd_nb;
                    const double psi_adj = std::clamp(r_nb, -c_huber, c_huber) - a_i;
                    const double m_val = std::max(m_i, 1e-8);
                    g_sc = swi * (mui * inv_sd_nb) * psi_adj;
                    bw = swi * (mui * inv_denom_nb) * m_val;
                } else if (finite_c) {
                    const double v_nb = mui + phii * mui * mui;
                    const double sd_nb = std::sqrt(v_nb);
                    double a_i, m_i, q2_i;
                    nb_huber_moments_scalar(mui, phii, c_huber, a_i, m_i, q2_i, false);
                    const double r_nb = (yi - mui) / sd_nb;
                    const double psi_adj = std::clamp(r_nb, -c_huber, c_huber) - a_i;
                    const double m_val = std::max(m_i, 1e-8);
                    g_sc = swi * (mui / sd_nb) * psi_adj;
                    bw = swi * (mui * mui / v_nb) * m_val;
                } else {
                    const double inv_fac = swi / (1.0 + phii * mui);
                    g_sc = (yi - mui) * inv_fac;
                    bw = mui * inv_fac;
                }

                for (size_t r = 0; r < f; ++r) {
                    const double xir = xi[r];
                    grad_loc[r] += g_sc * xir;
                    const double bwr = bw * xir;
                    double* h_row = hess_loc.data() + r * f;
                    for (size_t c = r; c < f; ++c) {
                        h_row[c] += bwr * xi[c];
                    }
                }

                if (want_moments) {
                    const double dy = yi - mui;
                    smu_loc[gk] += mui;
                    smu2_loc[gk] += mui * mui;
                    sres_loc[gk] += dy * dy - mui;
                }
            }

            double* g_dst = g_acc + g * f;
            double* h_dst = h_acc + g * f * f;
            for (size_t r = 0; r < f; ++r) {
                g_dst[r] += grad_loc[r];
                h_dst[r * f + r] += hess_loc[r * f + r];
                for (size_t c = r + 1; c < f; ++c) {
                    const double hv = hess_loc[r * f + c];
                    h_dst[r * f + c] += hv;
                    h_dst[c * f + r] += hv;
                }
            }
            if (want_moments) {
                for (size_t k = 0; k < k_groups; ++k) {
                    const size_t idx = g * k_groups + k;
                    if (sum_mu_acc) sum_mu_acc[idx] += smu_loc[k];
                    if (sum_mu2_acc) sum_mu2_acc[idx] += smu2_loc[k];
                    if (sum_resid2_minus_mu_acc) sum_resid2_minus_mu_acc[idx] += sres_loc[k];
                }
            }
            clear_csr_row(y_row.data(), seen.data(), touched);
            } catch (...) {
                clear_csr_row(y_row.data(), seen.data(), touched);
                thread_ok = false;
                alloc_failed.store(true, std::memory_order_relaxed);
            }
        }
    }
    return alloc_failed.load(std::memory_order_relaxed) ? -5 : 0;
}

int quickmaffs_csr_disp_chunk_accum_f64(
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x_ptr,
    const double* log_offset_ptr,
    const double* obs_weights_ptr,
    const double* hat_h_fixed_ptr,
    const int32_t* groups_ptr,
    const double* beta_ptr,
    const double* phi_prev_ptr,
    const double* b_inv_ptr,
    const double* phi_cands_ptr,
    const uint8_t* active_mask_ptr,
    size_t g_count,
    size_t n_cells,
    size_t f,
    size_t k_groups,
    size_t m_cands,
    double c_huber,
    double c_disp,
    int fast_moments,
    size_t n_threads,
    double* u_acc,
    double* sum_mu_acc
) {
    if (!indptr || !x_ptr || !log_offset_ptr || !beta_ptr || !phi_cands_ptr || !u_acc) {
        return -1;
    }
    if (!hat_h_fixed_ptr && (!phi_prev_ptr || !b_inv_ptr)) return -1;
    if (f == 0 || k_groups == 0 || m_cands == 0) return -1;
    if (std::isnan(c_huber) || c_huber <= 0.0) return -1;
    if (!std::isfinite(c_disp) || c_disp <= 0.0) return -1;
    if (g_count == 0 || n_cells == 0) return 0;

    const int rc = validate_csr(indptr, indices, data, g_count, n_cells);
    if (rc != 0) return rc;
    if (groups_ptr) {
        for (size_t i = 0; i < n_cells; ++i) {
            if (groups_ptr[i] < 0 || static_cast<size_t>(groups_ptr[i]) >= k_groups) {
                return -4;
            }
        }
    }

    const int eff_threads = quickmaffs_spec084::resolve_threads(n_threads, g_count);
    const bool finite_c = std::isfinite(c_huber);
    const bool use_lut = (fast_moments != 0);
    auto lut_disp = quickmaffs_spec084::get_cached_lut(c_disp, use_lut, eff_threads);
    auto lut_huber = (!hat_h_fixed_ptr && finite_c)
        ? quickmaffs_spec084::get_cached_lut(c_huber, use_lut, eff_threads)
        : std::shared_ptr<const HuberMomentLut>();

    std::atomic<bool> alloc_failed{false};
#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
#endif
    {
        bool thread_ok = true;
        const size_t km = k_groups * m_cands;
        std::vector<double> y_row;
        std::vector<uint8_t> seen;
        std::vector<int32_t> touched;
        std::vector<double> u_loc;
        std::vector<double> smu_loc;
        std::vector<double> inv_phi_prev;
        std::vector<double> inv_phi_c;
        std::vector<uint8_t> p_in_lut;
        std::vector<size_t> ip_arr;
        std::vector<double> fv_arr;
        try {
            y_row.assign(n_cells, 0.0);
            seen.assign(n_cells, 0);
            touched.reserve(std::min<size_t>(n_cells, 1024));
            u_loc.resize(km);
            smu_loc.resize(k_groups);
            inv_phi_prev.resize(k_groups);
            inv_phi_c.resize(km);
            p_in_lut.resize(km);
            ip_arr.resize(km);
            fv_arr.resize(km);
        } catch (...) {
            thread_ok = false;
            alloc_failed.store(true, std::memory_order_relaxed);
        }

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t g = 0; g < g_count; ++g) {
            if (!thread_ok || alloc_failed.load(std::memory_order_relaxed)) continue;
            bool any_act = (active_mask_ptr == nullptr);
            if (!any_act) {
                for (size_t k = 0; k < k_groups; ++k) {
                    if (active_mask_ptr[g * k_groups + k]) {
                        any_act = true;
                        break;
                    }
                }
            }
            if (!any_act) continue;

            try {
            scatter_csr_row(indptr, indices, data, g, n_cells, y_row.data(), seen.data(), touched);
            const double* b_g = beta_ptr + g * f;
            const double* phi_prev_g = phi_prev_ptr ? (phi_prev_ptr + g * k_groups) : nullptr;
            const double* b_inv_g = b_inv_ptr ? (b_inv_ptr + g * f * f) : nullptr;
            const double* cands_g = phi_cands_ptr + g * km;

            if (phi_prev_g) {
                for (size_t k = 0; k < k_groups; ++k) {
                    inv_phi_prev[k] = (phi_prev_g[k] > 0.0) ? (1.0 / phi_prev_g[k]) : 0.0;
                }
            }
            for (size_t idx = 0; idx < km; ++idx) {
                const double pv = cands_g[idx];
                inv_phi_c[idx] = (pv > 0.0) ? (1.0 / pv) : 0.0;
                size_t ip = 0;
                double fv = 0.0;
                const bool ok_p = use_lut && lut_disp->precompute_p(pv, ip, fv);
                p_in_lut[idx] = ok_p ? 1 : 0;
                ip_arr[idx] = ip;
                fv_arr[idx] = fv;
            }

            std::fill(u_loc.begin(), u_loc.end(), 0.0);
            std::fill(smu_loc.begin(), smu_loc.end(), 0.0);

            for (size_t i = 0; i < n_cells; ++i) {
                const size_t gk = groups_ptr ? static_cast<size_t>(groups_ptr[i]) : 0;
                if (active_mask_ptr && !active_mask_ptr[g * k_groups + gk]) continue;

                const double* xi = x_ptr + i * f;
                double eta = log_offset_ptr[i];
                for (size_t j = 0; j < f; ++j) eta += b_g[j] * xi[j];
                const double mui_raw = std::exp(std::clamp(eta, -20.0, 40.0));

                double hi = 0.0;
                if (hat_h_fixed_ptr) {
                    hi = std::clamp(hat_h_fixed_ptr[i], 0.0, 0.75);
                } else {
                    const double phip = phi_prev_g[gk];
                    const double v_nb = mui_raw + phip * mui_raw * mui_raw;
                    double m_val = 1.0;
                    if (finite_c) {
                        if (use_lut) {
                            const double pm = phip * mui_raw;
                            const double inv_den = 1.0 / (1.0 + pm);
                            const double sd_nb = std::sqrt(v_nb);
                            m_val = std::max(
                                lut_huber->eval_m_precomp(
                                    mui_raw, phip, inv_phi_prev[gk], pm, inv_den, v_nb, sd_nb, 1.0 / sd_nb),
                                1e-8);
                        } else {
                            double a_i, m_i, q2_i;
                            nb_huber_moments_scalar(mui_raw, phip, c_huber, a_i, m_i, q2_i, false);
                            m_val = std::max(m_i, 1e-8);
                        }
                    }
                    const double swi = obs_weights_ptr ? obs_weights_ptr[i] : 1.0;
                    const double bwi = swi * (mui_raw * mui_raw / v_nb) * m_val;
                    double qf = 0.0;
                    for (size_t r = 0; r < f; ++r) {
                        double bxr = 0.0;
                        const double* brow = b_inv_g + r * f;
                        for (size_t c = 0; c < f; ++c) bxr += brow[c] * xi[c];
                        qf += xi[r] * bxr;
                    }
                    hi = std::clamp(bwi * qf, 0.0, 0.75);
                }

                const double yi = std::max(y_row[i], 0.0);
                const double mui = std::max(mui_raw, 1e-6);
                const double inv_mu = 1.0 / mui;
                const double ci = disp_c_eff(mui, c_disp);
                const double c2 = ci * ci;
                const double dy = yi - mui;
                const double num2 = (dy * dy) / std::max(1.0 - hi, 0.25);
                smu_loc[gk] += mui;

                size_t iu = 0;
                double fu = 0.0;
                const bool u_in_lut = use_lut && (ci == c_disp) && lut_disp->precompute_u(mui, iu, fu);
                const size_t base = gk * m_cands;

                for (size_t m = 0; m < m_cands; ++m) {
                    const size_t midx = base + m;
                    const double phi_val = cands_g[midx];
                    const double pm = phi_val * mui;
                    const double denom = 1.0 + pm;
                    const double inv_denom = 1.0 / denom;
                    const double inv_v = inv_denom * inv_mu;
                    const double r2_clip = std::min(num2 * inv_v, c2);
                    double q2_t;
                    if (u_in_lut && p_in_lut[midx]) {
                        q2_t = lut_disp->eval_q2_cached(iu, fu, ip_arr[midx], fv_arr[midx]);
                    } else if (use_lut) {
                        const double sd = std::sqrt(mui * denom);
                        q2_t = nb_huber_q2_precomp(
                            mui, phi_val, inv_phi_c[midx], ci, c2, pm, inv_denom, sd, inv_v);
                    } else {
                        double a_t, m_t;
                        nb_huber_moments_scalar(mui, phi_val, ci, a_t, m_t, q2_t, false);
                    }
                    u_loc[midx] += r2_clip - q2_t;
                }
            }

            double* u_dst = u_acc + g * km;
            for (size_t k = 0; k < k_groups; ++k) {
                if (active_mask_ptr && !active_mask_ptr[g * k_groups + k]) continue;
                if (sum_mu_acc) sum_mu_acc[g * k_groups + k] += smu_loc[k];
                const size_t base = k * m_cands;
                for (size_t m = 0; m < m_cands; ++m) {
                    u_dst[base + m] += u_loc[base + m];
                }
            }
            clear_csr_row(y_row.data(), seen.data(), touched);
            } catch (...) {
                clear_csr_row(y_row.data(), seen.data(), touched);
                thread_ok = false;
                alloc_failed.store(true, std::memory_order_relaxed);
            }
        }
    }
    return alloc_failed.load(std::memory_order_relaxed) ? -5 : 0;
}

int quickmaffs_csr_cr2_chunk_accum_f64(
    const int64_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x_ptr,
    const double* log_offset_ptr,
    const double* obs_weights_ptr,
    const int32_t* cluster_ids_ptr,
    const int32_t* groups_ptr,
    const double* group_n_total_ptr,
    const double* beta_ptr,
    const double* phi_ptr,
    const double* b_inv_ptr,
    const uint8_t* valid_mask_ptr,
    size_t g_count,
    size_t n_cells,
    size_t f,
    size_t p_clusters,
    size_t k_groups,
    double c_huber,
    double c_disp,
    int fast_moments,
    size_t n_threads,
    double* a_acc,
    double* score_acc,
    double* m_mod_acc,
    double* a_pois_acc,
    double* sum_mu_acc,
    double* min_mu_acc,
    uint8_t* within_range_acc,
    double* sb_abp_acc,
    double* sb_apb_acc,
    double* sb_hpp_nb_acc,
    double* sb_hpp_emp_acc,
    double* sb_sum_psi_acc,
    double* sb_cl_psi_acc,
    double* sb_gsum_acc,
    double* sb_hh_dwp_acc,
    double* sb_mbw_dwp_acc,
    double* sb_hh_dwe_x_acc,
    double* sb_tbw_dwe_acc
) {
    if (!indptr || !x_ptr || !log_offset_ptr || !cluster_ids_ptr || !beta_ptr || !phi_ptr || !a_acc || !score_acc) {
        return -1;
    }
    if (f == 0 || p_clusters == 0 || k_groups == 0) return -1;
    if (std::isnan(c_huber) || c_huber <= 0.0) return -1;
    if (g_count == 0 || n_cells == 0) return 0;

    const int rc = validate_csr(indptr, indices, data, g_count, n_cells);
    if (rc != 0) return rc;
    for (size_t i = 0; i < n_cells; ++i) {
        if (cluster_ids_ptr[i] < 0 || static_cast<size_t>(cluster_ids_ptr[i]) >= p_clusters) {
            return -4;
        }
        if (groups_ptr && (groups_ptr[i] < 0 || static_cast<size_t>(groups_ptr[i]) >= k_groups)) {
            return -4;
        }
    }

    const int eff_threads = quickmaffs_spec084::resolve_threads(n_threads, g_count);
    const bool finite_c = std::isfinite(c_huber);
    const bool use_lut = (fast_moments != 0);
    const bool want_sb = finite_c && (b_inv_ptr != nullptr) && (group_n_total_ptr != nullptr) &&
                         (sb_abp_acc != nullptr) && (sb_apb_acc != nullptr) &&
                         (sb_hpp_nb_acc != nullptr) && (sb_hpp_emp_acc != nullptr) &&
                         (sb_sum_psi_acc != nullptr) && (sb_cl_psi_acc != nullptr) &&
                         (sb_gsum_acc != nullptr) && (sb_hh_dwp_acc != nullptr) &&
                         (sb_mbw_dwp_acc != nullptr) && (sb_hh_dwe_x_acc != nullptr);
    if (want_sb && (!std::isfinite(c_disp) || c_disp <= 0.0)) return -1;

    auto lut_huber = quickmaffs_spec084::get_cached_lut(c_huber, use_lut && finite_c, eff_threads);
    auto lut_disp = want_sb
        ? quickmaffs_spec084::get_cached_lut(c_disp, use_lut, eff_threads)
        : std::shared_ptr<const HuberMomentLut>();

    constexpr double SB_STEP = 1e-4;
    const double EXP_POS = std::exp(SB_STEP);
    const double EXP_NEG = std::exp(-SB_STEP);
    constexpr double INV_2STEP = 1.0 / (2.0 * SB_STEP);

    std::atomic<bool> alloc_failed{false};
#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
#endif
    {
        bool thread_ok = true;
        std::vector<double> y_row;
        std::vector<uint8_t> seen;
        std::vector<int32_t> touched;
        std::vector<double> bx_i;
        std::vector<double> p_hi_k, p_lo_k, inv_d2_k;
        std::vector<double> w_emp_k, w_nb_k, inv_nk_k;
        try {
            y_row.assign(n_cells, 0.0);
            seen.assign(n_cells, 0);
            touched.reserve(std::min<size_t>(n_cells, 1024));
            bx_i.resize(f);
            p_hi_k.resize(k_groups);
            p_lo_k.resize(k_groups);
            inv_d2_k.resize(k_groups);
            w_emp_k.resize(k_groups);
            w_nb_k.resize(k_groups);
            inv_nk_k.resize(k_groups);
        } catch (...) {
            thread_ok = false;
            alloc_failed.store(true, std::memory_order_relaxed);
        }

        auto log_weight = [&](double mu, double phi) -> double {
            double m = 1.0;
            if (use_lut) {
                const double pm = phi * mu;
                const double inv_den = 1.0 / (1.0 + pm);
                const double v_nb = mu * (1.0 + pm);
                const double sd_nb = std::sqrt(v_nb);
                const double inv_phi_l = (phi > 0.0) ? (1.0 / phi) : 0.0;
                m = lut_huber->eval_m_precomp(mu, phi, inv_phi_l, pm, inv_den, v_nb, sd_nb, 1.0 / sd_nb);
            } else {
                double a_u, q2_u;
                nb_huber_moments_scalar(mu, phi, c_huber, a_u, m, q2_u, false);
            }
            return std::log(mu * std::max(m, 1e-8) / (1.0 + mu * phi));
        };

        auto dispersion_q2 = [&](double mu, double phi, double cutoff) -> double {
            double a_u, m_u, q2_u;
            if (cutoff == c_disp) {
                lut_disp->eval(mu, phi, a_u, m_u, q2_u);
            } else {
                nb_huber_moments_scalar(mu, phi, cutoff, a_u, m_u, q2_u, use_lut);
            }
            return q2_u;
        };

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t g = 0; g < g_count; ++g) {
            if (!thread_ok || alloc_failed.load(std::memory_order_relaxed)) continue;
            if (valid_mask_ptr && !valid_mask_ptr[g]) continue;

            try {
            scatter_csr_row(indptr, indices, data, g, n_cells, y_row.data(), seen.data(), touched);
            const double* b_g = beta_ptr + g * f;
            const double* phi_g = phi_ptr + g * k_groups;
            const double* b_inv_g = b_inv_ptr ? (b_inv_ptr + g * f * f) : nullptr;

            double* a_g = a_acc + g * p_clusters * f * f;
            double* sc_g = score_acc + g * p_clusters * f;
            double* mmod_g = m_mod_acc ? (m_mod_acc + g * f * f) : nullptr;
            double* apois_g = a_pois_acc ? (a_pois_acc + g * f * f) : nullptr;

            if (want_sb) {
                for (size_t k = 0; k < k_groups; ++k) {
                    const double pk = phi_g[k];
                    const double dp = std::max(1e-3 * pk, 1e-5);
                    p_hi_k[k] = pk + dp;
                    p_lo_k[k] = std::max(pk - dp, 1e-6);
                    inv_d2_k[k] = 1.0 / (p_hi_k[k] - p_lo_k[k]);
                    const double nk = std::max(group_n_total_ptr[k], 1.0);
                    w_emp_k[k] = nk / (nk + 20.0);
                    w_nb_k[k] = 1.0 - w_emp_k[k];
                    inv_nk_k[k] = 1.0 / nk;
                }
            }

            double sum_mu_g = 0.0;
            double mn_mu_g = min_mu_acc ? min_mu_acc[g] : std::numeric_limits<double>::infinity();
            uint8_t wr_g = within_range_acc ? within_range_acc[g] : 1;

            for (size_t i = 0; i < n_cells; ++i) {
                const double* xi = x_ptr + i * f;
                double eta = log_offset_ptr[i];
                for (size_t j = 0; j < f; ++j) eta += b_g[j] * xi[j];
                if (eta > 40.0) wr_g = 0;
                const double mui = std::exp(std::clamp(eta, -20.0, 40.0));
                sum_mu_g += mui;

                const size_t p_idx = static_cast<size_t>(cluster_ids_ptr[i]);
                const size_t gk = groups_ptr ? static_cast<size_t>(groups_ptr[i]) : 0;
                const double phii = phi_g[gk];
                const double swi = obs_weights_ptr ? obs_weights_ptr[i] : 1.0;
                const double yi = std::max(y_row[i], 0.0);

                const double denom_p = 1.0 + phii * mui;
                const double v_nb = mui * denom_p;
                const double sd_nb = std::sqrt(v_nb);
                const double r_nb = (yi - mui) / sd_nb;

                double psi_adj, m_val, var_psi, r1m_i = 0.0;
                if (finite_c) {
                    double a_i, m_i, q2_i, r2m_i, m3_i;
                    lut_huber->eval_ext(mui, phii, a_i, m_i, q2_i, r1m_i, r2m_i, m3_i);
                    psi_adj = std::clamp(r_nb, -c_huber, c_huber) - a_i;
                    m_val = std::max(m_i, 1e-8);
                    var_psi = std::max(q2_i - a_i * a_i, 1e-12);
                } else {
                    psi_adj = r_nb;
                    m_val = 1.0;
                    var_psi = 1.0;
                }

                const double u_sc_i = swi * (mui / sd_nb) * psi_adj;
                const double bw_i = swi * (mui * mui / v_nb) * m_val;
                const double mw_i = (swi * swi) * (mui * mui / v_nb) * var_psi;

                double* a_p = a_g + p_idx * f * f;
                double* sc_p = sc_g + p_idx * f;
                for (size_t r = 0; r < f; ++r) {
                    const double xir = xi[r];
                    sc_p[r] += u_sc_i * xir;
                    const double bwr = bw_i * xir;
                    double* a_row = a_p + r * f;
                    for (size_t c = r; c < f; ++c) {
                        a_row[c] += bwr * xi[c];
                    }
                    if (mmod_g) {
                        const double mwr = mw_i * xir;
                        double* mm_row = mmod_g + r * f;
                        for (size_t c = r; c < f; ++c) mm_row[c] += mwr * xi[c];
                    }
                    if (apois_g) {
                        const double mur = mui * xir;
                        double* ap_row = apois_g + r * f;
                        for (size_t c = r; c < f; ++c) ap_row[c] += mur * xi[c];
                    }
                }

                double qform = 0.0;
                if (b_inv_g) {
                    for (size_t r = 0; r < f; ++r) {
                        double s = 0.0;
                        const double* brow = b_inv_g + r * f;
                        for (size_t c = 0; c < f; ++c) s += brow[c] * xi[c];
                        bx_i[r] = s;
                        qform += xi[r] * s;
                    }
                    if (yi == 0.0 && qform > 12.0) {
                        mn_mu_g = std::min(mn_mu_g, mui);
                    }
                }

                if (want_sb) {
                    const double mu_hi = mui * EXP_POS;
                    const double mu_lo = mui * EXP_NEG;
                    const double dw_eta_i = (log_weight(mu_hi, phii) - log_weight(mu_lo, phii)) * INV_2STEP;
                    if (sb_tbw_dwe_acc) {
                        const double bwde = bw_i * dw_eta_i;
                        double* tbw_dst = sb_tbw_dwe_acc + g * f * f * f;
                        for (size_t r = 0; r < f; ++r) {
                            const double br = bwde * xi[r];
                            for (size_t s = r; s < f; ++s) {
                                const double brs = br * xi[s];
                                double* t_rs = tbw_dst + (r * f + s) * f;
                                for (size_t j = 0; j < f; ++j) t_rs[j] += brs * xi[j];
                            }
                        }
                    }

                    if (group_n_total_ptr[gk] >= 2.0) {
                        const double h_raw = std::clamp(bw_i * qform, 0.0, 1.0);
                        const double sf_i = 1.0 / std::sqrt(std::max(1.0 - std::min(h_raw, 0.75), 0.25));
                        const double r_disp = sf_i * r_nb;

                        double a_hi, m_tmp, q2_tmp, a_lo;
                        lut_huber->eval(mui, p_hi_k[gk], a_hi, m_tmp, q2_tmp);
                        lut_huber->eval(mui, p_lo_k[gk], a_lo, m_tmp, q2_tmp);
                        const double da_dphi = (a_hi - a_lo) * inv_d2_k[gk];
                        const double in_b = (std::abs(r_nb) <= c_huber) ? 1.0 : 0.0;
                        const double r1_blend = w_nb_k[gk] * r1m_i + w_emp_k[gk] * (in_b * r_nb + psi_adj);
                        const double abp_sc = swi * (mui / sd_nb) *
                                              ((mui / (2.0 * denom_p)) * r1_blend + da_dphi);
                        double* abp_dst = sb_abp_acc + (g * k_groups + gk) * f;
                        for (size_t r = 0; r < f; ++r) abp_dst[r] += abp_sc * xi[r];

                        const double ci = disp_c_eff(mui, c_disp);
                        const double q2_d = dispersion_q2(mui, phii, ci);
                        const double dq2_dphi = (dispersion_q2(mui, p_hi_k[gk], ci) -
                                                 dispersion_q2(mui, p_lo_k[gk], ci)) * inv_d2_k[gk];
                        double a_d, m_d, cut_q2, r1m_d, r2m_d, m3_d;
                        nb_huber_moments_ext_scalar(
                            mui, phii, ci / sf_i, a_d, m_d, cut_q2, r1m_d, r2m_d, m3_d, use_lut);
                        r2m_d *= sf_i * sf_i;
                        const double in_d = (std::abs(r_disp) <= ci) ? 1.0 : 0.0;
                        const double r2_obs = in_d * r_disp * r_disp;
                        sb_hpp_nb_acc[g * k_groups + gk] += (mui / denom_p) * r2m_d + dq2_dphi;
                        sb_hpp_emp_acc[g * k_groups + gk] += (mui / denom_p) * r2_obs + dq2_dphi;

                        const double c_hi = disp_c_eff(mu_hi, c_disp);
                        const double c_lo = disp_c_eff(mu_lo, c_disp);
                        const double dq_eta = (dispersion_q2(mu_hi, phii, c_hi) -
                                               dispersion_q2(mu_lo, phii, c_lo)) * INV_2STEP;
                        const double dc_eta = (c_hi - c_lo) * INV_2STEP;
                        const double fac = (1.0 + 2.0 * phii * mui) / denom_p;
                        const double p_out = std::clamp((cut_q2 * sf_i * sf_i - r2m_d) / (ci * ci), 0.0, 1.0);
                        const double apb_nb = 2.0 * mui / sd_nb * sf_i * sf_i * r1m_d + fac * r2m_d +
                                              dq_eta - 2.0 * ci * dc_eta * p_out;
                        const double apb_emp = 2.0 * mui / sd_nb * sf_i * in_d * r_disp + fac * r2_obs +
                                               dq_eta - 2.0 * ci * dc_eta * (1.0 - in_d);
                        const double apb_i = w_nb_k[gk] * apb_nb + w_emp_k[gk] * apb_emp;
                        double* apb_dst = sb_apb_acc + (g * k_groups + gk) * f;
                        for (size_t r = 0; r < f; ++r) apb_dst[r] += apb_i * xi[r];

                        const double rk_d = std::clamp(r_disp, -ci, ci);
                        const double pp_i = rk_d * rk_d - q2_d;
                        sb_sum_psi_acc[g * k_groups + gk] += pp_i;
                        sb_cl_psi_acc[(g * p_clusters + p_idx) * k_groups + gk] += pp_i;

                        const double hat_adj_i = (h_raw < 0.75) ? (r2_obs / ((1.0 - h_raw)) * inv_nk_k[gk]) : 0.0;
                        const double dw_phi_i = (phii > 0.0)
                            ? ((log_weight(mui, phii * EXP_POS) - log_weight(mui, phii * EXP_NEG)) /
                               (2.0 * SB_STEP * phii))
                            : 0.0;

                        const double hbw = hat_adj_i * bw_i;
                        double* gs_dst = sb_gsum_acc + (g * k_groups + gk) * f * f;
                        double* mbw_dst = sb_mbw_dwp_acc + (g * k_groups + gk) * f * f;
                        const double bwdp = bw_i * dw_phi_i;
                        for (size_t r = 0; r < f; ++r) {
                            const double hbxr = hbw * bx_i[r];
                            const double bwdpr = bwdp * xi[r];
                            for (size_t c = r; c < f; ++c) {
                                gs_dst[r * f + c] += hbxr * bx_i[c];
                                mbw_dst[r * f + c] += bwdpr * xi[c];
                            }
                        }
                        const double hh = hat_adj_i * h_raw;
                        sb_hh_dwp_acc[g * k_groups + gk] += hh * dw_phi_i;
                        const double hhe = hh * dw_eta_i;
                        double* hhe_dst = sb_hh_dwe_x_acc + (g * k_groups + gk) * f;
                        for (size_t j = 0; j < f; ++j) hhe_dst[j] += hhe * xi[j];
                    }
                }
            }

            // Mirror symmetric upper triangles into lower triangles
            for (size_t p_idx = 0; p_idx < p_clusters; ++p_idx) {
                double* a_p = a_g + p_idx * f * f;
                for (size_t r = 0; r < f; ++r) {
                    for (size_t c = 0; c < r; ++c) a_p[r * f + c] = a_p[c * f + r];
                }
            }
            if (mmod_g) {
                for (size_t r = 0; r < f; ++r) {
                    for (size_t c = 0; c < r; ++c) mmod_g[r * f + c] = mmod_g[c * f + r];
                }
            }
            if (apois_g) {
                for (size_t r = 0; r < f; ++r) {
                    for (size_t c = 0; c < r; ++c) apois_g[r * f + c] = apois_g[c * f + r];
                }
            }
            if (want_sb) {
                for (size_t k = 0; k < k_groups; ++k) {
                    double* gs_dst = sb_gsum_acc + (g * k_groups + k) * f * f;
                    double* mbw_dst = sb_mbw_dwp_acc + (g * k_groups + k) * f * f;
                    for (size_t r = 0; r < f; ++r) {
                        for (size_t c = 0; c < r; ++c) {
                            gs_dst[r * f + c] = gs_dst[c * f + r];
                            mbw_dst[r * f + c] = mbw_dst[c * f + r];
                        }
                    }
                }
                if (sb_tbw_dwe_acc) {
                    double* tbw_dst = sb_tbw_dwe_acc + g * f * f * f;
                    for (size_t r = 0; r < f; ++r) {
                        for (size_t s = 0; s < r; ++s) {
                            for (size_t j = 0; j < f; ++j) {
                                tbw_dst[(r * f + s) * f + j] = tbw_dst[(s * f + r) * f + j];
                            }
                        }
                    }
                }
            }
            if (sum_mu_acc) sum_mu_acc[g] += sum_mu_g;
            if (min_mu_acc) min_mu_acc[g] = mn_mu_g;
            if (within_range_acc) within_range_acc[g] = wr_g;

            clear_csr_row(y_row.data(), seen.data(), touched);
            } catch (...) {
                clear_csr_row(y_row.data(), seen.data(), touched);
                thread_ok = false;
                alloc_failed.store(true, std::memory_order_relaxed);
            }
        }
    }
    return alloc_failed.load(std::memory_order_relaxed) ? -5 : 0;
}

}  // extern "C"
