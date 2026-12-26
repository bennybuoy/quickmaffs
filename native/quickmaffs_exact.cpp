// Zero-dependency C++17 OpenMP + Runtime FMV (AVX-512 / AVX2 / Scalar)
// Exact-Inference, Saddlepoint, and Gauss-Hermite MNAR Kernels for QuickMAFFS v3.0.
//
// Build (portable x86-64 baseline with runtime AVX-512 / AVX2 dispatch):
//   g++ -O3 -march=x86-64 -mtune=generic -Wall -Wextra -Werror -fopenmp -shared -fPIC -std=c++17 native/quickmaffs_exact.cpp -o native/libquickmaffs_exact.so
//
// Exports (pure extern "C" ABI):
//   - quickmaffs_exact_isa_level
//   - quickmaffs_exact_signflip_f64 / quickmaffs_exact_signflip_f64_isa
//   - quickmaffs_exact_perm_2arm_f64 / quickmaffs_exact_perm_2arm_f64_isa
//   - quickmaffs_spa_signflip_f64
//   - quickmaffs_gh16_mnar_eval_f64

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
#define QUICKMAFFS_EXACT_HAS_RUNTIME_ISA 1
#define QUICKMAFFS_EXACT_HAS_AVX512 1
#define QUICKMAFFS_EXACT_HAS_AVX2 1
#define QUICKMAFFS_TARGET_AVX512 __attribute__((target("avx512f,avx512dq,fma")))
#define QUICKMAFFS_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define QUICKMAFFS_NOINLINE __attribute__((noinline))
#else
#define QUICKMAFFS_EXACT_HAS_RUNTIME_ISA 0
#define QUICKMAFFS_EXACT_HAS_AVX512 0
#define QUICKMAFFS_EXACT_HAS_AVX2 0
#define QUICKMAFFS_TARGET_AVX512
#define QUICKMAFFS_TARGET_AVX2
#define QUICKMAFFS_NOINLINE
#endif

namespace {

constexpr double LN_2 = 0.693147180559945309417232121458176568;
constexpr double INV_SQRT_2 = 0.707106781186547524400844362104849039;
constexpr double SQRT_2 = 1.414213562373095048801688724209698079;
constexpr double INV_SQRT_2PI = 0.398942280401432677939946059934381868;
constexpr double HALF_LOG_2PI = 0.918938533204672741780329736405617640;

constexpr size_t MAX_EXACT_SIGNFLIP_P = 18;
constexpr size_t MC_BLOCK_SIZE = 256;
constexpr size_t TILE_W = 32;  // 4 x AVX-512 (or 8 x AVX2) lanes for full FMA ILP saturation

static inline int detect_runtime_isa() {
#if QUICKMAFFS_EXACT_HAS_RUNTIME_ISA
    static const int tier = []() {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512dq") &&
            __builtin_cpu_supports("fma")) {
            return 2;  // AVX-512F + AVX-512DQ + FMA
        }
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
            return 1;  // AVX2 + FMA
        }
        return 0;  // Scalar
    }();
    return tier;
#else
    return 0;  // Scalar
#endif
}

static inline int resolve_isa_mode(int requested) {
    const int avail = detect_runtime_isa();
    if (requested < 0) return avail;
    if (requested > avail) return avail;
    return requested;
}

static inline int resolve_threads(size_t n_threads) {
#ifdef _OPENMP
    int t = (n_threads > 0) ? static_cast<int>(n_threads) : omp_get_max_threads();
    return (t < 1) ? 1 : t;
#else
    (void)n_threads;
    return 1;
#endif
}

// ---------------------------------------------------------------------------
// Deterministic xoshiro256++ PRNG seeded via splitmix64
// ---------------------------------------------------------------------------

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct Xoshiro256pp {
    uint64_t s[4];

    explicit Xoshiro256pp(uint64_t seed) {
        uint64_t x = seed;
        s[0] = splitmix64(x);
        s[1] = splitmix64(x);
        s[2] = splitmix64(x);
        s[3] = splitmix64(x);
    }

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next() {
        const uint64_t result = rotl(s[0] + s[3], 23) + s[0];
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    inline uint64_t bounded(uint64_t bound) {
        __uint128_t m = static_cast<__uint128_t>(next()) * static_cast<__uint128_t>(bound);
        uint64_t l = static_cast<uint64_t>(m);
        if (l < bound) {
            const uint64_t t = (-bound) % bound;
            while (l < t) {
                m = static_cast<__uint128_t>(next()) * static_cast<__uint128_t>(bound);
                l = static_cast<uint64_t>(m);
            }
        }
        return static_cast<uint64_t>(m >> 64);
    }
};

static inline uint64_t derive_block_seed(uint64_t seed, uint64_t blk_idx, uint64_t salt) {
    uint64_t x = seed ^ (blk_idx * 0x9e3779b97f4a7c15ULL) ^ salt;
    return splitmix64(x);
}

// ---------------------------------------------------------------------------
// Compile-time 6-bit Binary Reflected Gray Code Delta Table
// ---------------------------------------------------------------------------

struct Gray6Table {
    uint8_t idx[63]{};
    constexpr Gray6Table() {
        uint32_t prev = 0;
        for (uint32_t s = 1; s < 64; ++s) {
            const uint32_t curr = s ^ (s >> 1);
            const uint32_t diff = prev ^ curr;
            uint8_t b = 0;
            while (((diff >> b) & 1u) == 0u) ++b;
            const bool to_neg = ((curr & diff) != 0u);
            idx[s - 1] = to_neg ? b : static_cast<uint8_t>(6u + b);
            prev = curr;
        }
    }
};

constexpr Gray6Table GRAY6{};

// ===========================================================================
// 1. Exact Gray-Code & Deterministic MC Sign-Flip Kernel (32-feature tiles)
// ===========================================================================

struct TilePrep32 {
    uint8_t status[TILE_W];  // 0 = active, 1 = non-finite, 2 = all-zero
    alignas(64) double t_obs_raw[TILE_W];
    alignas(64) double lo[TILE_W];
    alignas(64) double hi[TILE_W];
};

// Prepare up to `width` (<= 32) contiguous features into L1-resident SoA U[P * 32].
// Power-of-2 exponent scaling (frexp/ldexp) preserves exact mantissa bits (zero rounding
// error on integer/dyadic ties even at tol_rel=0), avoids intermediate overflow on
// [1e308, 1e308, -1e308], and handles subnormals down to 5e-324 cleanly.
static inline void pow2_scale_pair(int exp_shift, double& s1, double& s2) {
    if (exp_shift >= -1021 && exp_shift <= 1022) {
        s1 = std::ldexp(1.0, exp_shift);
        s2 = 1.0;
    } else {
        const int e1 = exp_shift / 2;
        const int e2 = exp_shift - e1;
        s1 = std::ldexp(1.0, e1);
        s2 = std::ldexp(1.0, e2);
    }
}

static inline void prepare_signflip_tile32(
    const double* scores_soa,
    size_t P,
    size_t G,
    size_t g0,
    size_t width,
    double tol_rel,
    double* U,  // size P * 32
    TilePrep32& prep
) {
    double max_abs[TILE_W];
    int scale_exp[TILE_W];
    double s1[TILE_W];
    double s2[TILE_W];
    double sum_u[TILE_W];
    double l1_u[TILE_W];
    for (size_t l = 0; l < TILE_W; ++l) {
        max_abs[l] = 0.0;
        scale_exp[l] = 0;
        s1[l] = 1.0;
        s2[l] = 1.0;
        sum_u[l] = 0.0;
        l1_u[l] = 0.0;
        prep.status[l] = (l < width) ? 0 : 2;
        prep.t_obs_raw[l] = 0.0;
        prep.lo[l] = 0.0;
        prep.hi[l] = 0.0;
    }

    for (size_t d = 0; d < P; ++d) {
        const double* row = scores_soa + d * G + g0;
        for (size_t l = 0; l < width; ++l) {
            const double v = row[l];
            if (!std::isfinite(v)) {
                prep.status[l] = 1;
            } else {
                const double av = std::abs(v);
                if (av > max_abs[l]) max_abs[l] = av;
            }
        }
    }

    for (size_t l = 0; l < width; ++l) {
        if (prep.status[l] == 0) {
            if (max_abs[l] == 0.0) {
                prep.status[l] = 2;
            } else {
                std::frexp(max_abs[l], &scale_exp[l]);  // max_abs in [0.5, 1.0) * 2^scale_exp
                pow2_scale_pair(-scale_exp[l], s1[l], s2[l]);
            }
        } else {
            s1[l] = 0.0;
            s2[l] = 0.0;
        }
    }

    for (size_t d = 0; d < P; ++d) {
        const double* row = scores_soa + d * G + g0;
        double* u_row = U + d * TILE_W;
        for (size_t l = 0; l < width; ++l) {
            const double u = (prep.status[l] == 0) ? ((row[l] * s1[l]) * s2[l]) : 0.0;
            u_row[l] = u;
            sum_u[l] += u;
            l1_u[l] += std::abs(u);
        }
        for (size_t l = width; l < TILE_W; ++l) {
            u_row[l] = 0.0;
        }
    }

    for (size_t l = 0; l < width; ++l) {
        if (prep.status[l] == 0) {
            prep.t_obs_raw[l] = std::ldexp(sum_u[l], scale_exp[l]);
            const double abs_u = std::abs(sum_u[l]);
            const double tol_u = tol_rel * l1_u[l];
            prep.lo[l] = abs_u - tol_u;
            prep.hi[l] = abs_u + tol_u;
        } else if (prep.status[l] == 1) {
            prep.t_obs_raw[l] = std::numeric_limits<double>::quiet_NaN();
        } else {
            prep.t_obs_raw[l] = 0.0;
        }
    }
}

static inline void finalize_signflip_tile32(
    size_t g0,
    size_t width,
    const TilePrep32& prep,
    const uint64_t cnt_strict[TILE_W],
    const uint64_t cnt_tie[TILE_W],
    uint64_t n_total,
    bool is_exact,
    double* out_t_obs,
    double* out_p_exact,
    double* out_p_mid,
    uint64_t* out_b_strict,
    uint64_t* out_b_tie,
    uint64_t* out_n_total,
    uint8_t* out_is_exact
) {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double denom = is_exact ? static_cast<double>(n_total)
                                  : static_cast<double>(n_total + 1ULL);
    for (size_t l = 0; l < width; ++l) {
        const size_t g = g0 + l;
        if (prep.status[l] == 1) {
            if (out_t_obs) out_t_obs[g] = qnan;
            out_p_exact[g] = qnan;
            if (out_p_mid) out_p_mid[g] = qnan;
            if (out_b_strict) out_b_strict[g] = 0;
            if (out_b_tie) out_b_tie[g] = 0;
            if (out_n_total) out_n_total[g] = 0;
            if (out_is_exact) out_is_exact[g] = 0;
            continue;
        }
        uint64_t bs = cnt_strict[l];
        uint64_t bt = cnt_tie[l];
        if (prep.status[l] == 2) {
            bs = 0;
            bt = n_total;
        }
        const double p_ex = is_exact
            ? static_cast<double>(bs + bt) / denom
            : static_cast<double>(bs + bt + 1ULL) / denom;
        const double p_md = is_exact
            ? (static_cast<double>(bs) + 0.5 * static_cast<double>(bt)) / denom
            : (static_cast<double>(bs) + 0.5 * static_cast<double>(bt + 1ULL)) / denom;

        if (out_t_obs) out_t_obs[g] = prep.t_obs_raw[l];
        out_p_exact[g] = std::clamp(p_ex, 0.0, 1.0);
        if (out_p_mid) out_p_mid[g] = std::clamp(p_md, 0.0, 1.0);
        if (out_b_strict) out_b_strict[g] = bs;
        if (out_b_tie) out_b_tie[g] = bt;
        if (out_n_total) out_n_total[g] = n_total;
        if (out_is_exact) out_is_exact[g] = is_exact ? 1 : 0;
    }
}

// --- Exact Gray-Code Tile Kernels (32 features): Scalar, AVX2, AVX-512 ---

QUICKMAFFS_NOINLINE
static void signflip_gray_tile32_scalar(
    const double* U,
    size_t P,
    const double lo[TILE_W],
    const double hi[TILE_W],
    uint64_t cnt_strict[TILE_W],
    uint64_t cnt_tie[TILE_W]
) {
    for (size_t l = 0; l < TILE_W; ++l) {
        cnt_strict[l] = 0;
        cnt_tie[l] = 1;
    }
    if (P <= 1) return;

    const size_t K = P - 1;
    const size_t K_in = (K < 6) ? K : 6;
    const size_t n_in_steps = (static_cast<size_t>(1) << K_in) - 1;
    const size_t K_out = K - K_in;
    const size_t n_outer = static_cast<size_t>(1) << K_out;

    double U2_delta[12][TILE_W];
    for (size_t b = 0; b < K_in; ++b) {
        const double* u_row = U + (b + 1) * TILE_W;
        for (size_t l = 0; l < TILE_W; ++l) {
            U2_delta[b][l] = -2.0 * u_row[l];
            U2_delta[6 + b][l] = 2.0 * u_row[l];
        }
    }

    double inner_init[TILE_W] = {};
    for (size_t b = 0; b < K_in; ++b) {
        const double* u_row = U + (b + 1) * TILE_W;
        for (size_t l = 0; l < TILE_W; ++l) inner_init[l] += u_row[l];
    }

    for (size_t outer = 0; outer < n_outer; ++outer) {
        double base[TILE_W];
        for (size_t l = 0; l < TILE_W; ++l) base[l] = U[l];
        for (size_t j = 0; j < K_out; ++j) {
            const double* u_row = U + (1 + K_in + j) * TILE_W;
            if ((outer >> j) & 1u) {
                for (size_t l = 0; l < TILE_W; ++l) base[l] -= u_row[l];
            } else {
                for (size_t l = 0; l < TILE_W; ++l) base[l] += u_row[l];
            }
        }

        double inner[TILE_W];
        for (size_t l = 0; l < TILE_W; ++l) inner[l] = inner_init[l];

        if (outer > 0) {
            for (size_t l = 0; l < TILE_W; ++l) {
                const double av = std::abs(base[l] + inner[l]);
                if (av > hi[l]) cnt_strict[l] += 1;
                else if (av >= lo[l]) cnt_tie[l] += 1;
            }
        }

        for (size_t step = 0; step < n_in_steps; ++step) {
            const double* d_row = U2_delta[GRAY6.idx[step]];
            for (size_t l = 0; l < TILE_W; ++l) {
                inner[l] += d_row[l];
                const double av = std::abs(base[l] + inner[l]);
                if (av > hi[l]) cnt_strict[l] += 1;
                else if (av >= lo[l]) cnt_tie[l] += 1;
            }
        }
    }
}

#if QUICKMAFFS_EXACT_HAS_AVX2
QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static void signflip_gray_tile32_avx2(
    const double* U,
    size_t P,
    const double lo[TILE_W],
    const double hi[TILE_W],
    uint64_t cnt_strict[TILE_W],
    uint64_t cnt_tie[TILE_W]
) {
    for (size_t l = 0; l < TILE_W; ++l) {
        cnt_strict[l] = 0;
        cnt_tie[l] = 1;
    }
    if (P <= 1) return;

    const size_t K = P - 1;
    const size_t K_in = (K < 6) ? K : 6;
    const size_t n_in_steps = (static_cast<size_t>(1) << K_in) - 1;
    const size_t K_out = K - K_in;
    const size_t n_outer = static_cast<size_t>(1) << K_out;

    alignas(32) double U2_delta[12][TILE_W];
    for (size_t b = 0; b < K_in; ++b) {
        const double* u_row = U + (b + 1) * TILE_W;
        for (size_t l = 0; l < TILE_W; ++l) {
            U2_delta[b][l] = -2.0 * u_row[l];
            U2_delta[6 + b][l] = 2.0 * u_row[l];
        }
    }

    const __m256d vneg0 = _mm256_set1_pd(-0.0);

    // Process 16 features (4 YMM regs) at a time to fit cleanly inside 16 YMM registers
    for (size_t half = 0; half < 2; ++half) {
        const size_t off = half * 16u;
        const __m256d vlo0 = _mm256_loadu_pd(lo + off + 0);
        const __m256d vlo1 = _mm256_loadu_pd(lo + off + 4);
        const __m256d vlo2 = _mm256_loadu_pd(lo + off + 8);
        const __m256d vlo3 = _mm256_loadu_pd(lo + off + 12);
        const __m256d vhi0 = _mm256_loadu_pd(hi + off + 0);
        const __m256d vhi1 = _mm256_loadu_pd(hi + off + 4);
        const __m256d vhi2 = _mm256_loadu_pd(hi + off + 8);
        const __m256d vhi3 = _mm256_loadu_pd(hi + off + 12);

        __m256i vs0 = _mm256_setzero_si256();
        __m256i vs1 = _mm256_setzero_si256();
        __m256i vs2 = _mm256_setzero_si256();
        __m256i vs3 = _mm256_setzero_si256();
        __m256i vt0 = _mm256_set1_epi64x(1);
        __m256i vt1 = _mm256_set1_epi64x(1);
        __m256i vt2 = _mm256_set1_epi64x(1);
        __m256i vt3 = _mm256_set1_epi64x(1);

        __m256d vi_init0 = _mm256_setzero_pd();
        __m256d vi_init1 = _mm256_setzero_pd();
        __m256d vi_init2 = _mm256_setzero_pd();
        __m256d vi_init3 = _mm256_setzero_pd();
        for (size_t b = 0; b < K_in; ++b) {
            const double* ur = U + (b + 1) * TILE_W + off;
            vi_init0 = _mm256_add_pd(vi_init0, _mm256_loadu_pd(ur + 0));
            vi_init1 = _mm256_add_pd(vi_init1, _mm256_loadu_pd(ur + 4));
            vi_init2 = _mm256_add_pd(vi_init2, _mm256_loadu_pd(ur + 8));
            vi_init3 = _mm256_add_pd(vi_init3, _mm256_loadu_pd(ur + 12));
        }

        for (size_t outer = 0; outer < n_outer; ++outer) {
            __m256d b0 = _mm256_loadu_pd(U + off + 0);
            __m256d b1 = _mm256_loadu_pd(U + off + 4);
            __m256d b2 = _mm256_loadu_pd(U + off + 8);
            __m256d b3 = _mm256_loadu_pd(U + off + 12);
            for (size_t j = 0; j < K_out; ++j) {
                const double* ur = U + (1 + K_in + j) * TILE_W + off;
                const __m256d u0 = _mm256_loadu_pd(ur + 0);
                const __m256d u1 = _mm256_loadu_pd(ur + 4);
                const __m256d u2 = _mm256_loadu_pd(ur + 8);
                const __m256d u3 = _mm256_loadu_pd(ur + 12);
                if ((outer >> j) & 1u) {
                    b0 = _mm256_sub_pd(b0, u0); b1 = _mm256_sub_pd(b1, u1);
                    b2 = _mm256_sub_pd(b2, u2); b3 = _mm256_sub_pd(b3, u3);
                } else {
                    b0 = _mm256_add_pd(b0, u0); b1 = _mm256_add_pd(b1, u1);
                    b2 = _mm256_add_pd(b2, u2); b3 = _mm256_add_pd(b3, u3);
                }
            }

            __m256d i0 = vi_init0, i1 = vi_init1, i2 = vi_init2, i3 = vi_init3;
            if (outer > 0) {
                const __m256d a0 = _mm256_andnot_pd(vneg0, _mm256_add_pd(b0, i0));
                const __m256d a1 = _mm256_andnot_pd(vneg0, _mm256_add_pd(b1, i1));
                const __m256d a2 = _mm256_andnot_pd(vneg0, _mm256_add_pd(b2, i2));
                const __m256d a3 = _mm256_andnot_pd(vneg0, _mm256_add_pd(b3, i3));
                const __m256d gt0 = _mm256_cmp_pd(a0, vhi0, _CMP_GT_OQ);
                const __m256d ge0 = _mm256_cmp_pd(a0, vlo0, _CMP_GE_OQ);
                const __m256d gt1 = _mm256_cmp_pd(a1, vhi1, _CMP_GT_OQ);
                const __m256d ge1 = _mm256_cmp_pd(a1, vlo1, _CMP_GE_OQ);
                const __m256d gt2 = _mm256_cmp_pd(a2, vhi2, _CMP_GT_OQ);
                const __m256d ge2 = _mm256_cmp_pd(a2, vlo2, _CMP_GE_OQ);
                const __m256d gt3 = _mm256_cmp_pd(a3, vhi3, _CMP_GT_OQ);
                const __m256d ge3 = _mm256_cmp_pd(a3, vlo3, _CMP_GE_OQ);
                vs0 = _mm256_sub_epi64(vs0, _mm256_castpd_si256(gt0));
                vt0 = _mm256_sub_epi64(vt0, _mm256_castpd_si256(_mm256_andnot_pd(gt0, ge0)));
                vs1 = _mm256_sub_epi64(vs1, _mm256_castpd_si256(gt1));
                vt1 = _mm256_sub_epi64(vt1, _mm256_castpd_si256(_mm256_andnot_pd(gt1, ge1)));
                vs2 = _mm256_sub_epi64(vs2, _mm256_castpd_si256(gt2));
                vt2 = _mm256_sub_epi64(vt2, _mm256_castpd_si256(_mm256_andnot_pd(gt2, ge2)));
                vs3 = _mm256_sub_epi64(vs3, _mm256_castpd_si256(gt3));
                vt3 = _mm256_sub_epi64(vt3, _mm256_castpd_si256(_mm256_andnot_pd(gt3, ge3)));
            }
            for (size_t step = 0; step < n_in_steps; ++step) {
                const double* dr = U2_delta[GRAY6.idx[step]] + off;
                i0 = _mm256_add_pd(i0, _mm256_load_pd(dr + 0));
                i1 = _mm256_add_pd(i1, _mm256_load_pd(dr + 4));
                i2 = _mm256_add_pd(i2, _mm256_load_pd(dr + 8));
                i3 = _mm256_add_pd(i3, _mm256_load_pd(dr + 12));
                const __m256d a0 = _mm256_andnot_pd(vneg0, _mm256_add_pd(b0, i0));
                const __m256d a1 = _mm256_andnot_pd(vneg0, _mm256_add_pd(b1, i1));
                const __m256d a2 = _mm256_andnot_pd(vneg0, _mm256_add_pd(b2, i2));
                const __m256d a3 = _mm256_andnot_pd(vneg0, _mm256_add_pd(b3, i3));
                const __m256d gt0 = _mm256_cmp_pd(a0, vhi0, _CMP_GT_OQ);
                const __m256d ge0 = _mm256_cmp_pd(a0, vlo0, _CMP_GE_OQ);
                const __m256d gt1 = _mm256_cmp_pd(a1, vhi1, _CMP_GT_OQ);
                const __m256d ge1 = _mm256_cmp_pd(a1, vlo1, _CMP_GE_OQ);
                const __m256d gt2 = _mm256_cmp_pd(a2, vhi2, _CMP_GT_OQ);
                const __m256d ge2 = _mm256_cmp_pd(a2, vlo2, _CMP_GE_OQ);
                const __m256d gt3 = _mm256_cmp_pd(a3, vhi3, _CMP_GT_OQ);
                const __m256d ge3 = _mm256_cmp_pd(a3, vlo3, _CMP_GE_OQ);
                vs0 = _mm256_sub_epi64(vs0, _mm256_castpd_si256(gt0));
                vt0 = _mm256_sub_epi64(vt0, _mm256_castpd_si256(_mm256_andnot_pd(gt0, ge0)));
                vs1 = _mm256_sub_epi64(vs1, _mm256_castpd_si256(gt1));
                vt1 = _mm256_sub_epi64(vt1, _mm256_castpd_si256(_mm256_andnot_pd(gt1, ge1)));
                vs2 = _mm256_sub_epi64(vs2, _mm256_castpd_si256(gt2));
                vt2 = _mm256_sub_epi64(vt2, _mm256_castpd_si256(_mm256_andnot_pd(gt2, ge2)));
                vs3 = _mm256_sub_epi64(vs3, _mm256_castpd_si256(gt3));
                vt3 = _mm256_sub_epi64(vt3, _mm256_castpd_si256(_mm256_andnot_pd(gt3, ge3)));
            }
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 0), vs0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 4), vs1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 8), vs2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 12), vs3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 0), vt0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 4), vt1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 8), vt2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 12), vt3);
    }
}
#endif

#if QUICKMAFFS_EXACT_HAS_AVX512
QUICKMAFFS_TARGET_AVX512 QUICKMAFFS_NOINLINE
static void signflip_gray_tile32_avx512(
    const double* U,
    size_t P,
    const double lo[TILE_W],
    const double hi[TILE_W],
    uint64_t cnt_strict[TILE_W],
    uint64_t cnt_tie[TILE_W]
) {
    for (size_t l = 0; l < TILE_W; ++l) {
        cnt_strict[l] = 0;
        cnt_tie[l] = 1;
    }
    if (P <= 1) return;

    const size_t K = P - 1;
    const size_t K_in = (K < 6) ? K : 6;
    const size_t n_in_steps = (static_cast<size_t>(1) << K_in) - 1;
    const size_t K_out = K - K_in;
    const size_t n_outer = static_cast<size_t>(1) << K_out;

    alignas(64) double U2_delta[12][TILE_W];
    for (size_t b = 0; b < K_in; ++b) {
        const double* u_row = U + (b + 1) * TILE_W;
        for (size_t l = 0; l < TILE_W; ++l) {
            U2_delta[b][l] = -2.0 * u_row[l];
            U2_delta[6 + b][l] = 2.0 * u_row[l];
        }
    }

    const __m512d vneg0 = _mm512_set1_pd(-0.0);
    const __m512i vones = _mm512_set1_epi64(1);
    const __m512d vlo0 = _mm512_loadu_pd(lo + 0);
    const __m512d vlo1 = _mm512_loadu_pd(lo + 8);
    const __m512d vlo2 = _mm512_loadu_pd(lo + 16);
    const __m512d vlo3 = _mm512_loadu_pd(lo + 24);
    const __m512d vhi0 = _mm512_loadu_pd(hi + 0);
    const __m512d vhi1 = _mm512_loadu_pd(hi + 8);
    const __m512d vhi2 = _mm512_loadu_pd(hi + 16);
    const __m512d vhi3 = _mm512_loadu_pd(hi + 24);

    __m512i vs0 = _mm512_setzero_si512();
    __m512i vs1 = _mm512_setzero_si512();
    __m512i vs2 = _mm512_setzero_si512();
    __m512i vs3 = _mm512_setzero_si512();
    __m512i vt0 = _mm512_set1_epi64(1);
    __m512i vt1 = _mm512_set1_epi64(1);
    __m512i vt2 = _mm512_set1_epi64(1);
    __m512i vt3 = _mm512_set1_epi64(1);

    __m512d vi_init0 = _mm512_setzero_pd();
    __m512d vi_init1 = _mm512_setzero_pd();
    __m512d vi_init2 = _mm512_setzero_pd();
    __m512d vi_init3 = _mm512_setzero_pd();
    for (size_t b = 0; b < K_in; ++b) {
        const double* ur = U + (b + 1) * TILE_W;
        vi_init0 = _mm512_add_pd(vi_init0, _mm512_loadu_pd(ur + 0));
        vi_init1 = _mm512_add_pd(vi_init1, _mm512_loadu_pd(ur + 8));
        vi_init2 = _mm512_add_pd(vi_init2, _mm512_loadu_pd(ur + 16));
        vi_init3 = _mm512_add_pd(vi_init3, _mm512_loadu_pd(ur + 24));
    }

    for (size_t outer = 0; outer < n_outer; ++outer) {
        __m512d b0 = _mm512_loadu_pd(U + 0);
        __m512d b1 = _mm512_loadu_pd(U + 8);
        __m512d b2 = _mm512_loadu_pd(U + 16);
        __m512d b3 = _mm512_loadu_pd(U + 24);
        for (size_t j = 0; j < K_out; ++j) {
            const double* ur = U + (1 + K_in + j) * TILE_W;
            const __m512d u0 = _mm512_loadu_pd(ur + 0);
            const __m512d u1 = _mm512_loadu_pd(ur + 8);
            const __m512d u2 = _mm512_loadu_pd(ur + 16);
            const __m512d u3 = _mm512_loadu_pd(ur + 24);
            if ((outer >> j) & 1u) {
                b0 = _mm512_sub_pd(b0, u0); b1 = _mm512_sub_pd(b1, u1);
                b2 = _mm512_sub_pd(b2, u2); b3 = _mm512_sub_pd(b3, u3);
            } else {
                b0 = _mm512_add_pd(b0, u0); b1 = _mm512_add_pd(b1, u1);
                b2 = _mm512_add_pd(b2, u2); b3 = _mm512_add_pd(b3, u3);
            }
        }

        __m512d i0 = vi_init0, i1 = vi_init1, i2 = vi_init2, i3 = vi_init3;
        if (outer > 0) {
            const __m512d a0 = _mm512_andnot_pd(vneg0, _mm512_add_pd(b0, i0));
            const __m512d a1 = _mm512_andnot_pd(vneg0, _mm512_add_pd(b1, i1));
            const __m512d a2 = _mm512_andnot_pd(vneg0, _mm512_add_pd(b2, i2));
            const __m512d a3 = _mm512_andnot_pd(vneg0, _mm512_add_pd(b3, i3));
            const __mmask8 gt0 = _mm512_cmp_pd_mask(a0, vhi0, _CMP_GT_OQ);
            const __mmask8 ge0 = _mm512_cmp_pd_mask(a0, vlo0, _CMP_GE_OQ);
            const __mmask8 gt1 = _mm512_cmp_pd_mask(a1, vhi1, _CMP_GT_OQ);
            const __mmask8 ge1 = _mm512_cmp_pd_mask(a1, vlo1, _CMP_GE_OQ);
            const __mmask8 gt2 = _mm512_cmp_pd_mask(a2, vhi2, _CMP_GT_OQ);
            const __mmask8 ge2 = _mm512_cmp_pd_mask(a2, vlo2, _CMP_GE_OQ);
            const __mmask8 gt3 = _mm512_cmp_pd_mask(a3, vhi3, _CMP_GT_OQ);
            const __mmask8 ge3 = _mm512_cmp_pd_mask(a3, vlo3, _CMP_GE_OQ);
            vs0 = _mm512_mask_add_epi64(vs0, gt0, vs0, vones);
            vt0 = _mm512_mask_add_epi64(vt0, static_cast<__mmask8>(ge0 & ~gt0), vt0, vones);
            vs1 = _mm512_mask_add_epi64(vs1, gt1, vs1, vones);
            vt1 = _mm512_mask_add_epi64(vt1, static_cast<__mmask8>(ge1 & ~gt1), vt1, vones);
            vs2 = _mm512_mask_add_epi64(vs2, gt2, vs2, vones);
            vt2 = _mm512_mask_add_epi64(vt2, static_cast<__mmask8>(ge2 & ~gt2), vt2, vones);
            vs3 = _mm512_mask_add_epi64(vs3, gt3, vs3, vones);
            vt3 = _mm512_mask_add_epi64(vt3, static_cast<__mmask8>(ge3 & ~gt3), vt3, vones);
        }
        for (size_t step = 0; step < n_in_steps; ++step) {
            const double* dr = U2_delta[GRAY6.idx[step]];
            i0 = _mm512_add_pd(i0, _mm512_load_pd(dr + 0));
            i1 = _mm512_add_pd(i1, _mm512_load_pd(dr + 8));
            i2 = _mm512_add_pd(i2, _mm512_load_pd(dr + 16));
            i3 = _mm512_add_pd(i3, _mm512_load_pd(dr + 24));
            const __m512d a0 = _mm512_andnot_pd(vneg0, _mm512_add_pd(b0, i0));
            const __m512d a1 = _mm512_andnot_pd(vneg0, _mm512_add_pd(b1, i1));
            const __m512d a2 = _mm512_andnot_pd(vneg0, _mm512_add_pd(b2, i2));
            const __m512d a3 = _mm512_andnot_pd(vneg0, _mm512_add_pd(b3, i3));
            const __mmask8 gt0 = _mm512_cmp_pd_mask(a0, vhi0, _CMP_GT_OQ);
            const __mmask8 ge0 = _mm512_cmp_pd_mask(a0, vlo0, _CMP_GE_OQ);
            const __mmask8 gt1 = _mm512_cmp_pd_mask(a1, vhi1, _CMP_GT_OQ);
            const __mmask8 ge1 = _mm512_cmp_pd_mask(a1, vlo1, _CMP_GE_OQ);
            const __mmask8 gt2 = _mm512_cmp_pd_mask(a2, vhi2, _CMP_GT_OQ);
            const __mmask8 ge2 = _mm512_cmp_pd_mask(a2, vlo2, _CMP_GE_OQ);
            const __mmask8 gt3 = _mm512_cmp_pd_mask(a3, vhi3, _CMP_GT_OQ);
            const __mmask8 ge3 = _mm512_cmp_pd_mask(a3, vlo3, _CMP_GE_OQ);
            vs0 = _mm512_mask_add_epi64(vs0, gt0, vs0, vones);
            vt0 = _mm512_mask_add_epi64(vt0, static_cast<__mmask8>(ge0 & ~gt0), vt0, vones);
            vs1 = _mm512_mask_add_epi64(vs1, gt1, vs1, vones);
            vt1 = _mm512_mask_add_epi64(vt1, static_cast<__mmask8>(ge1 & ~gt1), vt1, vones);
            vs2 = _mm512_mask_add_epi64(vs2, gt2, vs2, vones);
            vt2 = _mm512_mask_add_epi64(vt2, static_cast<__mmask8>(ge2 & ~gt2), vt2, vones);
            vs3 = _mm512_mask_add_epi64(vs3, gt3, vs3, vones);
            vt3 = _mm512_mask_add_epi64(vt3, static_cast<__mmask8>(ge3 & ~gt3), vt3, vones);
        }
    }

    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 0), vs0);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 8), vs1);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 16), vs2);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 24), vs3);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 0), vt0);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 8), vt1);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 16), vt2);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 24), vt3);
}
#endif

// --- Deterministic Monte Carlo Sign-Flip Block Kernels (32-feature tiles) ---

static inline void generate_mc_sign_block(
    uint64_t seed,
    uint64_t blk_idx,
    size_t n_draws,
    size_t P,
    std::vector<double>& signs_buf
) {
    signs_buf.resize(n_draws * P);
    Xoshiro256pp rng(derive_block_seed(seed, blk_idx, 0x51a7f11b20260001ULL));
    for (size_t b = 0; b < n_draws; ++b) {
        double* row = signs_buf.data() + b * P;
        row[0] = 1.0;
        size_t d = 1;
        while (d < P) {
            uint64_t bits = rng.next();
            for (int k = 0; k < 64 && d < P; ++k, ++d) {
                row[d] = ((bits >> k) & 1ULL) ? -1.0 : 1.0;
            }
        }
    }
}

QUICKMAFFS_NOINLINE
static void signflip_mc_block32_scalar(
    const double* U,
    size_t P,
    const double* signs_blk,
    size_t n_draws,
    const double lo[TILE_W],
    const double hi[TILE_W],
    uint64_t cnt_strict[TILE_W],
    uint64_t cnt_tie[TILE_W]
) {
    for (size_t b = 0; b < n_draws; ++b) {
        const double* sg = signs_blk + b * P;
        double acc[TILE_W];
        for (size_t l = 0; l < TILE_W; ++l) acc[l] = U[l];
        for (size_t d = 1; d < P; ++d) {
            const double s = sg[d];
            const double* u_row = U + d * TILE_W;
            for (size_t l = 0; l < TILE_W; ++l) acc[l] += s * u_row[l];
        }
        for (size_t l = 0; l < TILE_W; ++l) {
            const double av = std::abs(acc[l]);
            if (av > hi[l]) cnt_strict[l] += 1;
            else if (av >= lo[l]) cnt_tie[l] += 1;
        }
    }
}

#if QUICKMAFFS_EXACT_HAS_AVX2
QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static void signflip_mc_block32_avx2(
    const double* U,
    size_t P,
    const double* signs_blk,
    size_t n_draws,
    const double lo[TILE_W],
    const double hi[TILE_W],
    uint64_t cnt_strict[TILE_W],
    uint64_t cnt_tie[TILE_W]
) {
    const __m256d vneg0 = _mm256_set1_pd(-0.0);
    for (size_t half = 0; half < 2; ++half) {
        const size_t off = half * 16u;
        const __m256d vlo0 = _mm256_loadu_pd(lo + off + 0);
        const __m256d vlo1 = _mm256_loadu_pd(lo + off + 4);
        const __m256d vlo2 = _mm256_loadu_pd(lo + off + 8);
        const __m256d vlo3 = _mm256_loadu_pd(lo + off + 12);
        const __m256d vhi0 = _mm256_loadu_pd(hi + off + 0);
        const __m256d vhi1 = _mm256_loadu_pd(hi + off + 4);
        const __m256d vhi2 = _mm256_loadu_pd(hi + off + 8);
        const __m256d vhi3 = _mm256_loadu_pd(hi + off + 12);

        __m256i vs0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_strict + off + 0));
        __m256i vs1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_strict + off + 4));
        __m256i vs2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_strict + off + 8));
        __m256i vs3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_strict + off + 12));
        __m256i vt0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_tie + off + 0));
        __m256i vt1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_tie + off + 4));
        __m256i vt2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_tie + off + 8));
        __m256i vt3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_tie + off + 12));

        const __m256d u0_0 = _mm256_loadu_pd(U + off + 0);
        const __m256d u0_1 = _mm256_loadu_pd(U + off + 4);
        const __m256d u0_2 = _mm256_loadu_pd(U + off + 8);
        const __m256d u0_3 = _mm256_loadu_pd(U + off + 12);

        for (size_t b = 0; b < n_draws; ++b) {
            const double* sg = signs_blk + b * P;
            __m256d a0 = u0_0, a1 = u0_1, a2 = u0_2, a3 = u0_3;
            for (size_t d = 1; d < P; ++d) {
                const __m256d vs = _mm256_set1_pd(sg[d]);
                const double* ur = U + d * TILE_W + off;
                a0 = _mm256_fmadd_pd(vs, _mm256_loadu_pd(ur + 0), a0);
                a1 = _mm256_fmadd_pd(vs, _mm256_loadu_pd(ur + 4), a1);
                a2 = _mm256_fmadd_pd(vs, _mm256_loadu_pd(ur + 8), a2);
                a3 = _mm256_fmadd_pd(vs, _mm256_loadu_pd(ur + 12), a3);
            }
            a0 = _mm256_andnot_pd(vneg0, a0); a1 = _mm256_andnot_pd(vneg0, a1);
            a2 = _mm256_andnot_pd(vneg0, a2); a3 = _mm256_andnot_pd(vneg0, a3);
            const __m256d gt0 = _mm256_cmp_pd(a0, vhi0, _CMP_GT_OQ);
            const __m256d ge0 = _mm256_cmp_pd(a0, vlo0, _CMP_GE_OQ);
            const __m256d gt1 = _mm256_cmp_pd(a1, vhi1, _CMP_GT_OQ);
            const __m256d ge1 = _mm256_cmp_pd(a1, vlo1, _CMP_GE_OQ);
            const __m256d gt2 = _mm256_cmp_pd(a2, vhi2, _CMP_GT_OQ);
            const __m256d ge2 = _mm256_cmp_pd(a2, vlo2, _CMP_GE_OQ);
            const __m256d gt3 = _mm256_cmp_pd(a3, vhi3, _CMP_GT_OQ);
            const __m256d ge3 = _mm256_cmp_pd(a3, vlo3, _CMP_GE_OQ);
            vs0 = _mm256_sub_epi64(vs0, _mm256_castpd_si256(gt0));
            vt0 = _mm256_sub_epi64(vt0, _mm256_castpd_si256(_mm256_andnot_pd(gt0, ge0)));
            vs1 = _mm256_sub_epi64(vs1, _mm256_castpd_si256(gt1));
            vt1 = _mm256_sub_epi64(vt1, _mm256_castpd_si256(_mm256_andnot_pd(gt1, ge1)));
            vs2 = _mm256_sub_epi64(vs2, _mm256_castpd_si256(gt2));
            vt2 = _mm256_sub_epi64(vt2, _mm256_castpd_si256(_mm256_andnot_pd(gt2, ge2)));
            vs3 = _mm256_sub_epi64(vs3, _mm256_castpd_si256(gt3));
            vt3 = _mm256_sub_epi64(vt3, _mm256_castpd_si256(_mm256_andnot_pd(gt3, ge3)));
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 0), vs0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 4), vs1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 8), vs2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 12), vs3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 0), vt0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 4), vt1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 8), vt2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 12), vt3);
    }
}
#endif

#if QUICKMAFFS_EXACT_HAS_AVX512
QUICKMAFFS_TARGET_AVX512 QUICKMAFFS_NOINLINE
static void signflip_mc_block32_avx512(
    const double* U,
    size_t P,
    const double* signs_blk,
    size_t n_draws,
    const double lo[TILE_W],
    const double hi[TILE_W],
    uint64_t cnt_strict[TILE_W],
    uint64_t cnt_tie[TILE_W]
) {
    const __m512d vneg0 = _mm512_set1_pd(-0.0);
    const __m512i vones = _mm512_set1_epi64(1);
    const __m512d vlo0 = _mm512_loadu_pd(lo + 0);
    const __m512d vlo1 = _mm512_loadu_pd(lo + 8);
    const __m512d vlo2 = _mm512_loadu_pd(lo + 16);
    const __m512d vlo3 = _mm512_loadu_pd(lo + 24);
    const __m512d vhi0 = _mm512_loadu_pd(hi + 0);
    const __m512d vhi1 = _mm512_loadu_pd(hi + 8);
    const __m512d vhi2 = _mm512_loadu_pd(hi + 16);
    const __m512d vhi3 = _mm512_loadu_pd(hi + 24);

    __m512i vs0 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_strict + 0));
    __m512i vs1 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_strict + 8));
    __m512i vs2 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_strict + 16));
    __m512i vs3 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_strict + 24));
    __m512i vt0 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_tie + 0));
    __m512i vt1 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_tie + 8));
    __m512i vt2 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_tie + 16));
    __m512i vt3 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_tie + 24));

    const __m512d u0_0 = _mm512_loadu_pd(U + 0);
    const __m512d u0_1 = _mm512_loadu_pd(U + 8);
    const __m512d u0_2 = _mm512_loadu_pd(U + 16);
    const __m512d u0_3 = _mm512_loadu_pd(U + 24);

    for (size_t b = 0; b < n_draws; ++b) {
        const double* sg = signs_blk + b * P;
        __m512d a0 = u0_0, a1 = u0_1, a2 = u0_2, a3 = u0_3;
        for (size_t d = 1; d < P; ++d) {
            const __m512d vs = _mm512_set1_pd(sg[d]);
            const double* ur = U + d * TILE_W;
            a0 = _mm512_fmadd_pd(vs, _mm512_loadu_pd(ur + 0), a0);
            a1 = _mm512_fmadd_pd(vs, _mm512_loadu_pd(ur + 8), a1);
            a2 = _mm512_fmadd_pd(vs, _mm512_loadu_pd(ur + 16), a2);
            a3 = _mm512_fmadd_pd(vs, _mm512_loadu_pd(ur + 24), a3);
        }
        a0 = _mm512_andnot_pd(vneg0, a0); a1 = _mm512_andnot_pd(vneg0, a1);
        a2 = _mm512_andnot_pd(vneg0, a2); a3 = _mm512_andnot_pd(vneg0, a3);
        const __mmask8 gt0 = _mm512_cmp_pd_mask(a0, vhi0, _CMP_GT_OQ);
        const __mmask8 ge0 = _mm512_cmp_pd_mask(a0, vlo0, _CMP_GE_OQ);
        const __mmask8 gt1 = _mm512_cmp_pd_mask(a1, vhi1, _CMP_GT_OQ);
        const __mmask8 ge1 = _mm512_cmp_pd_mask(a1, vlo1, _CMP_GE_OQ);
        const __mmask8 gt2 = _mm512_cmp_pd_mask(a2, vhi2, _CMP_GT_OQ);
        const __mmask8 ge2 = _mm512_cmp_pd_mask(a2, vlo2, _CMP_GE_OQ);
        const __mmask8 gt3 = _mm512_cmp_pd_mask(a3, vhi3, _CMP_GT_OQ);
        const __mmask8 ge3 = _mm512_cmp_pd_mask(a3, vlo3, _CMP_GE_OQ);
        vs0 = _mm512_mask_add_epi64(vs0, gt0, vs0, vones);
        vt0 = _mm512_mask_add_epi64(vt0, static_cast<__mmask8>(ge0 & ~gt0), vt0, vones);
        vs1 = _mm512_mask_add_epi64(vs1, gt1, vs1, vones);
        vt1 = _mm512_mask_add_epi64(vt1, static_cast<__mmask8>(ge1 & ~gt1), vt1, vones);
        vs2 = _mm512_mask_add_epi64(vs2, gt2, vs2, vones);
        vt2 = _mm512_mask_add_epi64(vt2, static_cast<__mmask8>(ge2 & ~gt2), vt2, vones);
        vs3 = _mm512_mask_add_epi64(vs3, gt3, vs3, vones);
        vt3 = _mm512_mask_add_epi64(vt3, static_cast<__mmask8>(ge3 & ~gt3), vt3, vones);
    }

    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 0), vs0);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 8), vs1);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 16), vs2);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 24), vs3);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 0), vt0);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 8), vt1);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 16), vt2);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 24), vt3);
}
#endif

// ===========================================================================
// 2. Exact Two-Arm Combinatorial Permutation Kernel (Revolving-Door + MC)
// ===========================================================================

static inline uint64_t binom_capped(size_t n, size_t k, uint64_t cap) {
    if (k > n) return 0;
    if (k > n - k) k = n - k;
    __uint128_t res = 1;
    for (size_t i = 1; i <= k; ++i) {
        res = (res * static_cast<__uint128_t>(n - k + i)) / static_cast<__uint128_t>(i);
        if (res > static_cast<__uint128_t>(cap)) return cap + 1;
    }
    return static_cast<uint64_t>(res);
}

struct SwapStep {
    uint32_t rem;
    uint32_t add;
};

constexpr size_t REVDOOR_REFRESH_STRIDE = 128;

// Precomputed revolving-door swap schedule plus exact 128-step subset checkpoints
// so the hot SIMD loop performs zero active-set bookkeeping and zero branching!
struct RevDoorPlan {
    std::vector<SwapStep> swaps;
    std::vector<uint32_t> checkpoints;  // flattened [n_chunks * k_small]
    size_t k_small = 0;
};

static void revdoor_rev(uint32_t n, uint32_t k, uint32_t offset, std::vector<SwapStep>& out);

static void revdoor_fwd(uint32_t n, uint32_t k, uint32_t offset, std::vector<SwapStep>& out) {
    if (k == 0 || k >= n) return;
    if (k == 1) {
        for (uint32_t i = 0; i + 1 < n; ++i) {
            out.push_back({offset + i, offset + i + 1});
        }
        return;
    }
    if (k == n - 1) {
        uint32_t missing = n - 1;
        for (uint32_t next_miss = 0; next_miss < n - 1; ++next_miss) {
            out.push_back({offset + next_miss, offset + missing});
            missing = next_miss;
        }
        return;
    }
    revdoor_fwd(n - 1, k, offset, out);
    out.push_back({offset + (k - 2), offset + (n - 1)});
    revdoor_rev(n - 1, k - 1, offset, out);
}

static void revdoor_rev(uint32_t n, uint32_t k, uint32_t offset, std::vector<SwapStep>& out) {
    if (k == 0 || k >= n) return;
    if (k == 1) {
        for (uint32_t i = n - 1; i > 0; --i) {
            out.push_back({offset + i, offset + i - 1});
        }
        return;
    }
    if (k == n - 1) {
        uint32_t missing = n - 2;
        for (uint32_t step = n - 2; step > 0; --step) {
            const uint32_t next_miss = step - 1;
            out.push_back({offset + next_miss, offset + missing});
            missing = next_miss;
        }
        out.push_back({offset + (n - 1), offset + missing});
        return;
    }
    revdoor_fwd(n - 1, k - 1, offset, out);
    out.push_back({offset + (n - 1), offset + (k - 2)});
    revdoor_rev(n - 1, k, offset, out);
}

static RevDoorPlan build_revdoor_plan(size_t N, size_t k_small, bool balanced, uint64_t full_comb) {
    RevDoorPlan plan;
    plan.k_small = k_small;
    if (balanced) {
        const uint64_t m_half = full_comb / 2ULL;
        if (m_half > 1ULL) plan.swaps.reserve(static_cast<size_t>(m_half - 1ULL));
        revdoor_fwd(static_cast<uint32_t>(N - 1u), static_cast<uint32_t>(k_small - 1u), 1u, plan.swaps);
    } else {
        if (full_comb > 1ULL) plan.swaps.reserve(static_cast<size_t>(full_comb - 1ULL));
        revdoor_fwd(static_cast<uint32_t>(N), static_cast<uint32_t>(k_small), 0u, plan.swaps);
    }

    const size_t n_swaps = plan.swaps.size();
    const size_t n_chunks = (n_swaps + REVDOOR_REFRESH_STRIDE - 1u) / REVDOOR_REFRESH_STRIDE;
    plan.checkpoints.resize(n_chunks * k_small);

    std::vector<uint32_t> active(k_small);
    std::vector<uint32_t> pos(N, 0u);
    for (size_t i = 0; i < k_small; ++i) {
        active[i] = static_cast<uint32_t>(i);
        pos[i] = static_cast<uint32_t>(i);
    }

    for (size_t s = 0; s < n_swaps; ++s) {
        if ((s % REVDOOR_REFRESH_STRIDE) == 0u) {
            const size_t chk = s / REVDOOR_REFRESH_STRIDE;
            std::memcpy(plan.checkpoints.data() + chk * k_small, active.data(), k_small * sizeof(uint32_t));
        }
        const uint32_t rem = plan.swaps[s].rem;
        const uint32_t add = plan.swaps[s].add;
        const uint32_t p = pos[rem];
        active[p] = add;
        pos[add] = p;
    }

    return plan;
}

struct PermTilePrep32 {
    uint8_t status[TILE_W];  // 0 = active, 1 = non-finite, 2 = constant
    alignas(64) double diff_obs[TILE_W];
    alignas(64) double t_obs[TILE_W];
    alignas(64) double lo[TILE_W];
    alignas(64) double hi[TILE_W];
};

// Overflow-safe, shift-invariant, subnormal-safe two-pass centering with exact
// power-of-2 mantissa-preserving scaling (ldexp).
static inline void prepare_perm_tile32(
    const double* scores_soa,
    size_t N,
    size_t G,
    size_t g0,
    size_t width,
    const std::vector<size_t>& row_order,
    size_t k_small,
    bool small_is_arm1,
    size_t n0,
    size_t n1,
    double tol_rel,
    double* U,  // [N * 32]
    PermTilePrep32& prep
) {
    double max_raw[TILE_W];
    int raw_exp[TILE_W];
    double mean0[TILE_W];
    double corr[TILE_W];
    double sum_arm1[TILE_W];
    double sum_arm0[TILE_W];
    double max_abs_c[TILE_W];
    int c_exp[TILE_W];
    double sum_c_small[TILE_W];
    double sum_u_small[TILE_W];
    const double inv_n = 1.0 / static_cast<double>(N);
    const double inv_n0 = 1.0 / static_cast<double>(n0);
    const double inv_n1 = 1.0 / static_cast<double>(n1);

    for (size_t l = 0; l < TILE_W; ++l) {
        prep.status[l] = (l < width) ? 0 : 2;
        prep.diff_obs[l] = 0.0;
        prep.t_obs[l] = 0.0;
        prep.lo[l] = 0.0;
        prep.hi[l] = 0.0;
        max_raw[l] = 0.0;
        raw_exp[l] = 0;
        mean0[l] = 0.0;
        corr[l] = 0.0;
        sum_arm1[l] = 0.0;
        sum_arm0[l] = 0.0;
        max_abs_c[l] = 0.0;
        c_exp[l] = 0;
        sum_c_small[l] = 0.0;
        sum_u_small[l] = 0.0;
    }

    for (size_t pos = 0; pos < N; ++pos) {
        const size_t orig_i = row_order[pos];
        const double* row = scores_soa + orig_i * G + g0;
        for (size_t l = 0; l < width; ++l) {
            const double v = row[l];
            if (!std::isfinite(v)) {
                prep.status[l] = 1;
            } else {
                const double av = std::abs(v);
                if (av > max_raw[l]) max_raw[l] = av;
            }
        }
    }

    double rs1[TILE_W] = {};
    double rs2[TILE_W] = {};
    for (size_t l = 0; l < width; ++l) {
        if (prep.status[l] == 0) {
            if (max_raw[l] == 0.0) {
                prep.status[l] = 2;
            } else {
                std::frexp(max_raw[l], &raw_exp[l]);
                pow2_scale_pair(-raw_exp[l], rs1[l], rs2[l]);
            }
        }
    }

    // Pass 1 in power-of-2 normalized space: zero overflow on 1e308, zero underflow on subnormals!
    for (size_t pos = 0; pos < N; ++pos) {
        const size_t orig_i = row_order[pos];
        const double* row = scores_soa + orig_i * G + g0;
        double* u_row = U + pos * TILE_W;
        for (size_t l = 0; l < width; ++l) {
            const double vs = (prep.status[l] == 0) ? ((row[l] * rs1[l]) * rs2[l]) : 0.0;
            u_row[l] = vs;
            mean0[l] += vs * inv_n;
        }
        for (size_t l = width; l < TILE_W; ++l) u_row[l] = 0.0;
    }

    // Pass 2: subtract mean0 to cancel large shifts (e.g. +1e16), then refine mean correction
    for (size_t pos = 0; pos < N; ++pos) {
        const bool is_arm1 = (pos < k_small) ? small_is_arm1 : !small_is_arm1;
        double* u_row = U + pos * TILE_W;
        for (size_t l = 0; l < width; ++l) {
            if (prep.status[l] == 0) {
                const double r = u_row[l] - mean0[l];
                u_row[l] = r;
                corr[l] += r * inv_n;
                if (is_arm1) sum_arm1[l] += r;
                else sum_arm0[l] += r;
            }
        }
    }

    for (size_t l = 0; l < width; ++l) {
        if (prep.status[l] == 0) {
            prep.diff_obs[l] = std::ldexp(sum_arm1[l] * inv_n1 - sum_arm0[l] * inv_n0, raw_exp[l]);
        }
    }

    for (size_t pos = 0; pos < N; ++pos) {
        double* u_row = U + pos * TILE_W;
        for (size_t l = 0; l < width; ++l) {
            if (prep.status[l] == 0) {
                const double c = u_row[l] - corr[l];
                u_row[l] = c;
                const double ac = std::abs(c);
                if (ac > max_abs_c[l]) max_abs_c[l] = ac;
            }
        }
    }

    double cs1[TILE_W] = {};
    double cs2[TILE_W] = {};
    double max_u_c[TILE_W] = {};
    for (size_t l = 0; l < width; ++l) {
        if (prep.status[l] == 0) {
            if (max_abs_c[l] == 0.0) {
                prep.status[l] = 2;
            } else {
                max_u_c[l] = std::frexp(max_abs_c[l], &c_exp[l]);
                pow2_scale_pair(-c_exp[l], cs1[l], cs2[l]);
            }
        }
    }

    for (size_t pos = 0; pos < N; ++pos) {
        double* u_row = U + pos * TILE_W;
        for (size_t l = 0; l < width; ++l) {
            if (prep.status[l] == 0) {
                const double c = u_row[l];
                const double u = (c * cs1[l]) * cs2[l];
                u_row[l] = u;
                if (pos < k_small) {
                    sum_c_small[l] += c;
                    sum_u_small[l] += u;
                }
            } else {
                u_row[l] = 0.0;
            }
        }
    }

    for (size_t l = 0; l < width; ++l) {
        if (prep.status[l] == 0) {
            const double t_raw = std::ldexp(sum_c_small[l], raw_exp[l]);
            prep.t_obs[l] = small_is_arm1 ? t_raw : -t_raw;
            const double abs_u = std::abs(sum_u_small[l]);
            const double tol_u = tol_rel * std::max(max_u_c[l], abs_u);
            prep.lo[l] = abs_u - tol_u;
            prep.hi[l] = abs_u + tol_u;
        } else if (prep.status[l] == 1) {
            prep.diff_obs[l] = std::numeric_limits<double>::quiet_NaN();
            prep.t_obs[l] = std::numeric_limits<double>::quiet_NaN();
        } else {
            prep.diff_obs[l] = 0.0;
            prep.t_obs[l] = 0.0;
        }
    }
}

static inline void finalize_perm_tile32(
    size_t g0,
    size_t width,
    const PermTilePrep32& prep,
    const uint64_t cnt_strict[TILE_W],
    const uint64_t cnt_tie[TILE_W],
    uint64_t n_total,
    uint64_t mult,
    bool is_exact,
    double* out_diff_obs,
    double* out_t_obs,
    double* out_p_exact,
    double* out_p_mid,
    uint64_t* out_b_strict,
    uint64_t* out_b_tie,
    uint64_t* out_n_total,
    uint8_t* out_is_exact
) {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double denom = is_exact ? static_cast<double>(n_total)
                                  : static_cast<double>(n_total + 1ULL);
    for (size_t l = 0; l < width; ++l) {
        const size_t g = g0 + l;
        if (prep.status[l] == 1) {
            if (out_diff_obs) out_diff_obs[g] = qnan;
            if (out_t_obs) out_t_obs[g] = qnan;
            out_p_exact[g] = qnan;
            if (out_p_mid) out_p_mid[g] = qnan;
            if (out_b_strict) out_b_strict[g] = 0;
            if (out_b_tie) out_b_tie[g] = 0;
            if (out_n_total) out_n_total[g] = 0;
            if (out_is_exact) out_is_exact[g] = 0;
            continue;
        }
        uint64_t bs = cnt_strict[l] * mult;
        uint64_t bt = cnt_tie[l] * mult;
        if (prep.status[l] == 2) {
            bs = 0;
            bt = n_total;
        }
        const double p_ex = is_exact
            ? static_cast<double>(bs + bt) / denom
            : static_cast<double>(bs + bt + 1ULL) / denom;
        const double p_md = is_exact
            ? (static_cast<double>(bs) + 0.5 * static_cast<double>(bt)) / denom
            : (static_cast<double>(bs) + 0.5 * static_cast<double>(bt + 1ULL)) / denom;

        if (out_diff_obs) out_diff_obs[g] = prep.diff_obs[l];
        if (out_t_obs) out_t_obs[g] = prep.t_obs[l];
        out_p_exact[g] = std::clamp(p_ex, 0.0, 1.0);
        if (out_p_mid) out_p_mid[g] = std::clamp(p_md, 0.0, 1.0);
        if (out_b_strict) out_b_strict[g] = bs;
        if (out_b_tie) out_b_tie[g] = bt;
        if (out_n_total) out_n_total[g] = n_total;
        if (out_is_exact) out_is_exact[g] = is_exact ? 1 : 0;
    }
}

// --- Exact Revolving-Door Tile Kernels (32 features, zero hot-loop branches) ---

QUICKMAFFS_NOINLINE
static void perm_revdoor_tile32_scalar(
    const double* U,
    const RevDoorPlan& plan,
    const double lo[TILE_W],
    const double hi[TILE_W],
    uint64_t cnt_strict[TILE_W],
    uint64_t cnt_tie[TILE_W]
) {
    for (size_t l = 0; l < TILE_W; ++l) {
        cnt_strict[l] = 0;
        cnt_tie[l] = 1;
    }
    const size_t n_swaps = plan.swaps.size();
    if (n_swaps == 0) return;

    const size_t k_small = plan.k_small;
    const size_t n_chunks = (n_swaps + REVDOOR_REFRESH_STRIDE - 1u) / REVDOOR_REFRESH_STRIDE;

    for (size_t chk = 0; chk < n_chunks; ++chk) {
        const size_t s0 = chk * REVDOOR_REFRESH_STRIDE;
        const size_t s1 = std::min(n_swaps, s0 + REVDOOR_REFRESH_STRIDE);
        const uint32_t* act = plan.checkpoints.data() + chk * k_small;

        double cur[TILE_W] = {};
        for (size_t j = 0; j < k_small; ++j) {
            const double* ur = U + static_cast<size_t>(act[j]) * TILE_W;
            for (size_t l = 0; l < TILE_W; ++l) cur[l] += ur[l];
        }

        for (size_t s = s0; s < s1; ++s) {
            const double* u_rem = U + static_cast<size_t>(plan.swaps[s].rem) * TILE_W;
            const double* u_add = U + static_cast<size_t>(plan.swaps[s].add) * TILE_W;
            for (size_t l = 0; l < TILE_W; ++l) {
                cur[l] += u_add[l] - u_rem[l];
                const double av = std::abs(cur[l]);
                if (av > hi[l]) cnt_strict[l] += 1;
                else if (av >= lo[l]) cnt_tie[l] += 1;
            }
        }
    }
}

#if QUICKMAFFS_EXACT_HAS_AVX2
QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static void perm_revdoor_tile32_avx2(
    const double* U,
    const RevDoorPlan& plan,
    const double lo[TILE_W],
    const double hi[TILE_W],
    uint64_t cnt_strict[TILE_W],
    uint64_t cnt_tie[TILE_W]
) {
    for (size_t l = 0; l < TILE_W; ++l) {
        cnt_strict[l] = 0;
        cnt_tie[l] = 1;
    }
    const size_t n_swaps = plan.swaps.size();
    if (n_swaps == 0) return;

    const size_t k_small = plan.k_small;
    const size_t n_chunks = (n_swaps + REVDOOR_REFRESH_STRIDE - 1u) / REVDOOR_REFRESH_STRIDE;
    const __m256d vneg0 = _mm256_set1_pd(-0.0);

    for (size_t half = 0; half < 2; ++half) {
        const size_t off = half * 16u;
        const __m256d vlo0 = _mm256_loadu_pd(lo + off + 0);
        const __m256d vlo1 = _mm256_loadu_pd(lo + off + 4);
        const __m256d vlo2 = _mm256_loadu_pd(lo + off + 8);
        const __m256d vlo3 = _mm256_loadu_pd(lo + off + 12);
        const __m256d vhi0 = _mm256_loadu_pd(hi + off + 0);
        const __m256d vhi1 = _mm256_loadu_pd(hi + off + 4);
        const __m256d vhi2 = _mm256_loadu_pd(hi + off + 8);
        const __m256d vhi3 = _mm256_loadu_pd(hi + off + 12);

        __m256i vs0 = _mm256_setzero_si256();
        __m256i vs1 = _mm256_setzero_si256();
        __m256i vs2 = _mm256_setzero_si256();
        __m256i vs3 = _mm256_setzero_si256();
        __m256i vt0 = _mm256_set1_epi64x(1);
        __m256i vt1 = _mm256_set1_epi64x(1);
        __m256i vt2 = _mm256_set1_epi64x(1);
        __m256i vt3 = _mm256_set1_epi64x(1);

        for (size_t chk = 0; chk < n_chunks; ++chk) {
            const size_t s0 = chk * REVDOOR_REFRESH_STRIDE;
            const size_t s1 = std::min(n_swaps, s0 + REVDOOR_REFRESH_STRIDE);
            const uint32_t* act = plan.checkpoints.data() + chk * k_small;

            __m256d c0 = _mm256_setzero_pd();
            __m256d c1 = _mm256_setzero_pd();
            __m256d c2 = _mm256_setzero_pd();
            __m256d c3 = _mm256_setzero_pd();
            for (size_t j = 0; j < k_small; ++j) {
                const double* ur = U + static_cast<size_t>(act[j]) * TILE_W + off;
                c0 = _mm256_add_pd(c0, _mm256_loadu_pd(ur + 0));
                c1 = _mm256_add_pd(c1, _mm256_loadu_pd(ur + 4));
                c2 = _mm256_add_pd(c2, _mm256_loadu_pd(ur + 8));
                c3 = _mm256_add_pd(c3, _mm256_loadu_pd(ur + 12));
            }

            for (size_t s = s0; s < s1; ++s) {
                const double* u_rem = U + static_cast<size_t>(plan.swaps[s].rem) * TILE_W + off;
                const double* u_add = U + static_cast<size_t>(plan.swaps[s].add) * TILE_W + off;
                c0 = _mm256_add_pd(c0, _mm256_sub_pd(_mm256_loadu_pd(u_add + 0), _mm256_loadu_pd(u_rem + 0)));
                c1 = _mm256_add_pd(c1, _mm256_sub_pd(_mm256_loadu_pd(u_add + 4), _mm256_loadu_pd(u_rem + 4)));
                c2 = _mm256_add_pd(c2, _mm256_sub_pd(_mm256_loadu_pd(u_add + 8), _mm256_loadu_pd(u_rem + 8)));
                c3 = _mm256_add_pd(c3, _mm256_sub_pd(_mm256_loadu_pd(u_add + 12), _mm256_loadu_pd(u_rem + 12)));
                const __m256d a0 = _mm256_andnot_pd(vneg0, c0);
                const __m256d a1 = _mm256_andnot_pd(vneg0, c1);
                const __m256d a2 = _mm256_andnot_pd(vneg0, c2);
                const __m256d a3 = _mm256_andnot_pd(vneg0, c3);
                const __m256d gt0 = _mm256_cmp_pd(a0, vhi0, _CMP_GT_OQ);
                const __m256d ge0 = _mm256_cmp_pd(a0, vlo0, _CMP_GE_OQ);
                const __m256d gt1 = _mm256_cmp_pd(a1, vhi1, _CMP_GT_OQ);
                const __m256d ge1 = _mm256_cmp_pd(a1, vlo1, _CMP_GE_OQ);
                const __m256d gt2 = _mm256_cmp_pd(a2, vhi2, _CMP_GT_OQ);
                const __m256d ge2 = _mm256_cmp_pd(a2, vlo2, _CMP_GE_OQ);
                const __m256d gt3 = _mm256_cmp_pd(a3, vhi3, _CMP_GT_OQ);
                const __m256d ge3 = _mm256_cmp_pd(a3, vlo3, _CMP_GE_OQ);
                vs0 = _mm256_sub_epi64(vs0, _mm256_castpd_si256(gt0));
                vt0 = _mm256_sub_epi64(vt0, _mm256_castpd_si256(_mm256_andnot_pd(gt0, ge0)));
                vs1 = _mm256_sub_epi64(vs1, _mm256_castpd_si256(gt1));
                vt1 = _mm256_sub_epi64(vt1, _mm256_castpd_si256(_mm256_andnot_pd(gt1, ge1)));
                vs2 = _mm256_sub_epi64(vs2, _mm256_castpd_si256(gt2));
                vt2 = _mm256_sub_epi64(vt2, _mm256_castpd_si256(_mm256_andnot_pd(gt2, ge2)));
                vs3 = _mm256_sub_epi64(vs3, _mm256_castpd_si256(gt3));
                vt3 = _mm256_sub_epi64(vt3, _mm256_castpd_si256(_mm256_andnot_pd(gt3, ge3)));
            }
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 0), vs0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 4), vs1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 8), vs2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 12), vs3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 0), vt0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 4), vt1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 8), vt2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 12), vt3);
    }
}
#endif

#if QUICKMAFFS_EXACT_HAS_AVX512
QUICKMAFFS_TARGET_AVX512 QUICKMAFFS_NOINLINE
static void perm_revdoor_tile32_avx512(
    const double* U,
    const RevDoorPlan& plan,
    const double lo[TILE_W],
    const double hi[TILE_W],
    uint64_t cnt_strict[TILE_W],
    uint64_t cnt_tie[TILE_W]
) {
    for (size_t l = 0; l < TILE_W; ++l) {
        cnt_strict[l] = 0;
        cnt_tie[l] = 1;
    }
    const size_t n_swaps = plan.swaps.size();
    if (n_swaps == 0) return;

    const size_t k_small = plan.k_small;
    const size_t n_chunks = (n_swaps + REVDOOR_REFRESH_STRIDE - 1u) / REVDOOR_REFRESH_STRIDE;

    const __m512d vneg0 = _mm512_set1_pd(-0.0);
    const __m512i vones = _mm512_set1_epi64(1);
    const __m512d vlo0 = _mm512_loadu_pd(lo + 0);
    const __m512d vlo1 = _mm512_loadu_pd(lo + 8);
    const __m512d vlo2 = _mm512_loadu_pd(lo + 16);
    const __m512d vlo3 = _mm512_loadu_pd(lo + 24);
    const __m512d vhi0 = _mm512_loadu_pd(hi + 0);
    const __m512d vhi1 = _mm512_loadu_pd(hi + 8);
    const __m512d vhi2 = _mm512_loadu_pd(hi + 16);
    const __m512d vhi3 = _mm512_loadu_pd(hi + 24);

    __m512i vs0 = _mm512_setzero_si512();
    __m512i vs1 = _mm512_setzero_si512();
    __m512i vs2 = _mm512_setzero_si512();
    __m512i vs3 = _mm512_setzero_si512();
    __m512i vt0 = _mm512_set1_epi64(1);
    __m512i vt1 = _mm512_set1_epi64(1);
    __m512i vt2 = _mm512_set1_epi64(1);
    __m512i vt3 = _mm512_set1_epi64(1);

    for (size_t chk = 0; chk < n_chunks; ++chk) {
        const size_t s0 = chk * REVDOOR_REFRESH_STRIDE;
        const size_t s1 = std::min(n_swaps, s0 + REVDOOR_REFRESH_STRIDE);
        const uint32_t* act = plan.checkpoints.data() + chk * k_small;

        __m512d c0 = _mm512_setzero_pd();
        __m512d c1 = _mm512_setzero_pd();
        __m512d c2 = _mm512_setzero_pd();
        __m512d c3 = _mm512_setzero_pd();
        for (size_t j = 0; j < k_small; ++j) {
            const double* ur = U + static_cast<size_t>(act[j]) * TILE_W;
            c0 = _mm512_add_pd(c0, _mm512_loadu_pd(ur + 0));
            c1 = _mm512_add_pd(c1, _mm512_loadu_pd(ur + 8));
            c2 = _mm512_add_pd(c2, _mm512_loadu_pd(ur + 16));
            c3 = _mm512_add_pd(c3, _mm512_loadu_pd(ur + 24));
        }

        for (size_t s = s0; s < s1; ++s) {
            const double* u_rem = U + static_cast<size_t>(plan.swaps[s].rem) * TILE_W;
            const double* u_add = U + static_cast<size_t>(plan.swaps[s].add) * TILE_W;
            c0 = _mm512_add_pd(c0, _mm512_sub_pd(_mm512_loadu_pd(u_add + 0), _mm512_loadu_pd(u_rem + 0)));
            c1 = _mm512_add_pd(c1, _mm512_sub_pd(_mm512_loadu_pd(u_add + 8), _mm512_loadu_pd(u_rem + 8)));
            c2 = _mm512_add_pd(c2, _mm512_sub_pd(_mm512_loadu_pd(u_add + 16), _mm512_loadu_pd(u_rem + 16)));
            c3 = _mm512_add_pd(c3, _mm512_sub_pd(_mm512_loadu_pd(u_add + 24), _mm512_loadu_pd(u_rem + 24)));
            const __m512d a0 = _mm512_andnot_pd(vneg0, c0);
            const __m512d a1 = _mm512_andnot_pd(vneg0, c1);
            const __m512d a2 = _mm512_andnot_pd(vneg0, c2);
            const __m512d a3 = _mm512_andnot_pd(vneg0, c3);
            const __mmask8 gt0 = _mm512_cmp_pd_mask(a0, vhi0, _CMP_GT_OQ);
            const __mmask8 ge0 = _mm512_cmp_pd_mask(a0, vlo0, _CMP_GE_OQ);
            const __mmask8 gt1 = _mm512_cmp_pd_mask(a1, vhi1, _CMP_GT_OQ);
            const __mmask8 ge1 = _mm512_cmp_pd_mask(a1, vlo1, _CMP_GE_OQ);
            const __mmask8 gt2 = _mm512_cmp_pd_mask(a2, vhi2, _CMP_GT_OQ);
            const __mmask8 ge2 = _mm512_cmp_pd_mask(a2, vlo2, _CMP_GE_OQ);
            const __mmask8 gt3 = _mm512_cmp_pd_mask(a3, vhi3, _CMP_GT_OQ);
            const __mmask8 ge3 = _mm512_cmp_pd_mask(a3, vlo3, _CMP_GE_OQ);
            vs0 = _mm512_mask_add_epi64(vs0, gt0, vs0, vones);
            vt0 = _mm512_mask_add_epi64(vt0, static_cast<__mmask8>(ge0 & ~gt0), vt0, vones);
            vs1 = _mm512_mask_add_epi64(vs1, gt1, vs1, vones);
            vt1 = _mm512_mask_add_epi64(vt1, static_cast<__mmask8>(ge1 & ~gt1), vt1, vones);
            vs2 = _mm512_mask_add_epi64(vs2, gt2, vs2, vones);
            vt2 = _mm512_mask_add_epi64(vt2, static_cast<__mmask8>(ge2 & ~gt2), vt2, vones);
            vs3 = _mm512_mask_add_epi64(vs3, gt3, vs3, vones);
            vt3 = _mm512_mask_add_epi64(vt3, static_cast<__mmask8>(ge3 & ~gt3), vt3, vones);
        }
    }

    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 0), vs0);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 8), vs1);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 16), vs2);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 24), vs3);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 0), vt0);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 8), vt1);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 16), vt2);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 24), vt3);
}
#endif

// --- Deterministic Fisher-Yates MC Two-Arm Permutation Block Kernels ---

static inline void generate_mc_perm_block(
    uint64_t seed,
    uint64_t blk_idx,
    size_t n_draws,
    size_t N,
    size_t k_small,
    std::vector<uint32_t>& idx_buf,
    std::vector<uint32_t>& perm_scratch
) {
    idx_buf.resize(n_draws * k_small);
    perm_scratch.resize(N);
    Xoshiro256pp rng(derive_block_seed(seed, blk_idx, 0x2a4b6c8d20260002ULL));
    for (size_t i = 0; i < N; ++i) perm_scratch[i] = static_cast<uint32_t>(i);
    for (size_t b = 0; b < n_draws; ++b) {
        uint32_t* dst = idx_buf.data() + b * k_small;
        for (size_t j = 0; j < k_small; ++j) {
            const size_t r = j + static_cast<size_t>(rng.bounded(static_cast<uint64_t>(N - j)));
            std::swap(perm_scratch[j], perm_scratch[r]);
            dst[j] = perm_scratch[j];
        }
    }
}

QUICKMAFFS_NOINLINE
static void perm_mc_block32_scalar(
    const double* U,
    size_t k_small,
    const uint32_t* idx_blk,
    size_t n_draws,
    const double lo[TILE_W],
    const double hi[TILE_W],
    uint64_t cnt_strict[TILE_W],
    uint64_t cnt_tie[TILE_W]
) {
    for (size_t b = 0; b < n_draws; ++b) {
        const uint32_t* sub = idx_blk + b * k_small;
        double acc[TILE_W] = {};
        for (size_t j = 0; j < k_small; ++j) {
            const double* ur = U + static_cast<size_t>(sub[j]) * TILE_W;
            for (size_t l = 0; l < TILE_W; ++l) acc[l] += ur[l];
        }
        for (size_t l = 0; l < TILE_W; ++l) {
            const double av = std::abs(acc[l]);
            if (av > hi[l]) cnt_strict[l] += 1;
            else if (av >= lo[l]) cnt_tie[l] += 1;
        }
    }
}

#if QUICKMAFFS_EXACT_HAS_AVX2
QUICKMAFFS_TARGET_AVX2 QUICKMAFFS_NOINLINE
static void perm_mc_block32_avx2(
    const double* U,
    size_t k_small,
    const uint32_t* idx_blk,
    size_t n_draws,
    const double lo[TILE_W],
    const double hi[TILE_W],
    uint64_t cnt_strict[TILE_W],
    uint64_t cnt_tie[TILE_W]
) {
    const __m256d vneg0 = _mm256_set1_pd(-0.0);
    for (size_t half = 0; half < 2; ++half) {
        const size_t off = half * 16u;
        const __m256d vlo0 = _mm256_loadu_pd(lo + off + 0);
        const __m256d vlo1 = _mm256_loadu_pd(lo + off + 4);
        const __m256d vlo2 = _mm256_loadu_pd(lo + off + 8);
        const __m256d vlo3 = _mm256_loadu_pd(lo + off + 12);
        const __m256d vhi0 = _mm256_loadu_pd(hi + off + 0);
        const __m256d vhi1 = _mm256_loadu_pd(hi + off + 4);
        const __m256d vhi2 = _mm256_loadu_pd(hi + off + 8);
        const __m256d vhi3 = _mm256_loadu_pd(hi + off + 12);

        __m256i vs0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_strict + off + 0));
        __m256i vs1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_strict + off + 4));
        __m256i vs2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_strict + off + 8));
        __m256i vs3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_strict + off + 12));
        __m256i vt0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_tie + off + 0));
        __m256i vt1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_tie + off + 4));
        __m256i vt2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_tie + off + 8));
        __m256i vt3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cnt_tie + off + 12));

        for (size_t b = 0; b < n_draws; ++b) {
            const uint32_t* sub = idx_blk + b * k_small;
            __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
            __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
            for (size_t j = 0; j < k_small; ++j) {
                const double* ur = U + static_cast<size_t>(sub[j]) * TILE_W + off;
                a0 = _mm256_add_pd(a0, _mm256_loadu_pd(ur + 0));
                a1 = _mm256_add_pd(a1, _mm256_loadu_pd(ur + 4));
                a2 = _mm256_add_pd(a2, _mm256_loadu_pd(ur + 8));
                a3 = _mm256_add_pd(a3, _mm256_loadu_pd(ur + 12));
            }
            a0 = _mm256_andnot_pd(vneg0, a0); a1 = _mm256_andnot_pd(vneg0, a1);
            a2 = _mm256_andnot_pd(vneg0, a2); a3 = _mm256_andnot_pd(vneg0, a3);
            const __m256d gt0 = _mm256_cmp_pd(a0, vhi0, _CMP_GT_OQ);
            const __m256d ge0 = _mm256_cmp_pd(a0, vlo0, _CMP_GE_OQ);
            const __m256d gt1 = _mm256_cmp_pd(a1, vhi1, _CMP_GT_OQ);
            const __m256d ge1 = _mm256_cmp_pd(a1, vlo1, _CMP_GE_OQ);
            const __m256d gt2 = _mm256_cmp_pd(a2, vhi2, _CMP_GT_OQ);
            const __m256d ge2 = _mm256_cmp_pd(a2, vlo2, _CMP_GE_OQ);
            const __m256d gt3 = _mm256_cmp_pd(a3, vhi3, _CMP_GT_OQ);
            const __m256d ge3 = _mm256_cmp_pd(a3, vlo3, _CMP_GE_OQ);
            vs0 = _mm256_sub_epi64(vs0, _mm256_castpd_si256(gt0));
            vt0 = _mm256_sub_epi64(vt0, _mm256_castpd_si256(_mm256_andnot_pd(gt0, ge0)));
            vs1 = _mm256_sub_epi64(vs1, _mm256_castpd_si256(gt1));
            vt1 = _mm256_sub_epi64(vt1, _mm256_castpd_si256(_mm256_andnot_pd(gt1, ge1)));
            vs2 = _mm256_sub_epi64(vs2, _mm256_castpd_si256(gt2));
            vt2 = _mm256_sub_epi64(vt2, _mm256_castpd_si256(_mm256_andnot_pd(gt2, ge2)));
            vs3 = _mm256_sub_epi64(vs3, _mm256_castpd_si256(gt3));
            vt3 = _mm256_sub_epi64(vt3, _mm256_castpd_si256(_mm256_andnot_pd(gt3, ge3)));
        }

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 0), vs0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 4), vs1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 8), vs2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_strict + off + 12), vs3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 0), vt0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 4), vt1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 8), vt2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cnt_tie + off + 12), vt3);
    }
}
#endif

#if QUICKMAFFS_EXACT_HAS_AVX512
QUICKMAFFS_TARGET_AVX512 QUICKMAFFS_NOINLINE
static void perm_mc_block32_avx512(
    const double* U,
    size_t k_small,
    const uint32_t* idx_blk,
    size_t n_draws,
    const double lo[TILE_W],
    const double hi[TILE_W],
    uint64_t cnt_strict[TILE_W],
    uint64_t cnt_tie[TILE_W]
) {
    const __m512d vneg0 = _mm512_set1_pd(-0.0);
    const __m512i vones = _mm512_set1_epi64(1);
    const __m512d vlo0 = _mm512_loadu_pd(lo + 0);
    const __m512d vlo1 = _mm512_loadu_pd(lo + 8);
    const __m512d vlo2 = _mm512_loadu_pd(lo + 16);
    const __m512d vlo3 = _mm512_loadu_pd(lo + 24);
    const __m512d vhi0 = _mm512_loadu_pd(hi + 0);
    const __m512d vhi1 = _mm512_loadu_pd(hi + 8);
    const __m512d vhi2 = _mm512_loadu_pd(hi + 16);
    const __m512d vhi3 = _mm512_loadu_pd(hi + 24);

    __m512i vs0 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_strict + 0));
    __m512i vs1 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_strict + 8));
    __m512i vs2 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_strict + 16));
    __m512i vs3 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_strict + 24));
    __m512i vt0 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_tie + 0));
    __m512i vt1 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_tie + 8));
    __m512i vt2 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_tie + 16));
    __m512i vt3 = _mm512_loadu_si512(reinterpret_cast<const void*>(cnt_tie + 24));

    for (size_t b = 0; b < n_draws; ++b) {
        const uint32_t* sub = idx_blk + b * k_small;
        __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
        __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
        for (size_t j = 0; j < k_small; ++j) {
            const double* ur = U + static_cast<size_t>(sub[j]) * TILE_W;
            a0 = _mm512_add_pd(a0, _mm512_loadu_pd(ur + 0));
            a1 = _mm512_add_pd(a1, _mm512_loadu_pd(ur + 8));
            a2 = _mm512_add_pd(a2, _mm512_loadu_pd(ur + 16));
            a3 = _mm512_add_pd(a3, _mm512_loadu_pd(ur + 24));
        }
        a0 = _mm512_andnot_pd(vneg0, a0); a1 = _mm512_andnot_pd(vneg0, a1);
        a2 = _mm512_andnot_pd(vneg0, a2); a3 = _mm512_andnot_pd(vneg0, a3);
        const __mmask8 gt0 = _mm512_cmp_pd_mask(a0, vhi0, _CMP_GT_OQ);
        const __mmask8 ge0 = _mm512_cmp_pd_mask(a0, vlo0, _CMP_GE_OQ);
        const __mmask8 gt1 = _mm512_cmp_pd_mask(a1, vhi1, _CMP_GT_OQ);
        const __mmask8 ge1 = _mm512_cmp_pd_mask(a1, vlo1, _CMP_GE_OQ);
        const __mmask8 gt2 = _mm512_cmp_pd_mask(a2, vhi2, _CMP_GT_OQ);
        const __mmask8 ge2 = _mm512_cmp_pd_mask(a2, vlo2, _CMP_GE_OQ);
        const __mmask8 gt3 = _mm512_cmp_pd_mask(a3, vhi3, _CMP_GT_OQ);
        const __mmask8 ge3 = _mm512_cmp_pd_mask(a3, vlo3, _CMP_GE_OQ);
        vs0 = _mm512_mask_add_epi64(vs0, gt0, vs0, vones);
        vt0 = _mm512_mask_add_epi64(vt0, static_cast<__mmask8>(ge0 & ~gt0), vt0, vones);
        vs1 = _mm512_mask_add_epi64(vs1, gt1, vs1, vones);
        vt1 = _mm512_mask_add_epi64(vt1, static_cast<__mmask8>(ge1 & ~gt1), vt1, vones);
        vs2 = _mm512_mask_add_epi64(vs2, gt2, vs2, vones);
        vt2 = _mm512_mask_add_epi64(vt2, static_cast<__mmask8>(ge2 & ~gt2), vt2, vones);
        vs3 = _mm512_mask_add_epi64(vs3, gt3, vs3, vones);
        vt3 = _mm512_mask_add_epi64(vt3, static_cast<__mmask8>(ge3 & ~gt3), vt3, vones);
    }

    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 0), vs0);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 8), vs1);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 16), vs2);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_strict + 24), vs3);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 0), vt0);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 8), vt1);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 16), vt2);
    _mm512_storeu_si512(reinterpret_cast<void*>(cnt_tie + 24), vt3);
}
#endif

// ===========================================================================
// 3. Exact Cumulant-Generating Saddlepoint Approximation (SPA-CR2)
// ===========================================================================

static inline double spa_legendre_term(double v) {
    if (v <= 0.0) return 0.0;
    if (v < 0.1) {
        const double v2 = v * v;
        return v2 * (0.5 + v2 * (-0.25 + v2 * ((1.0 / 9.0) + v2 * ((-17.0 / 360.0)
                     + v2 * ((31.0 / 1575.0) - v2 * (691.0 / 85050.0))))));
    }
    if (v < 1.0) {
        const double sh = std::sinh(0.5 * v);
        return v * std::tanh(v) - std::log1p(2.0 * sh * sh);
    }
    if (v > 350.0) return LN_2;
    const double e = std::exp(-2.0 * v);
    return LN_2 - std::log1p(e) - (2.0 * v * e) / (1.0 + e);
}

static inline void spa_eval_k1_delta_k2(
    const double* x,
    size_t p_eff,
    double z,
    double& out_k1,
    double& out_delta,
    double& out_k2
) {
    double k1 = 0.0;
    double delta = 0.0;
    double k2 = 0.0;
    for (size_t d = 0; d < p_eff; ++d) {
        const double xd = x[d];
        const double v = z * xd;
        double th = 0.0;
        double omth = 1.0;
        double sech2 = 0.0;
        if (v < 0.5) {
            th = std::tanh(v);
            omth = 1.0 - th;
            sech2 = 1.0 - th * th;
        } else if (v <= 350.0) {
            const double e = std::exp(-2.0 * v);
            const double inv_1pe = 1.0 / (1.0 + e);
            th = (1.0 - e) * inv_1pe;
            omth = (2.0 * e) * inv_1pe;
            sech2 = 4.0 * e * inv_1pe * inv_1pe;
        } else {
            th = 1.0;
            omth = 0.0;
            sech2 = 0.0;
        }
        k1 += xd * th;
        delta += xd * omth;
        k2 += (xd * xd) * sech2;
    }
    out_k1 = k1;
    out_delta = delta;
    out_k2 = k2;
}

// Exact analytical upper bound (Receipt 01 Theorem 2.2):
//   z_hi = (0.5 / s_cut) * log((4.01 * S1) / (S1 - tau))
// where s_cut = min { x_d : x_d >= (S1 - tau) / (2 * p_eff) }.
static inline double spa_upper_bracket(
    const double* x, size_t p_eff, double m_max, double gap, double max_u
) {
    if (gap <= 0.0) return std::numeric_limits<double>::infinity();
    const double thresh = gap / (2.0 * static_cast<double>(p_eff));
    double s_cut = std::numeric_limits<double>::infinity();
    for (size_t d = 0; d < p_eff; ++d) {
        if (x[d] >= thresh && x[d] < s_cut) s_cut = x[d];
    }
    if (!std::isfinite(s_cut) || s_cut <= 0.0) s_cut = max_u;
    return (0.5 / s_cut) * std::log((4.01 * m_max) / gap);
}

// Exact log(sum_{j=0}^{k} C(n, j) * 2^(-n)) for 0 <= k <= n/2 (pure lgamma, zero SciPy).
static inline double binom_log_tail_le_half(size_t n, size_t k) {
    if (k >= n) return 0.0;
    const double dn = static_cast<double>(n);
    const double dk = static_cast<double>(k);
    const double log_pk = std::lgamma(dn + 1.0)
        - std::lgamma(dk + 1.0)
        - std::lgamma((dn - dk) + 1.0)
        - dn * LN_2;
    double term = 1.0;
    double acc = 1.0;
    for (size_t j = k; j > 0; --j) {
        term *= static_cast<double>(j) / static_cast<double>(n - j + 1);
        acc += term;
        if (term <= 1e-17 * acc) break;
    }
    return log_pk + std::log(acc);
}

static inline double binom_one_sided_tail(size_t n, size_t k) {
    if (k >= n) return 1.0;
    if (k <= n / 2) {
        const double lp = binom_log_tail_le_half(n, k);
        return (lp > -746.0) ? std::exp(lp) : 0.0;
    }
    const double lp_comp = binom_log_tail_le_half(n, n - 1 - k);
    const double comp = (lp_comp > -746.0) ? std::exp(lp_comp) : 0.0;
    return std::clamp(1.0 - comp, 0.0, 1.0);
}

static inline double binom_two_sided_tail(size_t n, size_t k_obs) {
    if (2 * k_obs + 1 >= n) return 1.0;
    const double lp = binom_log_tail_le_half(n, k_obs) + LN_2;
    if (lp >= 0.0) return 1.0;
    return (lp > -746.0) ? std::exp(lp) : 0.0;
}

static inline void spa_interior_solve_one(
    const double* x_buf,
    size_t p_nonzero_u,
    double tau,
    double m_max,
    double gap,
    double max_u,
    double kappa2,
    double kappa4_pos,
    int scale_exp,
    double p_floor,
    double p_bdry,
    double tol,
    size_t max_iter,
    double& out_p_spa,
    double& out_zeta_hat,
    double& out_w,
    double& out_u,
    uint8_t& out_converged
) {
    if (gap <= 0.0) {
        out_p_spa = std::clamp(std::max(p_floor, p_bdry), 0.0, 1.0);
        out_zeta_hat = std::numeric_limits<double>::infinity();
        out_w = std::sqrt(2.0 * static_cast<double>(p_nonzero_u) * LN_2);
        out_u = 0.0;
        out_converged = 1;
        return;
    }
    const double z0 = tau / std::sqrt(kappa2);
    if (z0 < 1e-4) {
        const double kappa4_ex = -2.0 * kappa4_pos / (kappa2 * kappa2);
        const double phi_z0 = INV_SQRT_2PI * std::exp(-0.5 * z0 * z0);
        const double p_one_sided =
            0.5 * std::erfc(z0 * INV_SQRT_2) + phi_z0 * (kappa4_ex / 24.0) * (z0 * z0 * z0 - 3.0 * z0);
        out_p_spa = std::clamp(2.0 * p_one_sided, p_floor, 1.0);
        out_zeta_hat = std::ldexp(tau / kappa2, -scale_exp);
        out_w = z0;
        out_u = z0;
        out_converged = 1;
        return;
    }

    const double z_lb_atanh = (0.5 / max_u) * std::log((m_max + tau) / gap);
    double z = std::max(tau / kappa2, z_lb_atanh);
    double z_lo = z;
    double z_hi = std::max(z * (1.0 + 1e-12), spa_upper_bracket(x_buf, p_nonzero_u, m_max, gap, max_u));
    if (!std::isfinite(z_hi)) {
        out_p_spa = std::clamp(std::max(p_floor, p_bdry), 0.0, 1.0);
        out_zeta_hat = std::numeric_limits<double>::infinity();
        out_w = std::sqrt(2.0 * static_cast<double>(p_nonzero_u) * LN_2);
        out_u = 0.0;
        out_converged = 1;
        return;
    }

    const bool use_gap = (tau > 0.5 * m_max);
    const double f_tol = tol * std::min(tau, gap);
    bool conv = false;
    double k1 = 0.0;
    double delta = 0.0;
    double k2 = 0.0;
    for (size_t it = 0; it < max_iter; ++it) {
        spa_eval_k1_delta_k2(x_buf, p_nonzero_u, z, k1, delta, k2);
        const double f = use_gap ? (gap - delta) : (k1 - tau);
        if (std::abs(f) <= f_tol || (z_hi - z_lo) <= 1e-14 * std::max(1e-300, z)) {
            conv = true;
            break;
        }
        if (f < 0.0) {
            z_lo = z;
        } else {
            z_hi = z;
        }
        double z_next = 0.5 * (z_lo + z_hi);
        if (k2 > 1e-300) {
            const double z_nr = z - f / k2;
            if (std::isfinite(z_nr) && z_nr > z_lo && z_nr < z_hi) {
                z_next = z_nr;
            }
        }
        z = z_next;
    }
    spa_eval_k1_delta_k2(x_buf, p_nonzero_u, z, k1, delta, k2);

    double R = 0.0;
    for (size_t d = 0; d < p_nonzero_u; ++d) {
        R += spa_legendre_term(z * x_buf[d]);
    }
    R += z * (use_gap ? (delta - gap) : (tau - k1));
    if (R < 0.0) R = 0.0;

    const double w = std::sqrt(2.0 * R);
    const double u = z * std::sqrt(std::max(0.0, k2));

    double p_two_sided = 1.0;
    if (w < 1e-4) {
        const double kappa4 = -2.0 * kappa4_pos;
        const double diff = (kappa4 / (8.0 * kappa2 * std::sqrt(kappa2))) * z;
        const double phi_w = INV_SQRT_2PI * std::exp(-0.5 * w * w);
        p_two_sided = 2.0 * (0.5 * std::erfc(w * INV_SQRT_2) - phi_w * diff);
    } else if (w <= 25.0) {
        const double phi_w = INV_SQRT_2PI * std::exp(-0.5 * w * w);
        if (u > 1e-300) {
            p_two_sided = 2.0 * (0.5 * std::erfc(w * INV_SQRT_2) - phi_w * (1.0 / w - 1.0 / u));
        }
    } else {
        const double inv_w = 1.0 / w;
        const double inv_w2 = inv_w * inv_w;
        const double mills_rem = inv_w * inv_w2
            * (1.0 - inv_w2 * (3.0 - inv_w2 * (15.0 - 105.0 * inv_w2)));
        const double corr = (u > 1e-300 ? (1.0 / u) : std::numeric_limits<double>::infinity())
                            - mills_rem;
        if (!std::isfinite(corr)) {
            p_two_sided = 1.0;
        } else if (corr <= 0.0) {
            p_two_sided = 0.0;
        } else {
            const double log_p2 = -0.5 * w * w - HALF_LOG_2PI + std::log(corr) + LN_2;
            p_two_sided = (log_p2 > -746.0) ? std::exp(log_p2) : 0.0;
        }
    }

    out_p_spa = std::clamp(p_two_sided, p_floor, 1.0);
    out_zeta_hat = std::ldexp(z, -scale_exp);
    out_w = w;
    out_u = u;
    out_converged = conv ? 1 : 0;
}

// Exact one-sided Rademacher tail Pr(sum eps_j r_j >= sum r_j) after peeling a dominant score.
static inline double spa_peel_dominant(
    std::vector<double>& cur,
    double tol,
    size_t max_iter,
    uint8_t& out_converged
) {
    double p_acc = 0.0;
    double w_mul = 1.0;
    out_converged = 1;
    std::vector<double> u_cur;
    std::vector<double> x_r;
    while (true) {
        const size_t m = cur.size();
        if (m == 0) {
            p_acc += w_mul;
            break;
        }
        size_t n_p = 0;
        double max_a = 0.0;
        double min_a = std::numeric_limits<double>::infinity();
        size_t i_max = 0;
        for (size_t i = 0; i < m; ++i) {
            const double v = cur[i];
            const double av = std::abs(v);
            if (v > 0.0) ++n_p;
            if (av > max_a) {
                max_a = av;
                i_max = i;
            }
            if (av < min_a) min_a = av;
        }
        const size_t n_n = m - n_p;
        if (n_p == 0) {
            p_acc += w_mul;
            break;
        }
        if (n_n == 0) {
            p_acc += w_mul * ((m <= 1074u) ? std::ldexp(1.0, -static_cast<int>(m)) : 0.0);
            break;
        }
        if (max_a - min_a <= 1e-11 * max_a) {
            p_acc += w_mul * binom_one_sided_tail(m, n_n);
            break;
        }
        int sexp = 0;
        const double max_au = std::frexp(max_a, &sexp);
        double s1 = 1.0, s2 = 1.0;
        pow2_scale_pair(-sexp, s1, s2);
        u_cur.resize(m);
        double other_l1 = 0.0;
        for (size_t i = 0; i < m; ++i) {
            const double uv = (cur[i] * s1) * s2;
            u_cur[i] = uv;
            if (i != i_max) other_l1 += std::abs(uv);
        }
        if (max_au > other_l1) {
            if (cur[i_max] < 0.0) p_acc += 0.5 * w_mul;
            w_mul *= 0.5;
            cur[i_max] = cur.back();
            cur.pop_back();
            continue;
        }
        // Small remainders (m <= 12, at most 4096 states): exact enumeration handles exact ties & negative thresholds cleanly
        if (m <= 12) {
            double t_obs_m = 0.0, l1_m = 0.0;
            for (size_t i = 0; i < m; ++i) {
                t_obs_m += u_cur[i];
                l1_m += std::abs(u_cur[i]);
            }
            const double thr_m = t_obs_m - 1e-12 * l1_m;
            const uint64_t n_states = 1ULL << m;
            uint64_t cnt_ge = 0;
            for (uint64_t mask = 0; mask < n_states; ++mask) {
                double s_m = 0.0;
                for (size_t i = 0; i < m; ++i) {
                    s_m += (((mask >> i) & 1ULL) != 0ULL) ? -u_cur[i] : u_cur[i];
                }
                if (s_m >= thr_m) ++cnt_ge;
            }
            p_acc += w_mul * (static_cast<double>(cnt_ge) / static_cast<double>(n_states));
            break;
        }
        double s_p = 0.0, s_n = 0.0, k2_r = 0.0, k4p_r = 0.0;
        double t_sum = 0.0, t_comp = 0.0;
        x_r.resize(m);
        for (size_t i = 0; i < m; ++i) {
            const double uv = u_cur[i];
            const double au = std::abs(uv);
            x_r[i] = au;
            if (uv > 0.0) s_p += uv;
            else if (uv < 0.0) s_n += au;
            const double tmp = t_sum + uv;
            t_comp += (std::abs(t_sum) >= au) ? ((t_sum - tmp) + uv) : ((uv - tmp) + t_sum);
            t_sum = tmp;
            const double a2 = au * au;
            k2_r += a2;
            k4p_r += a2 * a2;
        }
        const double t_rem = t_sum + t_comp;
        double p_1 = 0.5;
        if (t_rem != 0.0) {
            const double pf_r = (m <= 1075u) ? std::ldexp(1.0, 1 - static_cast<int>(m)) : 0.0;
            const size_t n_maj_r = (t_rem >= 0.0) ? n_p : n_n;
            const double p_bdry_r = (n_maj_r <= 1075u) ? std::ldexp(1.0, 1 - static_cast<int>(n_maj_r)) : 0.0;
            double p2_r = 1.0, z_d = 0.0, w_d = 0.0, u_d = 0.0;
            uint8_t conv_d = 0;
            spa_interior_solve_one(
                x_r.data(), m, std::abs(t_rem), s_p + s_n, 2.0 * std::min(s_p, s_n),
                max_au, k2_r, k4p_r, sexp, pf_r, p_bdry_r, tol, max_iter,
                p2_r, z_d, w_d, u_d, conv_d
            );
            out_converged = conv_d;
            if (t_rem > 0.0) {
                const double pf1 = (n_p <= 1074u) ? std::ldexp(1.0, -static_cast<int>(n_p)) : 0.0;
                p_1 = std::clamp(0.5 * p2_r, pf1, 1.0);
            } else {
                p_1 = std::clamp(1.0 - 0.5 * p2_r, 0.5, 1.0);
            }
        }
        p_acc += w_mul * p_1;
        break;
    }
    return std::clamp(p_acc, 0.0, 1.0);
}

#if QUICKMAFFS_EXACT_HAS_AVX512
// Exact 8-wide AVX-512 evaluation of tanh(v) and sech^2(v) for v >= 0 (< 2 ULP everywhere
// on [0, +inf), zero cancellation near v = 0, zero underflow/overflow up to v = 354).
QUICKMAFFS_TARGET_AVX512 static inline void avx512_tanh_sech2_pos(
    __m512d v,
    __m512d& out_tanh,
    __m512d& out_one_minus_tanh,
    __m512d& out_sech2,
    __m512d& out_e
) {
    const __m512d vzero = _mm512_setzero_pd();
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d v2 = _mm512_set1_pd(2.0);
    const __m512d v4 = _mm512_set1_pd(4.0);
    const __m512d v_inv_ln2 = _mm512_set1_pd(1.44269504088896340736);
    // Cody-Waite split of ln(2): LN2_HI has exact low 11 bits zeroed
    const __m512d v_ln2_hi = _mm512_set1_pd(0.69314718055994528623);
    const __m512d v_ln2_lo = _mm512_set1_pd(2.3190468138462995584e-17);
    const __m512d v_max_x = _mm512_set1_pd(708.0);

    // y = -min(2*v, 708) <= 0
    const __m512d x = _mm512_min_pd(_mm512_add_pd(v, v), v_max_x);
    const __m512d y = _mm512_sub_pd(vzero, x);
    const __mmask8 m_sat = _mm512_cmp_pd_mask(_mm512_add_pd(v, v), v_max_x, _CMP_GE_OQ);

    // k = round(y / ln2) <= 0, r = y - k * ln2 in [-ln2/2, +ln2/2]
    const __m512d kf = _mm512_roundscale_pd(_mm512_mul_pd(y, v_inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512d r = _mm512_fnmadd_pd(kf, v_ln2_lo, _mm512_fnmadd_pd(kf, v_ln2_hi, y));

    // Degree-12 Taylor polynomial for expm1(r) = exp(r) - 1 on |r| <= 0.3466 (< 1 ULP)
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
    p = _mm512_fmadd_pd(p, r, v1);
    const __m512d em1 = _mm512_mul_pd(p, r);  // exp(r) - 1, full 53-bit precision near r=0!

    const __m512d e_r = _mm512_add_pd(v1, em1);
    const __m512d e = _mm512_mask_mov_pd(_mm512_scalef_pd(e_r, kf), m_sat, vzero);

    // For k == 0 (2*v <= ln2/2): 1 - e = -em1 (zero cancellation!), 1 + e = 2 + em1
    const __mmask8 m_k0 = _mm512_cmp_pd_mask(kf, vzero, _CMP_EQ_OQ);
    const __m512d one_minus_e = _mm512_mask_sub_pd(_mm512_sub_pd(v1, e), m_k0, vzero, em1);
    const __m512d one_plus_e = _mm512_mask_add_pd(_mm512_add_pd(v1, e), m_k0, v2, em1);
    const __m512d inv_1pe = _mm512_div_pd(v1, one_plus_e);

    out_tanh = _mm512_mul_pd(one_minus_e, inv_1pe);
    out_one_minus_tanh = _mm512_mul_pd(_mm512_mul_pd(v2, e), inv_1pe);
    out_sech2 = _mm512_mul_pd(_mm512_mul_pd(v4, e), _mm512_mul_pd(inv_1pe, inv_1pe));
    out_e = e;
}

// Exact 8-wide AVX-512 evaluation of Legendre term g(v) = v*tanh(v) - log(cosh(v)) >= 0
// given v >= 0 and e = exp(-2*v) in [0, 1] (< 2 ULP everywhere on [0, +inf)).
QUICKMAFFS_TARGET_AVX512 static inline __m512d avx512_spa_legendre_pos(__m512d v, __m512d e) {
    const __m512d v1 = _mm512_set1_pd(1.0);
    const __m512d v2 = _mm512_set1_pd(2.0);
    const __m512d vln2 = _mm512_set1_pd(LN_2);
    const __m512d vsqrt2 = _mm512_set1_pd(SQRT_2);
    const __m512d vhalf_ln2 = _mm512_set1_pd(0.5 * LN_2);

    // Branch A (v < 0.2): exact degree-12 Horner series for g(v) (< 1 ULP)
    const __m512d v2_sq = _mm512_mul_pd(v, v);
    __m512d poly = _mm512_set1_pd(-691.0 / 85050.0);
    poly = _mm512_fmadd_pd(poly, v2_sq, _mm512_set1_pd(31.0 / 1575.0));
    poly = _mm512_fmadd_pd(poly, v2_sq, _mm512_set1_pd(-17.0 / 360.0));
    poly = _mm512_fmadd_pd(poly, v2_sq, _mm512_set1_pd(1.0 / 9.0));
    poly = _mm512_fmadd_pd(poly, v2_sq, _mm512_set1_pd(-0.25));
    poly = _mm512_fmadd_pd(poly, v2_sq, _mm512_set1_pd(0.5));
    const __m512d g_small = _mm512_mul_pd(v2_sq, poly);

    // Branch B (v >= 0.2): g(v) = ln(2) - log(1 + e) - 2*v*e / (1 + e)
    // Compute log(1 + e) for u = 1 + e in [1, 2] to < 1 ULP via sqrt(2) split:
    //   if u > sqrt(2), m = u * inv_sqrt2 and add 0.5*ln2; else m = u.
    //   Then |t| = |(m-1)/(m+1)| <= 0.17157, and 2*t*(1 + t^2/3 + ... + t^18/19) is < 1 ULP.
    const __m512d u = _mm512_add_pd(v1, e);
    const __mmask8 m_hi = _mm512_cmp_pd_mask(u, vsqrt2, _CMP_GT_OQ);
    const __m512d m = _mm512_mask_mul_pd(u, m_hi, u, _mm512_set1_pd(INV_SQRT_2));
    const __m512d t = _mm512_div_pd(_mm512_sub_pd(m, v1), _mm512_add_pd(m, v1));
    const __m512d t2 = _mm512_mul_pd(t, t);
    __m512d lp = _mm512_set1_pd(1.0 / 19.0);
    lp = _mm512_fmadd_pd(lp, t2, _mm512_set1_pd(1.0 / 17.0));
    lp = _mm512_fmadd_pd(lp, t2, _mm512_set1_pd(1.0 / 15.0));
    lp = _mm512_fmadd_pd(lp, t2, _mm512_set1_pd(1.0 / 13.0));
    lp = _mm512_fmadd_pd(lp, t2, _mm512_set1_pd(1.0 / 11.0));
    lp = _mm512_fmadd_pd(lp, t2, _mm512_set1_pd(1.0 / 9.0));
    lp = _mm512_fmadd_pd(lp, t2, _mm512_set1_pd(1.0 / 7.0));
    lp = _mm512_fmadd_pd(lp, t2, _mm512_set1_pd(1.0 / 5.0));
    lp = _mm512_fmadd_pd(lp, t2, _mm512_set1_pd(1.0 / 3.0));
    lp = _mm512_fmadd_pd(lp, t2, v1);
    __m512d log1pe = _mm512_mul_pd(_mm512_add_pd(t, t), lp);
    log1pe = _mm512_mask_add_pd(log1pe, m_hi, log1pe, vhalf_ln2);

    const __m512d corr = _mm512_div_pd(_mm512_mul_pd(_mm512_mul_pd(v2, v), e), u);
    const __m512d g_large = _mm512_sub_pd(_mm512_sub_pd(vln2, log1pe), corr);

    const __mmask8 m_small = _mm512_cmp_pd_mask(v, _mm512_set1_pd(0.1), _CMP_LT_OQ);
    return _mm512_mask_mov_pd(g_large, m_small, g_small);
}

// 8-wide lockstep AVX-512 Newton-Raphson solver + Legendre evaluation for SPA-CR2.
QUICKMAFFS_TARGET_AVX512 QUICKMAFFS_NOINLINE
static void spa_solve_tile8_avx512(
    const double* scores_soa,
    size_t P,
    size_t G,
    size_t g0,
    size_t width,
    double tol,
    size_t max_iter,
    double boundary_tol,
    double* X_buf,   // [P * 8], 64-byte aligned
    double* X2_buf,  // [P * 8], 64-byte aligned
    double* out_t_obs,
    double* out_p_spa,
    double* out_zeta_hat,
    double* out_w,
    double* out_u,
    uint8_t* out_saturated,
    uint8_t* out_converged
) {
    (void)boundary_tol;  // Retained for ABI compatibility; endpoint saturation requires exact sign concordance
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    alignas(64) double max_abs[8] = {};
    size_t idx_max[8] = {};
    int scale_exp[8] = {};
    alignas(64) double max_u[8] = {};
    alignas(64) double min_u[8] = {};
    alignas(64) double rest_l1_u[8] = {};
    alignas(64) double s_pos[8] = {};
    alignas(64) double s_neg[8] = {};
    alignas(64) double diff_sum[8] = {};
    alignas(64) double diff_comp[8] = {};
    alignas(64) double m_max[8] = {};
    alignas(64) double kappa2[8] = {};
    alignas(64) double kappa4_pos[8] = {};
    size_t p_eff[8] = {};
    size_t n_pos[8] = {};
    size_t n_neg[8] = {};
    uint8_t status[8] = {};  // 0=solve, 1=nan, 2=done_early

    for (size_t l = 0; l < 8; ++l) min_u[l] = std::numeric_limits<double>::infinity();
    for (size_t l = width; l < 8; ++l) status[l] = 2;

    for (size_t d = 0; d < P; ++d) {
        const double* row = scores_soa + d * G + g0;
        for (size_t l = 0; l < width; ++l) {
            const double v = row[l];
            if (!std::isfinite(v)) {
                status[l] = 1;
            } else {
                const double av = std::abs(v);
                if (av > max_abs[l]) {
                    max_abs[l] = av;
                    idx_max[l] = d;
                }
                if (v > 0.0) {
                    ++p_eff[l];
                    ++n_pos[l];
                } else if (v < 0.0) {
                    ++p_eff[l];
                    ++n_neg[l];
                }
            }
        }
    }

    double sp_s1[8] = {};
    double sp_s2[8] = {};
    for (size_t l = 0; l < width; ++l) {
        if (status[l] == 0 && max_abs[l] > 0.0) {
            max_u[l] = std::frexp(max_abs[l], &scale_exp[l]);
            pow2_scale_pair(-scale_exp[l], sp_s1[l], sp_s2[l]);
        }
    }

    for (size_t d = 0; d < P; ++d) {
        const double* row = scores_soa + d * G + g0;
        double* xr = X_buf + d * 8;
        double* x2r = X2_buf + d * 8;
        for (size_t l = 0; l < width; ++l) {
            if (status[l] == 0 && max_abs[l] > 0.0) {
                const double u = (row[l] * sp_s1[l]) * sp_s2[l];
                const double au = std::abs(u);
                xr[l] = au;
                x2r[l] = au * au;
                if (u > 0.0) s_pos[l] += u;
                else if (u < 0.0) s_neg[l] += au;
                const double tmp_d = diff_sum[l] + u;
                diff_comp[l] += (std::abs(diff_sum[l]) >= au)
                    ? ((diff_sum[l] - tmp_d) + u)
                    : ((u - tmp_d) + diff_sum[l]);
                diff_sum[l] = tmp_d;
                if (au > 0.0) {
                    if (au < min_u[l]) min_u[l] = au;
                    if (d != idx_max[l]) rest_l1_u[l] += au;
                    m_max[l] += au;
                    kappa2[l] += au * au;
                    kappa4_pos[l] += (au * au) * (au * au);
                }
            } else {
                xr[l] = 0.0;
                x2r[l] = 0.0;
            }
        }
        for (size_t l = width; l < 8; ++l) {
            xr[l] = 0.0;
            x2r[l] = 0.0;
        }
    }

    alignas(64) double tau_arr[8] = {};
    alignas(64) double gap_arr[8] = {};
    alignas(64) double p_floor_arr[8] = {};
    alignas(64) double z_arr[8] = {};
    alignas(64) double z_lo_arr[8] = {};
    alignas(64) double z_hi_arr[8] = {};
    alignas(64) double f_tol_arr[8] = {};
    __mmask8 active = 0;
    __mmask8 use_gap_mask = 0;

    for (size_t l = 0; l < width; ++l) {
        const size_t g = g0 + l;
        if (status[l] == 1) {
            if (out_t_obs) out_t_obs[g] = qnan;
            out_p_spa[g] = qnan;
            if (out_zeta_hat) out_zeta_hat[g] = qnan;
            if (out_w) out_w[g] = qnan;
            if (out_u) out_u[g] = qnan;
            if (out_saturated) out_saturated[g] = 0;
            if (out_converged) out_converged[g] = 0;
            continue;
        }
        if (max_abs[l] == 0.0) {
            status[l] = 2;
            if (out_t_obs) out_t_obs[g] = 0.0;
            out_p_spa[g] = 1.0;
            if (out_zeta_hat) out_zeta_hat[g] = 0.0;
            if (out_w) out_w[g] = 0.0;
            if (out_u) out_u[g] = 0.0;
            if (out_saturated) out_saturated[g] = 0;
            if (out_converged) out_converged[g] = 1;
            continue;
        }
        const double diff_u = diff_sum[l] + diff_comp[l];
        if (out_t_obs) out_t_obs[g] = std::ldexp(diff_u, scale_exp[l]);
        const double tau = std::abs(diff_u);
        const double gap = 2.0 * std::min(s_pos[l], s_neg[l]);
        const double pf = (p_eff[l] <= 1075u) ? std::ldexp(1.0, 1 - static_cast<int>(p_eff[l])) : 0.0;
        const size_t n_maj = (diff_u >= 0.0) ? n_pos[l] : n_neg[l];
        const double p_bdry = (n_maj <= 1075u) ? std::ldexp(1.0, 1 - static_cast<int>(n_maj)) : 0.0;
        tau_arr[l] = tau;
        gap_arr[l] = gap;
        p_floor_arr[l] = pf;
        if (tau > 0.5 * m_max[l]) use_gap_mask |= static_cast<__mmask8>(1u << l);

        if (tau == 0.0) {
            status[l] = 2;
            out_p_spa[g] = 1.0;
            if (out_zeta_hat) out_zeta_hat[g] = 0.0;
            if (out_w) out_w[g] = 0.0;
            if (out_u) out_u[g] = 0.0;
            if (out_saturated) out_saturated[g] = 0;
            if (out_converged) out_converged[g] = 1;
            continue;
        }
        // True all-concordant endpoint saturation ONLY when zero discordant active scores exist
        if (p_eff[l] <= 1 || n_pos[l] == 0 || n_neg[l] == 0) {
            status[l] = 2;
            out_p_spa[g] = std::clamp(pf, 0.0, 1.0);
            if (out_zeta_hat) out_zeta_hat[g] = std::numeric_limits<double>::infinity();
            if (out_w) out_w[g] = std::sqrt(2.0 * static_cast<double>(p_eff[l]) * LN_2);
            if (out_u) out_u[g] = 0.0;
            if (out_saturated) out_saturated[g] = 1;
            if (out_converged) out_converged[g] = 1;
            continue;
        }
        // Reverse-triangle dominance guard & exact dominant-score peeling
        if (max_u[l] >= rest_l1_u[l]) {
            status[l] = 2;
            const double dom_val = scores_soa[idx_max[l] * G + g];
            const double sgn_dom = (dom_val > 0.0) ? 1.0 : -1.0;
            const size_t n_dom_agree = (sgn_dom > 0.0) ? (n_pos[l] - 1) : (n_neg[l] - 1);
            if (n_dom_agree == 0) {
                out_p_spa[g] = 1.0;
                if (out_zeta_hat) out_zeta_hat[g] = 0.0;
                if (out_w) out_w[g] = 0.0;
                if (out_u) out_u[g] = 0.0;
                if (out_saturated) out_saturated[g] = 1;
                if (out_converged) out_converged[g] = 1;
                continue;
            }
            std::vector<double> rem_signed;
            rem_signed.reserve(p_eff[l] > 0 ? p_eff[l] - 1 : 0);
            for (size_t d = 0; d < P; ++d) {
                if (d == idx_max[l]) continue;
                const double vd = scores_soa[d * G + g];
                if (vd != 0.0) rem_signed.push_back(sgn_dom * vd);
            }
            uint8_t conv_dom = 1;
            const double p_dom = spa_peel_dominant(rem_signed, tol, max_iter, conv_dom);
            out_p_spa[g] = std::clamp(p_dom, pf, 1.0);
            if (out_zeta_hat) out_zeta_hat[g] = 0.0;
            if (out_w) out_w[g] = 0.0;
            if (out_u) out_u[g] = 0.0;
            if (out_saturated) out_saturated[g] = 0;
            if (out_converged) out_converged[g] = conv_dom;
            continue;
        }
        // Equal-magnitude active score lattice -> exact two-sided inclusive binomial tail
        if (max_u[l] - min_u[l] <= 1e-11 * max_u[l]) {
            status[l] = 2;
            const size_t k_obs = std::min(n_pos[l], n_neg[l]);
            const double p_lat = binom_two_sided_tail(p_eff[l], k_obs);
            const double dn = static_cast<double>(p_eff[l]);
            const double dk = static_cast<double>(k_obs);
            const double z_lat = (0.5 / max_u[l]) * std::log((dn - dk) / dk);
            const double r_lat = (dn - dk) * std::log(2.0 * (dn - dk) / dn) + dk * std::log(2.0 * dk / dn);
            const double w_lat = std::sqrt(std::max(0.0, 2.0 * r_lat));
            const double u_lat = (z_lat * max_u[l]) * 2.0 * std::sqrt((dk * (dn - dk)) / dn);
            out_p_spa[g] = std::clamp(p_lat, pf, 1.0);
            if (out_zeta_hat) out_zeta_hat[g] = std::ldexp(z_lat, -scale_exp[l]);
            if (out_w) out_w[g] = w_lat;
            if (out_u) out_u[g] = u_lat;
            if (out_saturated) out_saturated[g] = 0;
            if (out_converged) out_converged[g] = 1;
            continue;
        }
        if (gap <= 0.0) {
            status[l] = 2;
            out_p_spa[g] = std::clamp(std::max(pf, p_bdry), 0.0, 1.0);
            if (out_zeta_hat) out_zeta_hat[g] = std::numeric_limits<double>::infinity();
            if (out_w) out_w[g] = std::sqrt(2.0 * static_cast<double>(p_eff[l]) * LN_2);
            if (out_u) out_u[g] = 0.0;
            if (out_saturated) out_saturated[g] = 0;
            if (out_converged) out_converged[g] = 1;
            continue;
        }
        const double z0 = tau / std::sqrt(kappa2[l]);
        if (z0 < 1e-4) {
            status[l] = 2;
            const double k4_ex = -2.0 * kappa4_pos[l] / (kappa2[l] * kappa2[l]);
            const double phi_z0 = INV_SQRT_2PI * std::exp(-0.5 * z0 * z0);
            const double p1 = 0.5 * std::erfc(z0 * INV_SQRT_2)
                              + phi_z0 * (k4_ex / 24.0) * (z0 * z0 * z0 - 3.0 * z0);
            out_p_spa[g] = std::clamp(2.0 * p1, pf, 1.0);
            if (out_zeta_hat) out_zeta_hat[g] = std::ldexp(tau / kappa2[l], -scale_exp[l]);
            if (out_w) out_w[g] = z0;
            if (out_u) out_u[g] = z0;
            if (out_saturated) out_saturated[g] = 0;
            if (out_converged) out_converged[g] = 1;
            continue;
        }

        // Exact analytical bracket [z_lo, z_hi] from Receipt 01 Theorem 2.2
        const double thresh = gap / (2.0 * static_cast<double>(p_eff[l]));
        double s_cut = max_u[l];
        for (size_t d = 0; d < P; ++d) {
            const double xd = X_buf[d * 8 + l];
            if (xd >= thresh && xd < s_cut) s_cut = xd;
        }
        const double zlo = std::max(tau / kappa2[l], (0.5 / max_u[l]) * std::log((m_max[l] + tau) / gap));
        const double zhi = std::max(zlo * (1.0 + 1e-12), (0.5 / s_cut) * std::log((4.01 * m_max[l]) / gap));
        if (!std::isfinite(zhi)) {
            status[l] = 2;
            out_p_spa[g] = std::clamp(std::max(pf, p_bdry), 0.0, 1.0);
            if (out_zeta_hat) out_zeta_hat[g] = std::numeric_limits<double>::infinity();
            if (out_w) out_w[g] = std::sqrt(2.0 * static_cast<double>(p_eff[l]) * LN_2);
            if (out_u) out_u[g] = 0.0;
            if (out_saturated) out_saturated[g] = 0;
            if (out_converged) out_converged[g] = 1;
            continue;
        }
        z_arr[l] = zlo;
        z_lo_arr[l] = zlo;
        z_hi_arr[l] = zhi;
        f_tol_arr[l] = tol * std::min(tau, gap);
        active |= static_cast<__mmask8>(1u << l);
    }

    if (active == 0) return;

    __m512d vz = _mm512_load_pd(z_arr);
    __m512d vz_lo = _mm512_load_pd(z_lo_arr);
    __m512d vz_hi = _mm512_load_pd(z_hi_arr);
    const __m512d vtau = _mm512_load_pd(tau_arr);
    const __m512d vgap = _mm512_load_pd(gap_arr);
    const __m512d vftol = _mm512_load_pd(f_tol_arr);
    const __m512d vneg0 = _mm512_set1_pd(-0.0);
    const __m512d vhalf = _mm512_set1_pd(0.5);
    const __m512d vzero = _mm512_setzero_pd();
    const __m512d v1e14 = _mm512_set1_pd(1e-14);
    const __m512d vtiny = _mm512_set1_pd(1e-300);

    __mmask8 converged_mask = 0;
    __m512d vk1 = vzero;
    __m512d vdelta = vzero;
    __m512d vk2 = vzero;

    for (size_t it = 0; it < max_iter && active != 0; ++it) {
        vk1 = vzero;
        vdelta = vzero;
        vk2 = vzero;
        for (size_t d = 0; d < P; ++d) {
            const __m512d vx = _mm512_load_pd(X_buf + d * 8);
            const __m512d vx2 = _mm512_load_pd(X2_buf + d * 8);
            __m512d vth, vomth, vsech2, ve_unused;
            avx512_tanh_sech2_pos(_mm512_mul_pd(vz, vx), vth, vomth, vsech2, ve_unused);
            vk1 = _mm512_fmadd_pd(vx, vth, vk1);
            vdelta = _mm512_fmadd_pd(vx, vomth, vdelta);
            vk2 = _mm512_fmadd_pd(vx2, vsech2, vk2);
        }
        // Cancellation-free residual: f = K'(z) - tau = gap - Delta(z) when tau > 0.5 * S1
        const __m512d vf = _mm512_mask_sub_pd(_mm512_sub_pd(vk1, vtau), use_gap_mask, vgap, vdelta);
        const __m512d vabsf = _mm512_andnot_pd(vneg0, vf);
        const __mmask8 m_fok = _mm512_cmp_pd_mask(vabsf, vftol, _CMP_LE_OQ);
        const __mmask8 m_bok = _mm512_cmp_pd_mask(
            _mm512_sub_pd(vz_hi, vz_lo),
            _mm512_mul_pd(v1e14, _mm512_max_pd(vtiny, vz)),
            _CMP_LE_OQ
        );
        const __mmask8 newly_done = static_cast<__mmask8>(active & (m_fok | m_bok));
        converged_mask |= newly_done;
        active = static_cast<__mmask8>(active & ~newly_done);
        if (active == 0) break;

        const __mmask8 m_neg = static_cast<__mmask8>(active & _mm512_cmp_pd_mask(vf, vzero, _CMP_LT_OQ));
        const __mmask8 m_pos = static_cast<__mmask8>(active & ~m_neg);
        vz_lo = _mm512_mask_mov_pd(vz_lo, m_neg, vz);
        vz_hi = _mm512_mask_mov_pd(vz_hi, m_pos, vz);

        const __m512d vmid = _mm512_mul_pd(vhalf, _mm512_add_pd(vz_lo, vz_hi));
        const __m512d vk2_safe = _mm512_max_pd(vk2, vtiny);
        const __m512d vznr = _mm512_sub_pd(vz, _mm512_div_pd(vf, vk2_safe));
        const __mmask8 m_ok_k2 = _mm512_cmp_pd_mask(vk2, vtiny, _CMP_GT_OQ);
        const __mmask8 m_in_lo = _mm512_cmp_pd_mask(vznr, vz_lo, _CMP_GT_OQ);
        const __mmask8 m_in_hi = _mm512_cmp_pd_mask(vznr, vz_hi, _CMP_LT_OQ);
        const __mmask8 m_use_nr = static_cast<__mmask8>(m_ok_k2 & m_in_lo & m_in_hi);
        const __m512d vz_next = _mm512_mask_mov_pd(vmid, m_use_nr, vznr);
        vz = _mm512_mask_mov_pd(vz, active, vz_next);
    }

    // Final exact AVX-512 pass computing K', Delta, K'', and Legendre R = sum_d g(z * x_d) simultaneously!
    vk1 = vzero;
    vdelta = vzero;
    vk2 = vzero;
    __m512d vR = vzero;
    for (size_t d = 0; d < P; ++d) {
        const __m512d vx = _mm512_load_pd(X_buf + d * 8);
        const __m512d vx2 = _mm512_load_pd(X2_buf + d * 8);
        const __m512d vv = _mm512_mul_pd(vz, vx);
        __m512d vth, vomth, vsech2, ve;
        avx512_tanh_sech2_pos(vv, vth, vomth, vsech2, ve);
        vk1 = _mm512_fmadd_pd(vx, vth, vk1);
        vdelta = _mm512_fmadd_pd(vx, vomth, vdelta);
        vk2 = _mm512_fmadd_pd(vx2, vsech2, vk2);
        vR = _mm512_add_pd(vR, avx512_spa_legendre_pos(vv, ve));
    }
    const __m512d vrem = _mm512_mask_sub_pd(_mm512_sub_pd(vtau, vk1), use_gap_mask, vdelta, vgap);
    vR = _mm512_max_pd(vzero, _mm512_fmadd_pd(vz, vrem, vR));

    alignas(64) double z_sol[8], k2_sol[8], R_sol[8];
    _mm512_store_pd(z_sol, vz);
    _mm512_store_pd(k2_sol, vk2);
    _mm512_store_pd(R_sol, vR);

    for (size_t l = 0; l < width; ++l) {
        if (status[l] != 0) continue;
        const size_t g = g0 + l;
        const double z = z_sol[l];
        const double pf = p_floor_arr[l];
        const double w = std::sqrt(2.0 * R_sol[l]);
        const double u = z * std::sqrt(std::max(0.0, k2_sol[l]));

        double p_two_sided = 1.0;
        if (w <= 25.0) {
            const double phi_w = INV_SQRT_2PI * std::exp(-0.5 * w * w);
            if (u > 1e-300 && w > 1e-300) {
                p_two_sided = 2.0 * (0.5 * std::erfc(w * INV_SQRT_2) - phi_w * (1.0 / w - 1.0 / u));
            }
        } else {
            const double inv_w = 1.0 / w;
            const double inv_w2 = inv_w * inv_w;
            const double mills_rem = inv_w * inv_w2
                * (1.0 - inv_w2 * (3.0 - inv_w2 * (15.0 - 105.0 * inv_w2)));
            const double corr = (u > 1e-300 ? (1.0 / u) : std::numeric_limits<double>::infinity())
                                - mills_rem;
            if (!std::isfinite(corr)) {
                p_two_sided = 1.0;
            } else if (corr <= 0.0) {
                p_two_sided = 0.0;
            } else {
                // Fold *2 inside exp() to preserve subnormal tails down to 2^-1074
                const double log_p2 = -0.5 * w * w - HALF_LOG_2PI + std::log(corr) + LN_2;
                p_two_sided = (log_p2 > -746.0) ? std::exp(log_p2) : 0.0;
            }
        }

        out_p_spa[g] = std::clamp(p_two_sided, pf, 1.0);
        if (out_zeta_hat) out_zeta_hat[g] = std::ldexp(z, -scale_exp[l]);
        if (out_w) out_w[g] = w;
        if (out_u) out_u[g] = u;
        if (out_saturated) out_saturated[g] = 0;
        if (out_converged) out_converged[g] = ((converged_mask >> l) & 1u) ? 1 : 0;
    }
}
#endif

static inline void spa_solve_one(
    const double* col,
    size_t P,
    double tol,
    size_t max_iter,
    double boundary_tol,
    double* x_buf,
    double& out_t_obs,
    double& out_p_spa,
    double& out_zeta_hat,
    double& out_w,
    double& out_u,
    uint8_t& out_saturated,
    uint8_t& out_converged
) {
    (void)boundary_tol;  // Retained for ABI compatibility; endpoint saturation requires exact sign concordance
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    double max_abs = 0.0;
    size_t idx_max = 0;
    size_t p_eff = 0;
    size_t n_pos = 0;
    size_t n_neg = 0;
    for (size_t d = 0; d < P; ++d) {
        const double v = col[d];
        if (!std::isfinite(v)) {
            out_t_obs = qnan;
            out_p_spa = qnan;
            out_zeta_hat = qnan;
            out_w = qnan;
            out_u = qnan;
            out_saturated = 0;
            out_converged = 0;
            return;
        }
        const double av = std::abs(v);
        if (av > max_abs) {
            max_abs = av;
            idx_max = d;
        }
        if (v > 0.0) { ++p_eff; ++n_pos; }
        else if (v < 0.0) { ++p_eff; ++n_neg; }
    }

    if (max_abs == 0.0) {
        out_t_obs = 0.0;
        out_p_spa = 1.0;
        out_zeta_hat = 0.0;
        out_w = 0.0;
        out_u = 0.0;
        out_saturated = 0;
        out_converged = 1;
        return;
    }

    int scale_exp = 0;
    const double max_u = std::frexp(max_abs, &scale_exp);
    double s1 = 1.0, s2 = 1.0;
    pow2_scale_pair(-scale_exp, s1, s2);
    size_t p_nonzero_u = 0;
    double min_u = std::numeric_limits<double>::infinity();
    double rest_l1_u = 0.0;
    double m_max = 0.0;
    double s_pos = 0.0;
    double s_neg = 0.0;
    double diff_sum = 0.0;
    double diff_comp = 0.0;
    double kappa2 = 0.0;
    double kappa4_pos = 0.0;
    for (size_t d = 0; d < P; ++d) {
        const double u = (col[d] * s1) * s2;
        const double au = std::abs(u);
        if (u > 0.0) s_pos += u;
        else if (u < 0.0) s_neg += au;
        const double tmp_d = diff_sum + u;
        diff_comp += (std::abs(diff_sum) >= au) ? ((diff_sum - tmp_d) + u) : ((u - tmp_d) + diff_sum);
        diff_sum = tmp_d;
        if (au > 0.0) {
            x_buf[p_nonzero_u++] = au;
            if (au < min_u) min_u = au;
            if (d != idx_max) rest_l1_u += au;
            m_max += au;
            const double a2 = au * au;
            kappa2 += a2;
            kappa4_pos += a2 * a2;
        }
    }

    const double diff_u = diff_sum + diff_comp;
    out_t_obs = std::ldexp(diff_u, scale_exp);
    const double tau = std::abs(diff_u);
    const double gap = 2.0 * std::min(s_pos, s_neg);
    const double p_floor = (p_eff <= 1075u)
        ? std::ldexp(1.0, 1 - static_cast<int>(p_eff))
        : 0.0;
    const size_t n_maj = (diff_u >= 0.0) ? n_pos : n_neg;
    const double p_bdry = (n_maj <= 1075u)
        ? std::ldexp(1.0, 1 - static_cast<int>(n_maj))
        : 0.0;

    if (tau == 0.0) {
        out_p_spa = 1.0;
        out_zeta_hat = 0.0;
        out_w = 0.0;
        out_u = 0.0;
        out_saturated = 0;
        out_converged = 1;
        return;
    }

    // True all-concordant endpoint saturation ONLY when zero discordant active scores exist
    if (p_eff <= 1 || n_pos == 0 || n_neg == 0) {
        out_p_spa = std::clamp(p_floor, 0.0, 1.0);
        out_zeta_hat = std::numeric_limits<double>::infinity();
        out_w = std::sqrt(2.0 * static_cast<double>(p_eff) * LN_2);
        out_u = 0.0;
        out_saturated = 1;
        out_converged = 1;
        return;
    }

    // Reverse-triangle dominance guard & exact dominant-score peeling
    if (max_u >= rest_l1_u) {
        const double sgn_dom = (col[idx_max] > 0.0) ? 1.0 : -1.0;
        const size_t n_dom_agree = (sgn_dom > 0.0) ? (n_pos - 1) : (n_neg - 1);
        if (n_dom_agree == 0) {
            out_p_spa = 1.0;
            out_zeta_hat = 0.0;
            out_w = 0.0;
            out_u = 0.0;
            out_saturated = 1;
            out_converged = 1;
            return;
        }
        std::vector<double> rem_signed;
        rem_signed.reserve(p_eff > 0 ? p_eff - 1 : 0);
        for (size_t d = 0; d < P; ++d) {
            if (d == idx_max) continue;
            if (col[d] != 0.0) rem_signed.push_back(sgn_dom * col[d]);
        }
        uint8_t conv_dom = 1;
        const double p_dom = spa_peel_dominant(rem_signed, tol, max_iter, conv_dom);
        out_p_spa = std::clamp(p_dom, p_floor, 1.0);
        out_zeta_hat = 0.0;
        out_w = 0.0;
        out_u = 0.0;
        out_saturated = 0;
        out_converged = conv_dom;
        return;
    }

    // Equal-magnitude active score lattice -> exact two-sided inclusive binomial tail
    if (max_u - min_u <= 1e-11 * max_u) {
        const size_t k_obs = std::min(n_pos, n_neg);
        const double p_lat = binom_two_sided_tail(p_eff, k_obs);
        const double dn = static_cast<double>(p_eff);
        const double dk = static_cast<double>(k_obs);
        const double z_lat = (0.5 / max_u) * std::log((dn - dk) / dk);
        const double r_lat = (dn - dk) * std::log(2.0 * (dn - dk) / dn) + dk * std::log(2.0 * dk / dn);
        const double w_lat = std::sqrt(std::max(0.0, 2.0 * r_lat));
        const double u_lat = (z_lat * max_u) * 2.0 * std::sqrt((dk * (dn - dk)) / dn);
        out_p_spa = std::clamp(p_lat, p_floor, 1.0);
        out_zeta_hat = std::ldexp(z_lat, -scale_exp);
        out_w = w_lat;
        out_u = u_lat;
        out_saturated = 0;
        out_converged = 1;
        return;
    }

    out_saturated = 0;
    spa_interior_solve_one(
        x_buf, p_nonzero_u, tau, m_max, gap, max_u, kappa2, kappa4_pos,
        scale_exp, p_floor, p_bdry, tol, max_iter,
        out_p_spa, out_zeta_hat, out_w, out_u, out_converged
    );
}

// ===========================================================================
// 4. 16-Point Gauss-Hermite MNAR Detection Log-Likelihood & Exact Gradients
// ===========================================================================

constexpr double GH16_X[16] = {
    -4.6887389393058188, -3.8694479048601229, -3.1769991619799560, -2.5462021578474814,
    -1.9517879909162539, -1.3802585391988809, -0.8229514491446559, -0.27348104613815244,
     0.27348104613815244,  0.8229514491446559,  1.3802585391988809,  1.9517879909162539,
     2.5462021578474814,  3.1769991619799560,  3.8694479048601229,  4.6887389393058188
};

constexpr double GH16_LOG_W[16] = {
    -22.621843735297293, -15.848470719591083, -11.087655627444740, -7.5502380023407696,
    -4.9244203139835481, -3.0515673958337790, -1.8430209362213679, -1.2497776047982965,
    -1.2497776047982965, -1.8430209362213679, -3.0515673958337790, -4.9244203139835481,
    -7.5502380023407696, -11.087655627444740, -15.848470719591083, -22.621843735297293
};

static inline void norm_log_cdf_and_inv_mills(double u, double& out_log_cdf, double& out_inv_mills) {
    if (u > 0.0) {
        // Right tail: log Phi(u) = log1p(-Phi(-u)) preserves full precision for u = +10 (sf ~ 7.6e-24)!
        const double sf = 0.5 * std::erfc(u * INV_SQRT_2);
        out_log_cdf = std::log1p(-sf);
        out_inv_mills = (u > 38.0) ? 0.0 : (INV_SQRT_2PI * std::exp(-0.5 * u * u)) / (1.0 - sf);
        return;
    }
    if (u > -8.0) {
        const double cdf = 0.5 * std::erfc(-u * INV_SQRT_2);
        out_log_cdf = std::log(cdf);
        out_inv_mills = (INV_SQRT_2PI * std::exp(-0.5 * u * u)) / cdf;
        return;
    }
    const double t = -u;
    if (t > 1e150) {
        out_inv_mills = t;
        out_log_cdf = -std::numeric_limits<double>::infinity();
        return;
    }
    double cf = 0.0;
    for (int k = 40; k >= 1; --k) {
        cf = static_cast<double>(k) / (t + cf);
    }
    const double inv_mills = t + cf;
    out_inv_mills = inv_mills;
    out_log_cdf = -0.5 * t * t - HALF_LOG_2PI - std::log(inv_mills);
}

static inline void det_miss_log_and_deriv(double z, int link, double& out_log_miss, double& out_dlog_dz) {
    if (link == 0) {
        double lc = 0.0, im = 0.0;
        norm_log_cdf_and_inv_mills(-z, lc, im);
        out_log_miss = lc;
        out_dlog_dz = -im;
    } else {
        if (z <= 0.0) {
            const double ez = std::exp(z);
            out_log_miss = -std::log1p(ez);
            out_dlog_dz = -ez / (1.0 + ez);
        } else {
            const double emz = std::exp(-z);
            out_log_miss = -z - std::log1p(emz);
            out_dlog_dz = -1.0 / (1.0 + emz);
        }
    }
}

// ===========================================================================
// 5. Fused C++17 OpenMP + FMV AVX-512/AVX2 GH-16 MNAR Newton & Null Fisher
// ===========================================================================

constexpr double GL64_POS_X[32] = {
    2.43502926634244291e-02, 7.29931217877990424e-02, 1.21462819296120544e-01, 1.69644420423992831e-01,
    2.17423643740007083e-01, 2.64687162208767424e-01, 3.11322871990210970e-01, 3.57220158337668126e-01,
    4.02270157963991626e-01, 4.46366017253464087e-01, 4.89403145707052956e-01, 5.31279464019894565e-01,
    5.71895646202634000e-01, 6.11155355172393278e-01, 6.48965471254657311e-01, 6.85236313054233270e-01,
    7.19881850171610882e-01, 7.52819907260531940e-01, 7.83972358943341385e-01, 8.13265315122797539e-01,
    8.40629296252580316e-01, 8.65999398154092770e-01, 8.89315445995114140e-01, 9.10522137078502825e-01,
    9.29569172131939570e-01, 9.46411374858402765e-01, 9.61008799652053769e-01, 9.73326827789910975e-01,
    9.83336253884625977e-01, 9.91013371476744287e-01, 9.96340116771955220e-01, 9.99305041735772170e-01
};

constexpr double GL64_POS_W[32] = {
    4.86909570091398139e-02, 4.85754674415035115e-02, 4.83447622348029959e-02, 4.79993885964584213e-02,
    4.75401657148304194e-02, 4.69681828162100759e-02, 4.62847965813144718e-02, 4.54916279274181837e-02,
    4.45905581637565662e-02, 4.35837245293235476e-02, 4.24735151236536115e-02, 4.12625632426235761e-02,
    3.99537411327205438e-02, 3.85501531786156398e-02, 3.70551285402400885e-02, 3.54722132568823026e-02,
    3.38051618371417936e-02, 3.20579283548514948e-02, 3.02346570724025543e-02, 2.83396726142595354e-02,
    2.63774697150549117e-02, 2.43527025687112000e-02, 2.22701738083829689e-02, 2.01348231535300876e-02,
    1.79517157756972842e-02, 1.57260304760250304e-02, 1.34630478967178602e-02, 1.11681394601310276e-02,
    8.84675982636339703e-03, 6.50445796897850242e-03, 4.14703326056449929e-03, 1.78328072169413993e-03
};

static inline double gh_logaddexp(double a, double b) {
    if (a == -std::numeric_limits<double>::infinity()) return b;
    if (b == -std::numeric_limits<double>::infinity()) return a;
    const double m = (a >= b) ? a : b;
    const double d = (a >= b) ? (b - a) : (a - b);
    return m + std::log1p(std::exp(d));
}

static inline double gh_sigmoid(double x) {
    if (x >= 0.0) {
        const double ex = std::exp(-x);
        return 1.0 / (1.0 + ex);
    }
    const double ex = std::exp(x);
    return ex / (1.0 + ex);
}

static inline double gh_huber_kappa2(double c_h) {
    if (!std::isfinite(c_h) || c_h > 38.0) return 1.0;
    if (c_h < 1e-3) {
        const double k2 = c_h * c_h * (1.0 - (2.0 / 3.0) * INV_SQRT_2PI * c_h);
        return (k2 > 0.0) ? k2 : std::numeric_limits<double>::min();
    }
    const double k2 = std::erf(c_h * INV_SQRT_2)
        - 2.0 * c_h * INV_SQRT_2PI * std::exp(-0.5 * c_h * c_h)
        + c_h * c_h * std::erfc(c_h * INV_SQRT_2);
    return (k2 > 0.0) ? k2 : std::numeric_limits<double>::min();
}

static inline double gh_median_vec(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    const size_t n = v.size();
    const size_t mid = n / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    if ((n & 1u) != 0u) return v[mid];
    const double hi = v[mid];
    const double lo = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (lo + hi);
}

// FMV AVX-512 / AVX2 / Scalar 16-node GH-16 vector prep & reduction
static QUICKMAFFS_NOINLINE void gh16_affine_nodes_scalar(double z0, double slope, double out_z[16]) {
    for (int k = 0; k < 16; ++k) out_z[k] = z0 + slope * GH16_X[k];
}

static QUICKMAFFS_NOINLINE void gh16_post_reduce_scalar(
    const double w_post[16],
    const double dlog_dz[16],
    double b_i,
    double& out_sum_w,
    double& out_sum_wd
) {
    double sw = 0.0, sd = 0.0;
    for (int k = 0; k < 16; ++k) {
        sw += w_post[k];
        sd += w_post[k] * dlog_dz[k];
    }
    out_sum_w = sw;
    out_sum_wd = sd * b_i;
}

#if QUICKMAFFS_EXACT_HAS_AVX2
static QUICKMAFFS_NOINLINE QUICKMAFFS_TARGET_AVX2 void gh16_affine_nodes_avx2(double z0, double slope, double out_z[16]) {
    const __m256d vz0 = _mm256_set1_pd(z0);
    const __m256d vsl = _mm256_set1_pd(slope);
    for (int k = 0; k < 16; k += 4) {
        _mm256_storeu_pd(out_z + k, _mm256_fmadd_pd(vsl, _mm256_loadu_pd(GH16_X + k), vz0));
    }
}

static QUICKMAFFS_NOINLINE QUICKMAFFS_TARGET_AVX2 void gh16_post_reduce_avx2(
    const double w_post[16],
    const double dlog_dz[16],
    double b_i,
    double& out_sum_w,
    double& out_sum_wd
) {
    __m256d vsw = _mm256_setzero_pd();
    __m256d vsd = _mm256_setzero_pd();
    for (int k = 0; k < 16; k += 4) {
        const __m256d vw = _mm256_loadu_pd(w_post + k);
        const __m256d vd = _mm256_loadu_pd(dlog_dz + k);
        vsw = _mm256_add_pd(vsw, vw);
        vsd = _mm256_fmadd_pd(vw, vd, vsd);
    }
    alignas(32) double tw[4], td[4];
    _mm256_store_pd(tw, vsw);
    _mm256_store_pd(td, vsd);
    out_sum_w = (tw[0] + tw[1]) + (tw[2] + tw[3]);
    out_sum_wd = ((td[0] + td[1]) + (td[2] + td[3])) * b_i;
}
#endif

#if QUICKMAFFS_EXACT_HAS_AVX512
static QUICKMAFFS_NOINLINE QUICKMAFFS_TARGET_AVX512 void gh16_affine_nodes_avx512(double z0, double slope, double out_z[16]) {
    const __m512d vz0 = _mm512_set1_pd(z0);
    const __m512d vsl = _mm512_set1_pd(slope);
    _mm512_storeu_pd(out_z, _mm512_fmadd_pd(vsl, _mm512_loadu_pd(GH16_X), vz0));
    _mm512_storeu_pd(out_z + 8, _mm512_fmadd_pd(vsl, _mm512_loadu_pd(GH16_X + 8), vz0));
}

static QUICKMAFFS_NOINLINE QUICKMAFFS_TARGET_AVX512 void gh16_post_reduce_avx512(
    const double w_post[16],
    const double dlog_dz[16],
    double b_i,
    double& out_sum_w,
    double& out_sum_wd
) {
    const __m512d vw0 = _mm512_loadu_pd(w_post);
    const __m512d vw1 = _mm512_loadu_pd(w_post + 8);
    const __m512d vd0 = _mm512_loadu_pd(dlog_dz);
    const __m512d vd1 = _mm512_loadu_pd(dlog_dz + 8);
    out_sum_w = _mm512_reduce_add_pd(_mm512_add_pd(vw0, vw1));
    out_sum_wd = _mm512_reduce_add_pd(_mm512_fmadd_pd(vw1, vd1, _mm512_mul_pd(vw0, vd0))) * b_i;
}
#endif

// Evaluate single missing observation: log[pi0 + (1-pi0) * int (1 - G(alpha + beta*y)) N(y; mu, sig^2) dy]
// and exact analytical d/d(mu), matching peptide_proteomics._eval_gh_mnar_mix to < 1e-13.
static inline void gh_eval_mnar_mix_one(
    double mu,
    double sig,
    double alp,
    double bet,
    double pi0,
    int link,
    int isa_lvl,
    double& out_ll,
    double& out_dmu
) {
    double ll_mn = 0.0;
    double dm_mn = 0.0;

    if (link == 0) {
        // Exact analytical probit convolution for ALL probit slopes (value + score)
        if (bet == 0.0) {
            double lc = 0.0, im = 0.0;
            norm_log_cdf_and_inv_mills(-alp, lc, im);
            ll_mn = lc;
            dm_mn = 0.0;
        } else {
            const double bs = bet * sig;
            const double d = std::hypot(1.0, bs);
            const double b_til = bet / d;
            const double z_sh = -(alp / d + b_til * mu);
            double lc = 0.0, im = 0.0;
            norm_log_cdf_and_inv_mills(z_sh, lc, im);
            ll_mn = lc;
            dm_mn = -b_til * im;
        }
    } else if (std::isfinite(bet * sig) && (bet * sig) > 1.2) {
        {
            const double sig_i = std::max(sig, 1e-12);
            const double bet_i = std::max(bet, 1e-12);
            const double y0_i = -alp / bet_i;
            const double half_w = 20.0 / bet_i;
            const double y_lo = y0_i - half_w;
            const double y_hi = y0_i + half_w;
            const double z_lo = (y_lo - mu) / sig_i;
            double log_tail_lo = 0.0, im_dummy = 0.0;
            norm_log_cdf_and_inv_mills(z_lo, log_tail_lo, im_dummy);
            const double mid_y = 0.5 * (y_hi + y_lo);
            const double jac = 0.5 * (y_hi - y_lo);
            const double log_sig_c = std::log(sig_i) + HALF_LOG_2PI;
            double p_mid = 0.0;
            double dp_mid = 0.0;
            for (int k = 0; k < 32; ++k) {
                const double xk = GL64_POS_X[k];
                const double wk = GL64_POS_W[k];
                for (int sgn = -1; sgn <= 1; sgn += 2) {
                    const double yq = mid_y + jac * (static_cast<double>(sgn) * xk);
                    const double zq = (yq - mu) / sig_i;
                    const double log_phi = -0.5 * zq * zq - log_sig_c;
                    if (log_phi > -700.0) {
                        const double phiq = std::exp(log_phi);
                        const double etaq = alp + bet_i * yq;
                        const double omg = gh_sigmoid(-etaq);
                        const double gq = gh_sigmoid(etaq);
                        const double gpq = gq * omg;
                        p_mid += wk * omg * phiq;
                        dp_mid += wk * (bet_i * gpq) * phiq;
                    }
                }
            }
            p_mid *= jac;
            const double log_p_mid = (p_mid > 0.0) ? std::log(p_mid) : -std::numeric_limits<double>::infinity();

            // Exact closed-form upper tail on (y_hi, +inf): 1 - sigmoid(a + b y) ~ exp(-(a + b y))
            // Integral = exp(-a - b*mu + 0.5*(b*sig)^2) * Phi((mu - b*sig^2 - y_hi) / sig)
            const double z_up = (mu - bet_i * sig_i * sig_i - y_hi) / sig_i;
            double lc_up = 0.0, im_up = 0.0;
            norm_log_cdf_and_inv_mills(z_up, lc_up, im_up);
            const double log_tail_up = -alp - bet_i * mu + 0.5 * (bet_i * sig_i) * (bet_i * sig_i) + lc_up;

            // Combine log(p_tail_lo + p_mid + p_tail_up) without underflow
            const double log_tot = gh_logaddexp(gh_logaddexp(log_tail_lo, log_p_mid), log_tail_up);
            if (std::isfinite(log_tot) && log_tot > -1e300) {
                ll_mn = log_tot;
                const double w_mid = (log_p_mid > -std::numeric_limits<double>::infinity())
                    ? std::exp(std::max(log_p_mid - log_tot, -745.0)) : 0.0;
                const double w_up = (log_tail_up > -std::numeric_limits<double>::infinity())
                    ? std::exp(std::max(log_tail_up - log_tot, -745.0)) : 0.0;
                // d(p_mid)/dmu = -jac * dp_mid; d(p_tail_lo)/dmu = -phi((y_lo-mu)/sig)/sig
                // d(p_tail_up)/dmu = -bet_i * p_tail_up + exp(-alp - bet_i*y_hi) * phi((y_hi-mu)/sig)/sig
                // Notice boundary terms at y_lo and y_hi cancel identically with Leibniz terms of int_{y_lo}^{y_hi}!
                // Wait: dp_mid above is the exact interior integral -int_{y_lo}^{y_hi} b G'(a+by) phi dy,
                // which by integration by parts equals d/dmu [p_tail_lo + p_mid + p_tail_up] - (-bet_i * p_tail_up)
                // minus tiny (1 - sigmoid(y_lo)) boundary difference ~ O(exp(-20)).
                const double term_mid = (p_mid > 0.0) ? (w_mid * (-jac * dp_mid / p_mid)) : 0.0;
                const double term_up = -bet_i * w_up;
                dm_mn = term_mid + term_up;
            } else {
                const double z_eff = (y0_i - mu) / sig_i;
                double lc = 0.0, im = 0.0;
                norm_log_cdf_and_inv_mills(z_eff, lc, im);
                ll_mn = lc;
                dm_mn = -im / sig_i;
            }
        }
    } else if (sig == 0.0 || bet == 0.0) {
        const double z0 = (bet == 0.0) ? alp : (alp + bet * mu);
        double lm = 0.0, dlm = 0.0;
        det_miss_log_and_deriv(z0, link, lm, dlm);
        ll_mn = lm;
        dm_mn = (bet == 0.0) ? 0.0 : (dlm * bet);
    } else {
        const double z0 = alp + bet * mu;
        const double slope = bet * SQRT_2 * sig;
        alignas(64) double z_nodes[16];
        if (isa_lvl == 2) {
#if QUICKMAFFS_EXACT_HAS_AVX512
            gh16_affine_nodes_avx512(z0, slope, z_nodes);
#else
            gh16_affine_nodes_scalar(z0, slope, z_nodes);
#endif
        } else if (isa_lvl == 1) {
#if QUICKMAFFS_EXACT_HAS_AVX2
            gh16_affine_nodes_avx2(z0, slope, z_nodes);
#else
            gh16_affine_nodes_scalar(z0, slope, z_nodes);
#endif
        } else {
            gh16_affine_nodes_scalar(z0, slope, z_nodes);
        }

        alignas(64) double ell[16];
        alignas(64) double dlog_dz[16];
        double max_ell = -std::numeric_limits<double>::infinity();
        for (int k = 0; k < 16; ++k) {
            double lm = 0.0, dlm = 0.0;
            det_miss_log_and_deriv(z_nodes[k], link, lm, dlm);
            const double ek = GH16_LOG_W[k] + lm;
            ell[k] = ek;
            dlog_dz[k] = dlm;
            if (ek > max_ell) max_ell = ek;
        }
        if (!std::isfinite(max_ell)) {
            ll_mn = max_ell;
            const int k_dom = (slope >= 0.0) ? 0 : 15;
            dm_mn = dlog_dz[k_dom] * bet;
        } else {
            alignas(64) double w_post[16];
            for (int k = 0; k < 16; ++k) w_post[k] = std::exp(ell[k] - max_ell);
            double sum_exp = 0.0, sum_wd = 0.0;
            if (isa_lvl == 2) {
#if QUICKMAFFS_EXACT_HAS_AVX512
                gh16_post_reduce_avx512(w_post, dlog_dz, bet, sum_exp, sum_wd);
#else
                gh16_post_reduce_scalar(w_post, dlog_dz, bet, sum_exp, sum_wd);
#endif
            } else if (isa_lvl == 1) {
#if QUICKMAFFS_EXACT_HAS_AVX2
                gh16_post_reduce_avx2(w_post, dlog_dz, bet, sum_exp, sum_wd);
#else
                gh16_post_reduce_scalar(w_post, dlog_dz, bet, sum_exp, sum_wd);
#endif
            } else {
                gh16_post_reduce_scalar(w_post, dlog_dz, bet, sum_exp, sum_wd);
            }
            ll_mn = max_ell + std::log(sum_exp);
            dm_mn = sum_wd / sum_exp;
        }
    }

    if (pi0 <= 0.0) {
        out_ll = ll_mn;
        out_dmu = dm_mn;
        return;
    }
    const double log_p = std::log(std::max(pi0, 1e-300));
    const double log_1mp = std::log1p(-std::min(pi0, 1.0 - 1e-15));
    const double log_mnar = log_1mp + ll_mn;
    const double log_mix = gh_logaddexp(log_p, log_mnar);
    double w_mnar = 0.0;
    if (std::isfinite(log_mix) && std::isfinite(log_mnar)) {
        const double diff = std::clamp(log_mnar - log_mix, -700.0, 0.0);
        w_mnar = std::exp(diff);
    }
    out_ll = log_mix;
    out_dmu = w_mnar * dm_mn;
}

// Exact Spec 07.3 missing-run curvature kappa_miss_s(mu) >= 0
static inline double gh_eval_mnar_curv_one(
    double mu,
    double sig,
    double alp,
    double bet,
    double pi0,
    int link,
    int isa_lvl
) {
    if (link == 0) {
        // Exact closed-form probit curvature (Spec 07.3 eq. 217)
        if (bet == 0.0) return 0.0;
        const double bs = bet * sig;
        const double d = std::hypot(1.0, bs);
        const double b_til = bet / d;
        const double z = -(alp / d + b_til * mu);
        double lc = 0.0, lam = 0.0;
        norm_log_cdf_and_inv_mills(z, lc, lam);
        double w_mnar = 1.0;
        if (pi0 > 0.0) {
            const double log_p = std::log(std::max(pi0, 1e-300));
            const double log_1mp = std::log1p(-std::min(pi0, 1.0 - 1e-15));
            const double log_mnar = log_1mp + lc;
            const double log_mix = gh_logaddexp(log_p, log_mnar);
            if (std::isfinite(log_mix) && std::isfinite(log_mnar)) {
                w_mnar = std::exp(std::clamp(log_mnar - log_mix, -700.0, 0.0));
            } else {
                w_mnar = 0.0;
            }
        }
        const double inner = w_mnar * lam + z;
        if (!(inner > 0.0) || !(w_mnar > 0.0)) return 0.0;
        const double k_val = (b_til * b_til) * w_mnar * lam * inner;
        return (std::isfinite(k_val) && k_val > 0.0) ? k_val : 0.0;
    }

    // Logistic link
    const double bs = bet * sig;
    if (std::isfinite(bs) && bs > 1.2) {
        // Centered finite difference matching Spec 07.3 eq. 221 for sharp GL-64 branch
        constexpr double eps = 1e-4;
        double ll_p = 0.0, dm_p = 0.0, ll_m = 0.0, dm_m = 0.0;
        gh_eval_mnar_mix_one(mu + eps, sig, alp, bet, pi0, 1, isa_lvl, ll_p, dm_p);
        gh_eval_mnar_mix_one(mu - eps, sig, alp, bet, pi0, 1, isa_lvl, ll_m, dm_m);
        const double curv = -(dm_p - dm_m) / (2.0 * eps);
        return (std::isfinite(curv) && curv > 0.0) ? curv : 0.0;
    }

    // Exact GH-16 logistic quadrature curvature (Spec 07.3 eq. 220)
    const double z0 = alp + bet * mu;
    const double slope = bet * SQRT_2 * sig;
    alignas(64) double z_nodes[16];
    if (isa_lvl == 2) {
#if QUICKMAFFS_EXACT_HAS_AVX512
        gh16_affine_nodes_avx512(z0, slope, z_nodes);
#else
        gh16_affine_nodes_scalar(z0, slope, z_nodes);
#endif
    } else if (isa_lvl == 1) {
#if QUICKMAFFS_EXACT_HAS_AVX2
        gh16_affine_nodes_avx2(z0, slope, z_nodes);
#else
        gh16_affine_nodes_scalar(z0, slope, z_nodes);
#endif
    } else {
        gh16_affine_nodes_scalar(z0, slope, z_nodes);
    }

    const double omp = 1.0 - pi0;
    const double log_p0 = (pi0 > 0.0) ? std::log(std::max(pi0, 1e-300)) : -std::numeric_limits<double>::infinity();
    const double log_1mp = std::log1p(-std::min(pi0, 1.0 - 1e-15));
    double ell[16], gm[16], pk_arr[16];
    double max_ell = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < 16; ++k) {
        const double zk = z_nodes[k];
        const double pk = gh_sigmoid(zk);
        const double om_pk = gh_sigmoid(-zk);
        pk_arr[k] = pk;
        // m(y_k) = pi0 + (1 - pi0) * (1 - pk)
        double log_ompk = (zk <= 0.0) ? -std::log1p(std::exp(zk)) : (-zk - std::log1p(std::exp(-zk)));
        const double log_mk = (pi0 > 0.0) ? gh_logaddexp(log_p0, log_1mp + log_ompk) : log_ompk;
        const double ek = GH16_LOG_W[k] + log_mk;
        ell[k] = ek;
        if (ek > max_ell) max_ell = ek;
        // g_m,k = -bet * (1 - pi0) * pk * (1 - pk) / m(y_k)
        // Compute ratio in log-safe form: m_k = pi0 + (1-pi0)*(1-pk)
        const double mk = pi0 + omp * om_pk;
        if (mk > 1e-300) {
            gm[k] = -(bet * omp * pk * om_pk) / mk;
        } else {
            gm[k] = -bet * pk;  // pi0 == 0 limit: (1 - pk) cancels
        }
    }
    if (!std::isfinite(max_ell)) return 0.0;
    double sum_w = 0.0;
    double w_post[16];
    for (int k = 0; k < 16; ++k) {
        w_post[k] = std::exp(ell[k] - max_ell);
        sum_w += w_post[k];
    }
    if (!(sum_w > 0.0)) return 0.0;
    const double inv_sw = 1.0 / sum_w;
    double mean_gm = 0.0;
    double mean_m2 = 0.0;
    for (int k = 0; k < 16; ++k) {
        const double gam_k = w_post[k] * inv_sw;
        mean_gm += gam_k * gm[k];
        mean_m2 += gam_k * gm[k] * bet * (1.0 - 2.0 * pk_arr[k]);
    }
    const double curv = mean_gm * mean_gm - mean_m2;
    return (std::isfinite(curv) && curv > 0.0) ? curv : 0.0;
}

// Small symmetric cyclic Jacobi eigendecomposition (eigenvalues sorted descending, V column-major by eig idx: V[row*n + col])
static inline void gh_sym_eigh_desc(
    const double* A_in,
    size_t n,
    std::vector<double>& work,
    std::vector<double>& vals,
    std::vector<double>& vecs
) {
    vals.resize(n);
    vecs.assign(n * n, 0.0);
    for (size_t i = 0; i < n; ++i) vecs[i * n + i] = 1.0;
    if (n == 0) return;
    if (n == 1) {
        vals[0] = A_in[0];
        return;
    }
    work.assign(A_in, A_in + n * n);
    double max_el = 0.0;
    for (size_t i = 0; i < n * n; ++i) {
        const double av = std::abs(work[i]);
        if (av > max_el) max_el = av;
    }
    if (!(max_el > 0.0)) {
        std::fill(vals.begin(), vals.end(), 0.0);
        return;
    }
    const double eps = 1e-15 * max_el;
    for (int sweep = 0; sweep < 64; ++sweep) {
        double max_off = 0.0;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1; q < n; ++q) {
                const double apq = work[p * n + q];
                const double aapq = std::abs(apq);
                if (aapq > max_off) max_off = aapq;
                if (aapq <= eps) continue;
                const double app = work[p * n + p];
                const double aqq = work[q * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                work[p * n + p] = app - t * apq;
                work[q * n + q] = aqq + t * apq;
                work[p * n + q] = 0.0;
                work[q * n + p] = 0.0;
                for (size_t r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = work[r * n + p];
                    const double arq = work[r * n + q];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    work[r * n + p] = nrp;
                    work[p * n + r] = nrp;
                    work[r * n + q] = nrq;
                    work[q * n + r] = nrq;
                }
                for (size_t r = 0; r < n; ++r) {
                    const double vrp = vecs[r * n + p];
                    const double vrq = vecs[r * n + q];
                    vecs[r * n + p] = c * vrp - s * vrq;
                    vecs[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if (max_off <= eps) break;
    }
    for (size_t i = 0; i < n; ++i) vals[i] = work[i * n + i];
    // Sort eigenvalues descending
    for (size_t i = 0; i < n; ++i) {
        size_t best = i;
        for (size_t j = i + 1; j < n; ++j) {
            if (vals[j] > vals[best]) best = j;
        }
        if (best != i) {
            std::swap(vals[i], vals[best]);
            for (size_t r = 0; r < n; ++r) std::swap(vecs[r * n + i], vecs[r * n + best]);
        }
    }
}

static inline bool gh_solve_spd(
    const double* H_in,
    const double* rhs,
    size_t dim,
    std::vector<double>& L,
    std::vector<double>& y_tmp,
    std::vector<double>& e_work,
    std::vector<double>& e_vals,
    std::vector<double>& e_vecs,
    double* out_x
) {
    if (dim == 0) return true;
    if (dim == 1) {
        if (!std::isfinite(H_in[0]) || std::abs(H_in[0]) <= 1e-300) return false;
        out_x[0] = rhs[0] / H_in[0];
        return std::isfinite(out_x[0]);
    }
    if (dim == 2) {
        const double a = H_in[0];
        const double b = 0.5 * (H_in[1] + H_in[2]);
        const double d = H_in[3];
        const double det = a * d - b * b;
        if (std::isfinite(det) && det > 1e-30 * std::max(a * d, 1.0)) {
            const double inv_det = 1.0 / det;
            out_x[0] = (d * rhs[0] - b * rhs[1]) * inv_det;
            out_x[1] = (-b * rhs[0] + a * rhs[1]) * inv_det;
            if (std::isfinite(out_x[0]) && std::isfinite(out_x[1])) return true;
        }
    }
    // Cholesky solve
    L.assign(dim * dim, 0.0);
    y_tmp.resize(dim);
    bool chol_ok = true;
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double s = 0.5 * (H_in[i * dim + j] + H_in[j * dim + i]);
            for (size_t r = 0; r < j; ++r) s -= L[i * dim + r] * L[j * dim + r];
            if (i == j) {
                if (!(s > 0.0) || !std::isfinite(s)) { chol_ok = false; break; }
                L[i * dim + j] = std::sqrt(s);
            } else {
                L[i * dim + j] = s / L[j * dim + j];
            }
        }
        if (!chol_ok) break;
    }
    if (chol_ok) {
        for (size_t i = 0; i < dim; ++i) {
            double s = rhs[i];
            for (size_t r = 0; r < i; ++r) s -= L[i * dim + r] * y_tmp[r];
            y_tmp[i] = s / L[i * dim + i];
        }
        for (size_t ii = dim; ii-- > 0;) {
            double s = y_tmp[ii];
            for (size_t r = ii + 1; r < dim; ++r) s -= L[r * dim + ii] * out_x[r];
            out_x[ii] = s / L[ii * dim + ii];
        }
        bool fin = true;
        for (size_t i = 0; i < dim; ++i) if (!std::isfinite(out_x[i])) { fin = false; break; }
        if (fin) return true;
    }
    // Jacobi pseudoinverse fallback
    std::vector<double> H_sym(dim * dim);
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j < dim; ++j) {
            H_sym[i * dim + j] = 0.5 * (H_in[i * dim + j] + H_in[j * dim + i]);
        }
    }
    gh_sym_eigh_desc(H_sym.data(), dim, e_work, e_vals, e_vecs);
    const double emax = (dim > 0 && std::isfinite(e_vals[0])) ? e_vals[0] : 0.0;
    if (!(emax > 0.0)) return false;
    const double cut = 1e-12 * emax;
    std::fill_n(out_x, dim, 0.0);
    for (size_t k = 0; k < dim; ++k) {
        if (!(e_vals[k] > cut)) continue;
        double dot = 0.0;
        for (size_t i = 0; i < dim; ++i) dot += e_vecs[i * dim + k] * rhs[i];
        const double coef = dot / e_vals[k];
        for (size_t i = 0; i < dim; ++i) out_x[i] += e_vecs[i * dim + k] * coef;
    }
    for (size_t i = 0; i < dim; ++i) if (!std::isfinite(out_x[i])) return false;
    return true;
}

static inline void gh_ols_lstsq(
    const double* A_rows,   // [n_rows * dim]
    const double* y_rows,   // [n_rows]
    size_t n_rows,
    size_t dim,
    std::vector<double>& G,
    std::vector<double>& rhs,
    std::vector<double>& e_work,
    std::vector<double>& e_vals,
    std::vector<double>& e_vecs,
    double* out_par
) {
    if (dim == 0) return;
    if (n_rows == 0) { std::fill_n(out_par, dim, 0.0); return; }
    G.assign(dim * dim, 0.0);
    rhs.assign(dim, 0.0);
    for (size_t i = 0; i < n_rows; ++i) {
        const double* ai = A_rows + i * dim;
        const double yi = y_rows[i];
        for (size_t p = 0; p < dim; ++p) {
            rhs[p] += ai[p] * yi;
            for (size_t q = p; q < dim; ++q) G[p * dim + q] += ai[p] * ai[q];
        }
    }
    for (size_t p = 0; p < dim; ++p) {
        for (size_t q = 0; q < p; ++q) G[p * dim + q] = G[q * dim + p];
    }
    gh_sym_eigh_desc(G.data(), dim, e_work, e_vals, e_vecs);
    const double emax = std::isfinite(e_vals[0]) ? e_vals[0] : 0.0;
    std::fill_n(out_par, dim, 0.0);
    if (!(emax > 0.0)) return;
    const double cut = 1e-12 * emax;
    for (size_t k = 0; k < dim; ++k) {
        if (!(e_vals[k] > cut)) continue;
        double dot = 0.0;
        for (size_t p = 0; p < dim; ++p) dot += e_vecs[p * dim + k] * rhs[p];
        const double coef = dot / e_vals[k];
        for (size_t p = 0; p < dim; ++p) out_par[p] += e_vecs[p * dim + k] * coef;
    }
}

struct GhNewtonScratch {
    std::vector<uint8_t> obs, miss, active_run, obs_a, miss_a;
    std::vector<double> qn_act, x_full, sig_o, inv_so, inv_so2;
    std::vector<double> mu, g_mu, w_mu, grad, H, H_reg, step, par_cur, par_try, g_try, H_try, gm_try;
    std::vector<double> L, y_tmp, e_work, e_vals, e_vecs, gram, rhs;
    std::vector<double> a_sub, y_sub, lod_buf, sig_buf;
    std::vector<double> g0_ols, g0_hat, gm_null, best_par, st_buf;
};

}  // namespace

extern "C" {

int quickmaffs_exact_isa_level(void) {
    return detect_runtime_isa();
}

int quickmaffs_exact_signflip_f64_isa(
    const double* scores_soa,
    size_t p_donors,
    size_t g_features,
    size_t max_flips,
    uint64_t seed,
    double tol_rel,
    size_t n_threads,
    int isa_mode,
    double* out_t_obs,
    double* out_p_exact,
    double* out_p_mid,
    uint64_t* out_b_strict,
    uint64_t* out_b_tie,
    uint64_t* out_n_total,
    uint8_t* out_is_exact
) {
    if (!out_p_exact || (g_features > 0 && !scores_soa)) return -1;
    if (p_donors == 0 || p_donors > (static_cast<size_t>(1) << 30) ||
        max_flips == 0 || max_flips >= (static_cast<size_t>(1) << 62) ||
        g_features >= (static_cast<size_t>(1) << 50) || !std::isfinite(tol_rel)) {
        return -2;
    }
    if (g_features == 0) return 0;

    try {

    const double eff_tol = (tol_rel < 0.0) ? 1e-12 : tol_rel;
    [[maybe_unused]] const int eff_threads = resolve_threads(n_threads);
    const int eff_isa = resolve_isa_mode(isa_mode);

    const bool use_exact =
        (p_donors <= MAX_EXACT_SIGNFLIP_P) &&
        ((static_cast<uint64_t>(1) << (p_donors - 1)) <= static_cast<uint64_t>(max_flips));
    const uint64_t n_total = use_exact
        ? (static_cast<uint64_t>(1) << (p_donors - 1))
        : static_cast<uint64_t>(max_flips);

    const size_t n_tiles = (g_features + TILE_W - 1u) / TILE_W;

    if (use_exact) {
#ifdef _OPENMP
        #pragma omp parallel num_threads(eff_threads) if (n_tiles >= 2)
#endif
        {
            std::vector<double> U(p_donors * TILE_W, 0.0);
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t tile = 0; tile < n_tiles; ++tile) {
                const size_t g0 = tile * TILE_W;
                const size_t width = std::min<size_t>(TILE_W, g_features - g0);
                TilePrep32 prep;
                prepare_signflip_tile32(scores_soa, p_donors, g_features, g0, width, eff_tol, U.data(), prep);

                alignas(64) uint64_t cnt_strict[TILE_W] = {};
                alignas(64) uint64_t cnt_tie[TILE_W];
                for (size_t l = 0; l < TILE_W; ++l) cnt_tie[l] = 1;
                bool any_active = false;
                for (size_t l = 0; l < width; ++l) {
                    if (prep.status[l] == 0) { any_active = true; break; }
                }
                if (any_active) {
                    if (eff_isa == 2) {
#if QUICKMAFFS_EXACT_HAS_AVX512
                        signflip_gray_tile32_avx512(U.data(), p_donors, prep.lo, prep.hi, cnt_strict, cnt_tie);
#else
                        signflip_gray_tile32_scalar(U.data(), p_donors, prep.lo, prep.hi, cnt_strict, cnt_tie);
#endif
                    } else if (eff_isa == 1) {
#if QUICKMAFFS_EXACT_HAS_AVX2
                        signflip_gray_tile32_avx2(U.data(), p_donors, prep.lo, prep.hi, cnt_strict, cnt_tie);
#else
                        signflip_gray_tile32_scalar(U.data(), p_donors, prep.lo, prep.hi, cnt_strict, cnt_tie);
#endif
                    } else {
                        signflip_gray_tile32_scalar(U.data(), p_donors, prep.lo, prep.hi, cnt_strict, cnt_tie);
                    }
                }
                finalize_signflip_tile32(
                    g0, width, prep, cnt_strict, cnt_tie, n_total, true,
                    out_t_obs, out_p_exact, out_p_mid, out_b_strict, out_b_tie, out_n_total, out_is_exact
                );
            }
        }
    } else {
        const size_t n_blocks = (max_flips + MC_BLOCK_SIZE - 1u) / MC_BLOCK_SIZE;
#ifdef _OPENMP
        #pragma omp parallel num_threads(eff_threads) if (n_tiles >= 2)
#endif
        {
            std::vector<double> U(p_donors * TILE_W, 0.0);
            std::vector<double> signs_blk;
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t tile = 0; tile < n_tiles; ++tile) {
                const size_t g0 = tile * TILE_W;
                const size_t width = std::min<size_t>(TILE_W, g_features - g0);
                TilePrep32 prep;
                prepare_signflip_tile32(scores_soa, p_donors, g_features, g0, width, eff_tol, U.data(), prep);

                alignas(64) uint64_t cnt_strict[TILE_W] = {};
                alignas(64) uint64_t cnt_tie[TILE_W] = {};
                bool any_active = false;
                for (size_t l = 0; l < width; ++l) {
                    if (prep.status[l] == 0) { any_active = true; break; }
                }
                if (any_active) {
                    for (size_t blk = 0; blk < n_blocks; ++blk) {
                        const size_t b0 = blk * MC_BLOCK_SIZE;
                        const size_t n_draws = std::min<size_t>(MC_BLOCK_SIZE, max_flips - b0);
                        generate_mc_sign_block(seed, static_cast<uint64_t>(blk), n_draws, p_donors, signs_blk);
                        if (eff_isa == 2) {
#if QUICKMAFFS_EXACT_HAS_AVX512
                            signflip_mc_block32_avx512(
                                U.data(), p_donors, signs_blk.data(), n_draws,
                                prep.lo, prep.hi, cnt_strict, cnt_tie
                            );
#else
                            signflip_mc_block32_scalar(
                                U.data(), p_donors, signs_blk.data(), n_draws,
                                prep.lo, prep.hi, cnt_strict, cnt_tie
                            );
#endif
                        } else if (eff_isa == 1) {
#if QUICKMAFFS_EXACT_HAS_AVX2
                            signflip_mc_block32_avx2(
                                U.data(), p_donors, signs_blk.data(), n_draws,
                                prep.lo, prep.hi, cnt_strict, cnt_tie
                            );
#else
                            signflip_mc_block32_scalar(
                                U.data(), p_donors, signs_blk.data(), n_draws,
                                prep.lo, prep.hi, cnt_strict, cnt_tie
                            );
#endif
                        } else {
                            signflip_mc_block32_scalar(
                                U.data(), p_donors, signs_blk.data(), n_draws,
                                prep.lo, prep.hi, cnt_strict, cnt_tie
                            );
                        }
                    }
                }
                finalize_signflip_tile32(
                    g0, width, prep, cnt_strict, cnt_tie, n_total, false,
                    out_t_obs, out_p_exact, out_p_mid, out_b_strict, out_b_tie, out_n_total, out_is_exact
                );
            }
        }
    }

    return 0;
    } catch (...) {
        return -3;
    }
}

int quickmaffs_exact_signflip_f64(
    const double* scores_soa,
    size_t p_donors,
    size_t g_features,
    size_t max_flips,
    uint64_t seed,
    double tol_rel,
    size_t n_threads,
    double* out_t_obs,
    double* out_p_exact,
    double* out_p_mid,
    uint64_t* out_b_strict,
    uint64_t* out_b_tie,
    uint64_t* out_n_total,
    uint8_t* out_is_exact
) {
    return quickmaffs_exact_signflip_f64_isa(
        scores_soa, p_donors, g_features, max_flips, seed, tol_rel, n_threads, -1,
        out_t_obs, out_p_exact, out_p_mid, out_b_strict, out_b_tie, out_n_total, out_is_exact
    );
}

int quickmaffs_exact_perm_2arm_f64_isa(
    const double* scores_soa,
    const uint8_t* arm1_mask,
    size_t n_samples,
    size_t g_features,
    size_t max_perms,
    uint64_t seed,
    double tol_rel,
    size_t n_threads,
    int isa_mode,
    double* out_diff_obs,
    double* out_t_obs,
    double* out_p_exact,
    double* out_p_mid,
    uint64_t* out_b_strict,
    uint64_t* out_b_tie,
    uint64_t* out_n_total,
    uint8_t* out_is_exact
) {
    if (!out_p_exact || !arm1_mask || (g_features > 0 && !scores_soa)) return -1;
    if (n_samples < 2 || n_samples > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
        max_perms == 0 || max_perms >= (static_cast<size_t>(1) << 62) ||
        g_features >= (static_cast<size_t>(1) << 50) || !std::isfinite(tol_rel)) {
        return -2;
    }

    size_t n1 = 0;
    for (size_t i = 0; i < n_samples; ++i) {
        if (arm1_mask[i] > 1u) return -2;
        if (arm1_mask[i] == 1u) ++n1;
    }
    const size_t n0 = n_samples - n1;
    if (n0 == 0 || n1 == 0) return -2;
    if (g_features == 0) return 0;

    try {

    const double eff_tol = (tol_rel < 0.0) ? 1e-12 : tol_rel;
    [[maybe_unused]] const int eff_threads = resolve_threads(n_threads);
    const int eff_isa = resolve_isa_mode(isa_mode);

    const bool balanced = (n0 == n1);
    const bool small_is_arm1 = (n1 <= n0);
    const size_t k_small = small_is_arm1 ? n1 : n0;

    std::vector<size_t> row_order;
    row_order.reserve(n_samples);
    for (size_t i = 0; i < n_samples; ++i) {
        if ((arm1_mask[i] == 1u) == small_is_arm1) row_order.push_back(i);
    }
    for (size_t i = 0; i < n_samples; ++i) {
        if ((arm1_mask[i] == 1u) != small_is_arm1) row_order.push_back(i);
    }

    const uint64_t full_comb = binom_capped(n_samples, k_small, static_cast<uint64_t>(max_perms));
    const bool use_exact = (full_comb <= static_cast<uint64_t>(max_perms));
    const size_t n_tiles = (g_features + TILE_W - 1u) / TILE_W;

    if (use_exact) {
        const RevDoorPlan plan = build_revdoor_plan(n_samples, k_small, balanced, full_comb);
        const uint64_t mult = balanced ? 2ULL : 1ULL;

#ifdef _OPENMP
        #pragma omp parallel num_threads(eff_threads) if (n_tiles >= 2)
#endif
        {
            std::vector<double> U(n_samples * TILE_W, 0.0);
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t tile = 0; tile < n_tiles; ++tile) {
                const size_t g0 = tile * TILE_W;
                const size_t width = std::min<size_t>(TILE_W, g_features - g0);
                PermTilePrep32 prep;
                prepare_perm_tile32(
                    scores_soa, n_samples, g_features, g0, width, row_order,
                    k_small, small_is_arm1, n0, n1, eff_tol, U.data(), prep
                );

                alignas(64) uint64_t cnt_strict[TILE_W] = {};
                alignas(64) uint64_t cnt_tie[TILE_W];
                for (size_t l = 0; l < TILE_W; ++l) cnt_tie[l] = 1;
                bool any_active = false;
                for (size_t l = 0; l < width; ++l) {
                    if (prep.status[l] == 0) { any_active = true; break; }
                }
                if (any_active) {
                    if (eff_isa == 2) {
#if QUICKMAFFS_EXACT_HAS_AVX512
                        perm_revdoor_tile32_avx512(U.data(), plan, prep.lo, prep.hi, cnt_strict, cnt_tie);
#else
                        perm_revdoor_tile32_scalar(U.data(), plan, prep.lo, prep.hi, cnt_strict, cnt_tie);
#endif
                    } else if (eff_isa == 1) {
#if QUICKMAFFS_EXACT_HAS_AVX2
                        perm_revdoor_tile32_avx2(U.data(), plan, prep.lo, prep.hi, cnt_strict, cnt_tie);
#else
                        perm_revdoor_tile32_scalar(U.data(), plan, prep.lo, prep.hi, cnt_strict, cnt_tie);
#endif
                    } else {
                        perm_revdoor_tile32_scalar(U.data(), plan, prep.lo, prep.hi, cnt_strict, cnt_tie);
                    }
                }
                finalize_perm_tile32(
                    g0, width, prep, cnt_strict, cnt_tie, full_comb, mult, true,
                    out_diff_obs, out_t_obs, out_p_exact, out_p_mid,
                    out_b_strict, out_b_tie, out_n_total, out_is_exact
                );
            }
        }
    } else {
        const size_t n_blocks = (max_perms + MC_BLOCK_SIZE - 1u) / MC_BLOCK_SIZE;
#ifdef _OPENMP
        #pragma omp parallel num_threads(eff_threads) if (n_tiles >= 2)
#endif
        {
            std::vector<double> U(n_samples * TILE_W, 0.0);
            std::vector<uint32_t> idx_blk;
            std::vector<uint32_t> perm_scratch;
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t tile = 0; tile < n_tiles; ++tile) {
                const size_t g0 = tile * TILE_W;
                const size_t width = std::min<size_t>(TILE_W, g_features - g0);
                PermTilePrep32 prep;
                prepare_perm_tile32(
                    scores_soa, n_samples, g_features, g0, width, row_order,
                    k_small, small_is_arm1, n0, n1, eff_tol, U.data(), prep
                );

                alignas(64) uint64_t cnt_strict[TILE_W] = {};
                alignas(64) uint64_t cnt_tie[TILE_W] = {};
                bool any_active = false;
                for (size_t l = 0; l < width; ++l) {
                    if (prep.status[l] == 0) { any_active = true; break; }
                }
                if (any_active) {
                    for (size_t blk = 0; blk < n_blocks; ++blk) {
                        const size_t b0 = blk * MC_BLOCK_SIZE;
                        const size_t n_draws = std::min<size_t>(MC_BLOCK_SIZE, max_perms - b0);
                        generate_mc_perm_block(
                            seed, static_cast<uint64_t>(blk), n_draws, n_samples, k_small,
                            idx_blk, perm_scratch
                        );
                        if (eff_isa == 2) {
#if QUICKMAFFS_EXACT_HAS_AVX512
                            perm_mc_block32_avx512(
                                U.data(), k_small, idx_blk.data(), n_draws,
                                prep.lo, prep.hi, cnt_strict, cnt_tie
                            );
#else
                            perm_mc_block32_scalar(
                                U.data(), k_small, idx_blk.data(), n_draws,
                                prep.lo, prep.hi, cnt_strict, cnt_tie
                            );
#endif
                        } else if (eff_isa == 1) {
#if QUICKMAFFS_EXACT_HAS_AVX2
                            perm_mc_block32_avx2(
                                U.data(), k_small, idx_blk.data(), n_draws,
                                prep.lo, prep.hi, cnt_strict, cnt_tie
                            );
#else
                            perm_mc_block32_scalar(
                                U.data(), k_small, idx_blk.data(), n_draws,
                                prep.lo, prep.hi, cnt_strict, cnt_tie
                            );
#endif
                        } else {
                            perm_mc_block32_scalar(
                                U.data(), k_small, idx_blk.data(), n_draws,
                                prep.lo, prep.hi, cnt_strict, cnt_tie
                            );
                        }
                    }
                }
                finalize_perm_tile32(
                    g0, width, prep, cnt_strict, cnt_tie, static_cast<uint64_t>(max_perms), 1ULL, false,
                    out_diff_obs, out_t_obs, out_p_exact, out_p_mid,
                    out_b_strict, out_b_tie, out_n_total, out_is_exact
                );
            }
        }
    }

    return 0;
    } catch (...) {
        return -3;
    }
}

int quickmaffs_exact_perm_2arm_f64(
    const double* scores_soa,
    const uint8_t* arm1_mask,
    size_t n_samples,
    size_t g_features,
    size_t max_perms,
    uint64_t seed,
    double tol_rel,
    size_t n_threads,
    double* out_diff_obs,
    double* out_t_obs,
    double* out_p_exact,
    double* out_p_mid,
    uint64_t* out_b_strict,
    uint64_t* out_b_tie,
    uint64_t* out_n_total,
    uint8_t* out_is_exact
) {
    return quickmaffs_exact_perm_2arm_f64_isa(
        scores_soa, arm1_mask, n_samples, g_features, max_perms, seed, tol_rel, n_threads, -1,
        out_diff_obs, out_t_obs, out_p_exact, out_p_mid,
        out_b_strict, out_b_tie, out_n_total, out_is_exact
    );
}

int quickmaffs_spa_signflip_f64(
    const double* scores_soa,
    size_t p_donors,
    size_t g_features,
    double tol,
    size_t max_iter,
    double boundary_tol,
    size_t n_threads,
    double* out_t_obs,
    double* out_p_spa,
    double* out_zeta_hat,
    double* out_w,
    double* out_u,
    uint8_t* out_saturated,
    uint8_t* out_converged
) {
    if (!out_p_spa || (g_features > 0 && !scores_soa)) return -1;
    if (p_donors == 0 || p_donors > (static_cast<size_t>(1) << 30) ||
        g_features >= (static_cast<size_t>(1) << 50) ||
        !std::isfinite(tol) || !std::isfinite(boundary_tol)) {
        return -2;
    }
    if (g_features == 0) return 0;

    try {

    const double eff_tol = (tol <= 0.0) ? 1e-13 : tol;
    const size_t eff_max_iter = (max_iter == 0) ? 100u : max_iter;
    const double eff_bdry = (boundary_tol <= 0.0) ? 1e-11 : boundary_tol;
    [[maybe_unused]] const int eff_threads = resolve_threads(n_threads);
    const int eff_isa = detect_runtime_isa();

#if QUICKMAFFS_EXACT_HAS_AVX512
    if (eff_isa == 2) {
        const size_t n_tiles = (g_features + 7u) / 8u;
#ifdef _OPENMP
        #pragma omp parallel num_threads(eff_threads) if (n_tiles >= 4)
#endif
        {
            // 64-byte aligned thread-local buffers for 8-wide AVX-512 SPA tiles
            std::vector<double> raw_buf(p_donors * 16u + 16u, 0.0);
            uintptr_t addr = reinterpret_cast<uintptr_t>(raw_buf.data());
            uintptr_t aligned_addr = (addr + 63u) & ~static_cast<uintptr_t>(63u);
            double* X_buf = reinterpret_cast<double*>(aligned_addr);
            double* X2_buf = X_buf + p_donors * 8u;

#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t tile = 0; tile < n_tiles; ++tile) {
                const size_t g0 = tile * 8u;
                const size_t width = std::min<size_t>(8u, g_features - g0);
                spa_solve_tile8_avx512(
                    scores_soa, p_donors, g_features, g0, width,
                    eff_tol, eff_max_iter, eff_bdry, X_buf, X2_buf,
                    out_t_obs, out_p_spa, out_zeta_hat, out_w, out_u, out_saturated, out_converged
                );
            }
        }
        return 0;
    }
#else
    (void)eff_isa;
#endif

    constexpr size_t SPA_TILE = 32u;
    const size_t n_tiles = (g_features + SPA_TILE - 1u) / SPA_TILE;

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads) if (n_tiles >= 4)
#endif
    {
        std::vector<double> tile_cols(SPA_TILE * p_donors, 0.0);
        std::vector<double> x_buf(p_donors, 0.0);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t tile = 0; tile < n_tiles; ++tile) {
            const size_t g0 = tile * SPA_TILE;
            const size_t width = std::min<size_t>(SPA_TILE, g_features - g0);

            for (size_t d = 0; d < p_donors; ++d) {
                const double* src = scores_soa + d * g_features + g0;
                for (size_t l = 0; l < width; ++l) {
                    tile_cols[l * p_donors + d] = src[l];
                }
            }

            for (size_t l = 0; l < width; ++l) {
                const size_t g = g0 + l;
                double t_obs = 0.0, p_spa = 1.0, z_hat = 0.0, w = 0.0, u = 0.0;
                uint8_t sat = 0, conv = 0;
                spa_solve_one(
                    tile_cols.data() + l * p_donors, p_donors,
                    eff_tol, eff_max_iter, eff_bdry, x_buf.data(),
                    t_obs, p_spa, z_hat, w, u, sat, conv
                );
                if (out_t_obs) out_t_obs[g] = t_obs;
                out_p_spa[g] = p_spa;
                if (out_zeta_hat) out_zeta_hat[g] = z_hat;
                if (out_w) out_w[g] = w;
                if (out_u) out_u[g] = u;
                if (out_saturated) out_saturated[g] = sat;
                if (out_converged) out_converged[g] = conv;
            }
        }
    }

    return 0;
    } catch (...) {
        return -3;
    }
}

int quickmaffs_gh16_mnar_eval_f64(
    const double* mu,
    const double* sigma,
    const double* alpha_s,
    const double* beta_s,
    size_t n_obs,
    int link,
    int scalar_det,
    size_t n_threads,
    double* out_loglik,
    double* out_d_mu,
    double* out_d_log_sigma
) {
    if (!out_loglik || (n_obs > 0 && (!mu || !sigma || !alpha_s || !beta_s))) return -1;
    if (link != 0 && link != 1) return -2;
    if (n_obs == 0) return 0;

    [[maybe_unused]] const int eff_threads = resolve_threads(n_threads);
    const double qnan = std::numeric_limits<double>::quiet_NaN();

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(eff_threads) if (n_obs >= 256)
#endif
    for (size_t i = 0; i < n_obs; ++i) {
        const double m_i = mu[i];
        const double s_i = sigma[i];
        const double a_i = scalar_det ? alpha_s[0] : alpha_s[i];
        const double b_i = scalar_det ? beta_s[0] : beta_s[i];

        if (!std::isfinite(m_i) || !std::isfinite(s_i) || !std::isfinite(a_i) || !std::isfinite(b_i)
            || s_i < 0.0) {
            out_loglik[i] = qnan;
            if (out_d_mu) out_d_mu[i] = qnan;
            if (out_d_log_sigma) out_d_log_sigma[i] = qnan;
            continue;
        }

        if (s_i == 0.0 || b_i == 0.0) {
            const double z0 = (b_i == 0.0) ? a_i : (a_i + b_i * m_i);
            double lm = 0.0, dlm = 0.0;
            det_miss_log_and_deriv(z0, link, lm, dlm);
            out_loglik[i] = lm;
            if (out_d_mu) out_d_mu[i] = (b_i == 0.0) ? 0.0 : (dlm * b_i);
            if (out_d_log_sigma) out_d_log_sigma[i] = 0.0;
            continue;
        }

        // Centered affine evaluation z_k = (alpha + beta * mu) + (beta * sqrt(2) * sigma) * x_k
        // avoids losing sigma * x_k when |mu| >> sigma (e.g. mu=1e16, alpha=-1e16, sigma=0.1).
        const double z0 = a_i + b_i * m_i;
        const double s2 = SQRT_2 * s_i;
        const double slope = b_i * s2;
        double ell[16];
        double dlog_dz[16];
        double max_ell = -std::numeric_limits<double>::infinity();

        for (int k = 0; k < 16; ++k) {
            const double z_k = z0 + slope * GH16_X[k];
            double lm = 0.0, dlm = 0.0;
            det_miss_log_and_deriv(z_k, link, lm, dlm);
            const double ek = GH16_LOG_W[k] + lm;
            ell[k] = ek;
            dlog_dz[k] = dlm;
            if (ek > max_ell) max_ell = ek;
        }

        if (!std::isfinite(max_ell)) {
            out_loglik[i] = max_ell;  // -inf when all nodes underflow below float64 log range
            const int k_dom = (slope >= 0.0) ? 0 : 15;
            if (out_d_mu) out_d_mu[i] = dlog_dz[k_dom] * b_i;
            if (out_d_log_sigma) out_d_log_sigma[i] = dlog_dz[k_dom] * slope * GH16_X[k_dom];
            continue;
        }

        double sum_exp = 0.0;
        double w_post[16];
        for (int k = 0; k < 16; ++k) {
            const double ek = std::exp(ell[k] - max_ell);
            w_post[k] = ek;
            sum_exp += ek;
        }

        out_loglik[i] = max_ell + std::log(sum_exp);
        if (out_d_mu || out_d_log_sigma) {
            const double inv_sum = 1.0 / sum_exp;
            double grad_mu = 0.0;
            double grad_log_sig = 0.0;
            for (int k = 0; k < 16; ++k) {
                const double pi_k = w_post[k] * inv_sum;
                grad_mu += pi_k * dlog_dz[k] * b_i;
                grad_log_sig += pi_k * dlog_dz[k] * slope * GH16_X[k];
            }
            if (out_d_mu) out_d_mu[i] = grad_mu;
            if (out_d_log_sigma) out_d_log_sigma[i] = grad_log_sig;
        }
    }

    return 0;
}

int quickmaffs_gh_mnar_newton_f64(
    const double* y_mat,
    const double* sigma_mat,
    const uint8_t* disc_mask,
    const double* q_null,
    const double* v_c,
    const double* alpha_s,
    const double* beta_s,
    const double* pi0_s,
    const double* c_huber_eff,
    size_t g_count,
    size_t n_runs,
    size_t r_null,
    double tau_beta,
    int link,
    int null_only,
    int max_iter,
    double tol,
    size_t n_threads,
    double* out_delta_hat,
    double* out_f_lrt,
    double* out_ll_null,
    double* out_ll_full,
    double* out_null_scores,
    uint8_t* out_ok
) {
    if (g_count == 0) return 0;
    if (!y_mat || !sigma_mat || !alpha_s || !beta_s || !pi0_s || !out_null_scores) return -1;
    if (null_only == 0 && (!v_c || !c_huber_eff || !out_delta_hat || !out_f_lrt || !out_ll_null || !out_ll_full || !out_ok)) return -1;
    if (r_null > 0 && !q_null) return -1;
    if (n_runs < 1 || (link != 0 && link != 1) || max_iter < 1 || !std::isfinite(tol) || tol <= 0.0) return -2;
    if (null_only == 0 && (!std::isfinite(tau_beta) || tau_beta <= 0.0)) return -2;

    try {
    [[maybe_unused]] const int eff_threads = resolve_threads(n_threads);
    const int isa_lvl = detect_runtime_isa();
    const double inv_t2 = (null_only == 0) ? (1.0 / (tau_beta * tau_beta)) : 0.0;
    const double reg_eps = (null_only == 0) ? 1e-6 : 1e-8;

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads) if (g_count >= 16 && eff_threads > 1)
#endif
    {
        GhNewtonScratch sc;
        sc.obs.resize(n_runs);
        sc.miss.resize(n_runs);
        sc.active_run.resize(n_runs);
        sc.obs_a.resize(n_runs);
        sc.miss_a.resize(n_runs);
        sc.mu.resize(n_runs);
        sc.g_mu.resize(n_runs);
        sc.w_mu.resize(n_runs);
        sc.gm_try.resize(n_runs);
        sc.gm_null.resize(n_runs);
        sc.sig_o.resize(n_runs);
        sc.inv_so.resize(n_runs);
        sc.inv_so2.resize(n_runs);
        sc.qn_act.resize(n_runs * std::max<size_t>(r_null, 1));
        sc.x_full.resize(n_runs * (r_null + 1));

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 8)
#endif
        for (size_t g = 0; g < g_count; ++g) {
            const double* y_row = y_mat + g * n_runs;
            const double* sig_row = sigma_mat + g * n_runs;
            const uint8_t* disc_row = disc_mask ? (disc_mask + g * n_runs) : nullptr;
            double* out_ns = out_null_scores + g * n_runs;
            std::fill_n(out_ns, n_runs, 0.0);

            if (null_only == 0) {
                out_delta_hat[g] = 0.0;
                out_f_lrt[g] = 0.0;
                out_ll_null[g] = 0.0;
                out_ll_full[g] = 0.0;
                out_ok[g] = 0;
            }

            size_t n_obs_raw = 0;
            for (size_t s = 0; s < n_runs; ++s) {
                const bool disc = (disc_row != nullptr && disc_row[s] != 0);
                const bool fin = std::isfinite(y_row[s]);
                const bool is_o = fin && !disc;
                const bool is_m = (!fin) && !disc;
                sc.obs[s] = is_o ? 1 : 0;
                sc.miss[s] = is_m ? 1 : 0;
                if (is_o) ++n_obs_raw;
            }
            if ((null_only == 0 && n_obs_raw < 2) || (null_only != 0 && n_obs_raw < 1)) continue;

            // Prune unsupported nuisance directions from Q_null[obs, :]
            size_t r0 = r_null;
            std::fill(sc.active_run.begin(), sc.active_run.end(), 1);
            if (r_null == 1) {
                double norm2 = 0.0;
                for (size_t s = 0; s < n_runs; ++s) {
                    if (sc.obs[s]) {
                        const double qv = q_null[s];
                        norm2 += qv * qv;
                    }
                }
                const double s0 = std::sqrt(norm2);
                if (s0 > 1e-10) {
                    for (size_t s = 0; s < n_runs; ++s) sc.qn_act[s] = q_null[s];
                    r0 = 1;
                } else {
                    r0 = 0;
                    for (size_t s = 0; s < n_runs; ++s) {
                        const double qv = q_null[s];
                        sc.active_run[s] = (qv * qv < 1e-8) ? 1 : 0;
                    }
                }
            } else if (r_null > 1) {
                sc.gram.assign(r_null * r_null, 0.0);
                for (size_t s = 0; s < n_runs; ++s) {
                    if (!sc.obs[s]) continue;
                    const double* qs = q_null + s * r_null;
                    for (size_t a = 0; a < r_null; ++a) {
                        for (size_t b = a; b < r_null; ++b) {
                            sc.gram[a * r_null + b] += qs[a] * qs[b];
                        }
                    }
                }
                for (size_t a = 0; a < r_null; ++a) {
                    for (size_t b = 0; b < a; ++b) sc.gram[a * r_null + b] = sc.gram[b * r_null + a];
                }
                gh_sym_eigh_desc(sc.gram.data(), r_null, sc.e_work, sc.e_vals, sc.e_vecs);
                // Compute un-squared singular values ||Q_obs * u_k||_2 directly to avoid sqrt(roundoff) rank inflation
                std::vector<double> true_sv(r_null, 0.0);
                double s_max = 0.0;
                for (size_t k = 0; k < r_null; ++k) {
                    double ss = 0.0;
                    for (size_t s = 0; s < n_runs; ++s) {
                        if (!sc.obs[s]) continue;
                        const double* qs = q_null + s * r_null;
                        double d = 0.0;
                        for (size_t a = 0; a < r_null; ++a) d += qs[a] * sc.e_vecs[a * r_null + k];
                        ss += d * d;
                    }
                    true_sv[k] = std::sqrt(ss);
                    s_max = std::max(s_max, true_sv[k]);
                }
                const double cut_s = 1e-10 * std::max(s_max, 1.0);
                std::vector<size_t> keep_cols;
                std::vector<size_t> drop_cols;
                keep_cols.reserve(r_null);
                drop_cols.reserve(r_null);
                for (size_t k = 0; k < r_null; ++k) {
                    if (true_sv[k] > cut_s) keep_cols.push_back(k);
                    else drop_cols.push_back(k);
                }
                const size_t n_keep = keep_cols.size();
                if (n_keep == r_null) {
                    std::copy_n(q_null, n_runs * r_null, sc.qn_act.data());
                    r0 = r_null;
                } else {
                    r0 = n_keep;
                    for (size_t s = 0; s < n_runs; ++s) {
                        const double* qs = q_null + s * r_null;
                        double drop_proj = 0.0;
                        for (size_t idx_d : drop_cols) {
                            double d = 0.0;
                            for (size_t a = 0; a < r_null; ++a) d += qs[a] * sc.e_vecs[a * r_null + idx_d];
                            drop_proj += d * d;
                        }
                        sc.active_run[s] = (drop_proj < 1e-8) ? 1 : 0;
                        for (size_t j_k = 0; j_k < n_keep; ++j_k) {
                            const size_t k = keep_cols[j_k];
                            double d = 0.0;
                            for (size_t a = 0; a < r_null; ++a) d += qs[a] * sc.e_vecs[a * r_null + k];
                            sc.qn_act[s * r0 + j_k] = d;
                        }
                    }
                }
            }

            size_t n_obs_a = 0;
            size_t n_miss_a = 0;
            for (size_t s = 0; s < n_runs; ++s) {
                sc.obs_a[s] = (sc.obs[s] && sc.active_run[s]) ? 1 : 0;
                sc.miss_a[s] = (sc.miss[s] && sc.active_run[s]) ? 1 : 0;
                if (sc.obs_a[s]) ++n_obs_a;
                if (sc.miss_a[s]) ++n_miss_a;
            }
            if ((null_only == 0 && n_obs_a < 2) || (null_only != 0 && n_obs_a < 1)) continue;

            if (null_only == 0) {
                double max_vc = 0.0;
                for (size_t s = 0; s < n_runs; ++s) {
                    if (sc.active_run[s]) max_vc = std::max(max_vc, std::abs(v_c[s]));
                }
                if (max_vc <= 1e-12) continue;
            }

            const size_t dim_full = r0 + 1;
            if (null_only == 0) {
                for (size_t s = 0; s < n_runs; ++s) {
                    for (size_t k = 0; k < r0; ++k) sc.x_full[s * dim_full + k] = sc.qn_act[s * r0 + k];
                    sc.x_full[s * dim_full + r0] = v_c[s];
                }
            }

            bool bad_sig = false;
            for (size_t s = 0; s < n_runs; ++s) {
                if (sc.obs_a[s] || sc.miss_a[s]) {
                    if (!std::isfinite(sig_row[s]) || sig_row[s] <= 0.0) {
                        bad_sig = true;
                        break;
                    }
                }
                const double sg = (std::isfinite(sig_row[s]) && sig_row[s] > 0.0) ? std::max(sig_row[s], 1e-4) : 1.0;
                sc.sig_o[s] = sg;
                sc.inv_so[s] = 1.0 / sg;
                sc.inv_so2[s] = sc.inv_so[s] * sc.inv_so[s];
            }
            if (bad_sig) continue;

            const double c_h = (null_only == 0) ? c_huber_eff[g] : std::numeric_limits<double>::infinity();
            if (std::isnan(c_h) || c_h <= 0.0) continue;
            const bool use_huber = std::isfinite(c_h);
            const double k2 = use_huber ? gh_huber_kappa2(c_h) : 1.0;
            const double inv_k2 = 1.0 / k2;

            // Precision-weighted WLS init for H0: exact under unequal sigma_runs
            sc.g0_ols.assign(r0, 0.0);
            if (r0 > 0) {
                sc.a_sub.resize(n_obs_a * r0);
                sc.y_sub.resize(n_obs_a);
                size_t pos = 0;
                for (size_t s = 0; s < n_runs; ++s) {
                    if (!sc.obs_a[s]) continue;
                    const double w_s = sc.inv_so[s];
                    for (size_t k = 0; k < r0; ++k) sc.a_sub[pos * r0 + k] = sc.qn_act[s * r0 + k] * w_s;
                    sc.y_sub[pos] = y_row[s] * w_s;
                    ++pos;
                }
                gh_ols_lstsq(sc.a_sub.data(), sc.y_sub.data(), n_obs_a, r0, sc.gram, sc.rhs, sc.e_work, sc.e_vals, sc.e_vecs, sc.g0_ols.data());
            }

            // Fast path for null_only when no missing runs!
            if (null_only != 0 && n_miss_a == 0) {
                for (size_t s = 0; s < n_runs; ++s) {
                    if (!sc.obs_a[s]) continue;
                    double m_s = 0.0;
                    for (size_t k = 0; k < r0; ++k) m_s += sc.qn_act[s * r0 + k] * sc.g0_ols[k];
                    out_ns[s] = (y_row[s] - m_s) * sc.inv_so2[s];
                }
                continue;
            }

            auto eval_obj = [&](
                const double* par,
                bool fixed_delta,
                double& out_ll,
                std::vector<double>& grad_out,
                std::vector<double>& H_out,
                std::vector<double>& gmu_out
            ) {
                const size_t dim = fixed_delta ? r0 : dim_full;
                const double* X_cur = fixed_delta ? sc.qn_act.data() : sc.x_full.data();
                const double delta = fixed_delta ? 0.0 : par[r0];

                gmu_out.assign(n_runs, 0.0);
                for (size_t s = 0; s < n_runs; ++s) {
                    double m_s = 0.0;
                    for (size_t k = 0; k < dim; ++k) m_s += X_cur[s * dim + k] * par[k];
                    sc.mu[s] = m_s;
                    sc.w_mu[s] = 0.0;
                }

                double ll = -0.5 * inv_t2 * delta * delta;
                for (size_t s = 0; s < n_runs; ++s) {
                    if (sc.obs_a[s]) {
                        const double u_s = (y_row[s] - sc.mu[s]) * sc.inv_so[s];
                        if (use_huber) {
                            const double au = std::abs(u_s);
                            const double rho = (au <= c_h) ? (0.5 * u_s * u_s) : (c_h * (au - 0.5 * c_h));
                            const double psi = std::clamp(u_s, -c_h, c_h);
                            const double wh = (au <= c_h) ? 1.0 : (c_h / std::max(au, 1e-12));
                            ll -= rho * inv_k2;
                            gmu_out[s] = (psi * sc.inv_so[s]) * inv_k2;
                            sc.w_mu[s] = (wh * sc.inv_so2[s]) * inv_k2;
                        } else {
                            ll -= 0.5 * u_s * u_s;
                            gmu_out[s] = u_s * sc.inv_so[s];
                            sc.w_mu[s] = sc.inv_so2[s];
                        }
                    } else if (sc.miss_a[s]) {
                        double lm = 0.0, dm = 0.0;
                        gh_eval_mnar_mix_one(sc.mu[s], sc.sig_o[s], alpha_s[s], beta_s[s], pi0_s[s], link, isa_lvl, lm, dm);
                        ll += lm;
                        gmu_out[s] = dm;
                        if (dim > 0) {
                            constexpr double eps_c = 1e-4;
                            double lm_p = 0.0, dm_p = 0.0;
                            gh_eval_mnar_mix_one(sc.mu[s] + eps_c, sc.sig_o[s], alpha_s[s], beta_s[s], pi0_s[s], link, isa_lvl, lm_p, dm_p);
                            sc.w_mu[s] = std::max(-(dm_p - dm) / eps_c, 0.0) + 1e-4;
                        }
                    }
                }

                grad_out.assign(dim, 0.0);
                H_out.assign(dim * dim, 0.0);
                if (dim > 0) {
                    for (size_t s = 0; s < n_runs; ++s) {
                        const double gs = gmu_out[s];
                        const double ws = sc.w_mu[s];
                        const double* xs = X_cur + s * dim;
                        for (size_t a = 0; a < dim; ++a) {
                            grad_out[a] += xs[a] * gs;
                            const double wxa = ws * xs[a];
                            for (size_t b = a; b < dim; ++b) H_out[a * dim + b] += wxa * xs[b];
                        }
                    }
                    for (size_t a = 0; a < dim; ++a) {
                        for (size_t b = 0; b < a; ++b) H_out[a * dim + b] = H_out[b * dim + a];
                    }
                    if (!fixed_delta) {
                        grad_out[r0] -= delta * inv_t2;
                        H_out[r0 * dim + r0] += inv_t2;
                    }
                }
                out_ll = ll;
            };

            auto solve_nr = [&](
                const std::vector<double>& par0,
                bool fixed_delta,
                std::vector<double>& par_out,
                double& ll_out,
                std::vector<double>& gm_out
            ) -> bool {
                const size_t dim = par0.size();
                par_out = par0;
                if (dim == 0) {
                    eval_obj(nullptr, fixed_delta, ll_out, sc.grad, sc.H, gm_out);
                    return std::isfinite(ll_out);
                }
                eval_obj(par_out.data(), fixed_delta, ll_out, sc.grad, sc.H, gm_out);
                if (!std::isfinite(ll_out)) return false;
                sc.H_reg.resize(dim * dim);
                sc.step.resize(dim);
                sc.par_try.resize(dim);
                bool conv = false;
                for (int it = 0; it < max_iter; ++it) {
                    double max_grad = 0.0;
                    for (size_t a = 0; a < dim; ++a) max_grad = std::max(max_grad, std::abs(sc.grad[a]));
                    if (!std::isfinite(max_grad)) break;
                    if (max_grad <= tol) {
                        conv = true;
                        break;
                    }
                    for (size_t a = 0; a < dim; ++a) {
                        for (size_t b = 0; b < dim; ++b) {
                            sc.H_reg[a * dim + b] = 0.5 * (sc.H[a * dim + b] + sc.H[b * dim + a]);
                        }
                        sc.H_reg[a * dim + a] += reg_eps;
                    }
                    if (!gh_solve_spd(sc.H_reg.data(), sc.grad.data(), dim, sc.L, sc.y_tmp, sc.e_work, sc.e_vals, sc.e_vecs, sc.step.data())) {
                        break;
                    }
                    double mx = 0.0;
                    double dir_deriv = 0.0;
                    for (size_t a = 0; a < dim; ++a) {
                        mx = std::max(mx, std::abs(sc.step[a]));
                        dir_deriv += sc.grad[a] * sc.step[a];
                    }
                    if (!std::isfinite(mx)) break;
                    const double mx_unclamped = mx;
                    if (mx_unclamped < tol) {
                        conv = true;
                        break;
                    }
                    if (mx > 2.5) {
                        const double sc_f = 2.5 / mx;
                        for (size_t a = 0; a < dim; ++a) sc.step[a] *= sc_f;
                        mx = 2.5;
                    }
                    double al = 1.0;
                    bool moved = false;
                    const double ll_tol = 1e-12 * std::max(1.0, std::abs(ll_out));
                    while (al >= 1e-8) {
                        for (size_t a = 0; a < dim; ++a) sc.par_try[a] = par_out[a] + al * sc.step[a];
                        double ll_try = -std::numeric_limits<double>::infinity();
                        eval_obj(sc.par_try.data(), fixed_delta, ll_try, sc.g_try, sc.H_try, sc.gm_try);
                        if (std::isfinite(ll_try) && ll_try >= ll_out - ll_tol) {
                            par_out.swap(sc.par_try);
                            ll_out = ll_try;
                            sc.grad.swap(sc.g_try);
                            sc.H.swap(sc.H_try);
                            gm_out.swap(sc.gm_try);
                            moved = true;
                            break;
                        }
                        al *= 0.5;
                    }
                    if (!moved) {
                        double max_h_diag = 1.0;
                        for (size_t a = 0; a < dim; ++a) max_h_diag = std::max(max_h_diag, std::abs(sc.H[a * dim + a]));
                        if (max_grad <= 1e-6 * max_h_diag || dir_deriv <= 1e-12 * max_h_diag || mx_unclamped <= std::max(tol, 1e-7)) {
                            conv = true;
                        }
                        break;
                    }
                    if (al * mx < tol) {
                        double mg_new = 0.0;
                        double max_h_new = 1.0;
                        for (size_t a = 0; a < dim; ++a) {
                            mg_new = std::max(mg_new, std::abs(sc.grad[a]));
                            max_h_new = std::max(max_h_new, std::abs(sc.H[a * dim + a]));
                        }
                        if (mg_new <= 1e-5 * max_h_new || mx_unclamped < 10.0 * tol) {
                            conv = true;
                            break;
                        }
                    }
                }
                if (!conv && std::isfinite(ll_out)) {
                    double mg_fin = 0.0;
                    double max_h_fin = 1.0;
                    for (size_t a = 0; a < dim; ++a) {
                        mg_fin = std::max(mg_fin, std::abs(sc.grad[a]));
                        max_h_fin = std::max(max_h_fin, std::abs(sc.H[a * dim + a]));
                    }
                    if (std::isfinite(mg_fin) && mg_fin <= 1e-6 * max_h_fin) {
                        conv = true;
                    }
                }
                return conv;
            };

            // Solve H0 with multi-start optimization when missing runs exist so H0 never
            // gets trapped on an inferior MCAR plateau and inflates LRT.
            double ll_null = -std::numeric_limits<double>::infinity();
            bool conv_null = false;
            sc.g0_hat = sc.g0_ols;
            std::vector<double> g0_try_out, gm_try_out;

            auto try_h0_start = [&](const std::vector<double>& st0) {
                double ll0_c = -std::numeric_limits<double>::infinity();
                const bool ok0 = solve_nr(st0, true, g0_try_out, ll0_c, gm_try_out);
                if (!std::isfinite(ll0_c)) return;
                const double tie_tol = 1e-12 * std::max(1.0, std::abs(std::isfinite(ll_null) ? ll_null : ll0_c));
                if (!std::isfinite(ll_null) || ll0_c > ll_null + tie_tol || (std::abs(ll0_c - ll_null) <= tie_tol && ok0 && !conv_null)) {
                    ll_null = ll0_c;
                    conv_null = ok0;
                    sc.g0_hat = g0_try_out;
                    sc.gm_null = gm_try_out;
                }
            };

            // Start 0: observed-data WLS
            try_h0_start(sc.g0_ols);

            double y_lod_med = 0.0;
            double sig_med_m = 0.0;
            if (n_miss_a > 0) {
                sc.lod_buf.clear();
                sc.sig_buf.clear();
                double y_lod_min = std::numeric_limits<double>::infinity();
                double y_lod_max = -std::numeric_limits<double>::infinity();
                for (size_t s = 0; s < n_runs; ++s) {
                    if (!sc.miss_a[s]) continue;
                    const double lv = -alpha_s[s] / std::max(beta_s[s], 1e-6);
                    sc.lod_buf.push_back(lv);
                    sc.sig_buf.push_back(sc.sig_o[s]);
                    if (lv < y_lod_min) y_lod_min = lv;
                    if (lv > y_lod_max) y_lod_max = lv;
                }
                y_lod_med = gh_median_vec(sc.lod_buf);
                sig_med_m = gh_median_vec(sc.sig_buf);

                if (r0 > 0) {
                    double y_obs_min = std::numeric_limits<double>::infinity();
                    double y_obs_sum = 0.0;
                    for (size_t s = 0; s < n_runs; ++s) {
                        if (!sc.obs_a[s]) continue;
                        if (y_row[s] < y_obs_min) y_obs_min = y_row[s];
                        y_obs_sum += y_row[s];
                    }
                    const double y_obs_mean = y_obs_sum / static_cast<double>(n_obs_a);
                    const size_t n_act = n_obs_a + n_miss_a;

                    auto project_h0_target = [&](bool hybrid, double c_val, std::vector<double>& out_g0) -> bool {
                        sc.a_sub.resize(n_act * r0);
                        sc.y_sub.resize(n_act);
                        size_t pos = 0;
                        for (size_t s = 0; s < n_runs; ++s) {
                            if (!sc.obs_a[s] && !sc.miss_a[s]) continue;
                            std::copy_n(sc.qn_act.data() + s * r0, r0, sc.a_sub.data() + pos * r0);
                            sc.y_sub[pos] = (hybrid && sc.obs_a[s]) ? y_row[s] : c_val;
                            ++pos;
                        }
                        out_g0.resize(r0);
                        gh_ols_lstsq(sc.a_sub.data(), sc.y_sub.data(), n_act, r0, sc.gram, sc.rhs, sc.e_work, sc.e_vals, sc.e_vecs, out_g0.data());
                        for (size_t k = 0; k < r0; ++k) if (!std::isfinite(out_g0[k])) return false;
                        return true;
                    };

                    std::vector<double> g0_cand;
                    // Start 1: detection transition midpoint median(-alpha/beta)
                    if (project_h0_target(false, y_lod_med, g0_cand)) try_h0_start(g0_cand);
                    // Start 2: midpoint between observed mean and LOD
                    if (project_h0_target(false, 0.5 * (y_obs_mean + y_lod_med), g0_cand)) try_h0_start(g0_cand);
                    // Start 3: low-abundance left tail min(obs, lod) - 2*sigma
                    if (project_h0_target(false, std::min(y_obs_min, y_lod_min) - 2.0 * sig_med_m, g0_cand)) try_h0_start(g0_cand);
                    // Start 4: hybrid pseudo-data (obs = y_row, miss = y_lod_med - 2*sigma)
                    if (project_h0_target(true, y_lod_med - 2.0 * sig_med_m, g0_cand)) try_h0_start(g0_cand);
                    // Start 5/6: extreme heterogeneous LODs if distinct
                    if (y_lod_min < y_lod_med - 0.5 * sig_med_m) {
                        if (project_h0_target(false, y_lod_min, g0_cand)) try_h0_start(g0_cand);
                    }
                    if (y_lod_max > y_lod_med + 0.5 * sig_med_m) {
                        if (project_h0_target(false, y_lod_max, g0_cand)) try_h0_start(g0_cand);
                    }
                }
            }

            if (std::isfinite(ll_null) && sc.gm_null.size() == n_runs) {
                std::copy_n(sc.gm_null.data(), n_runs, out_ns);
            }

            if (null_only != 0) continue;
            if (!std::isfinite(ll_null) || sc.g0_hat.size() != r0) continue;

            // Multi-start H1 guaranteeing ll_full >= ll_null
            double best_ll = -std::numeric_limits<double>::infinity();
            bool conv_full = false;
            sc.best_par.resize(dim_full);
            for (size_t k = 0; k < r0; ++k) sc.best_par[k] = sc.g0_hat[k];
            sc.best_par[r0] = 0.0;

            auto try_start = [&](const std::vector<double>& st) {
                double ll_f = -std::numeric_limits<double>::infinity();
                const bool ok_f = solve_nr(st, false, sc.par_cur, ll_f, sc.g_mu);
                if (!std::isfinite(ll_f)) return;
                const double tie_tol = 1e-12 * std::max(1.0, std::abs(std::isfinite(best_ll) ? best_ll : ll_f));
                if (!std::isfinite(best_ll) || ll_f > best_ll + tie_tol || (std::abs(ll_f - best_ll) <= tie_tol && ok_f && !conv_full)) {
                    best_ll = ll_f;
                    conv_full = ok_f;
                    sc.best_par = sc.par_cur;
                }
            };

            // Start 0: [g0_hat, 0.0]
            try_start(sc.best_par);

            // Start 0b: [g0_ols, 0.0] if distinct from g0_hat
            if (r0 > 0 && n_miss_a > 0) {
                double d_g0 = 0.0;
                for (size_t k = 0; k < r0; ++k) d_g0 = std::max(d_g0, std::abs(sc.g0_ols[k] - sc.g0_hat[k]));
                if (d_g0 > 1e-6) {
                    sc.st_buf.resize(dim_full);
                    for (size_t k = 0; k < r0; ++k) sc.st_buf[k] = sc.g0_ols[k];
                    sc.st_buf[r0] = 0.0;
                    try_start(sc.st_buf);
                }
            }

            bool has_pos_vc = false, has_neg_vc = false;
            double sum_vc_obs = 0.0;
            for (size_t s = 0; s < n_runs; ++s) {
                if (!sc.obs_a[s]) continue;
                if (v_c[s] > 1e-12) has_pos_vc = true;
                if (v_c[s] < -1e-12) has_neg_vc = true;
                sum_vc_obs += v_c[s];
            }

            if (has_pos_vc && has_neg_vc) {
                sc.a_sub.resize(n_obs_a * dim_full);
                sc.y_sub.resize(n_obs_a);
                size_t pos = 0;
                for (size_t s = 0; s < n_runs; ++s) {
                    if (!sc.obs_a[s]) continue;
                    std::copy_n(sc.x_full.data() + s * dim_full, dim_full, sc.a_sub.data() + pos * dim_full);
                    sc.y_sub[pos] = y_row[s];
                    ++pos;
                }
                sc.st_buf.resize(dim_full);
                gh_ols_lstsq(sc.a_sub.data(), sc.y_sub.data(), n_obs_a, dim_full, sc.gram, sc.rhs, sc.e_work, sc.e_vals, sc.e_vecs, sc.st_buf.data());
                bool fin_st = true;
                for (size_t k = 0; k < dim_full; ++k) if (!std::isfinite(sc.st_buf[k])) fin_st = false;
                if (fin_st) {
                    sc.st_buf[r0] = std::clamp(sc.st_buf[r0], -2.0 * tau_beta, 2.0 * tau_beta);
                    try_start(sc.st_buf);
                }
            } else {
                const double sgn = (sum_vc_obs >= 0.0) ? 1.0 : -1.0;
                sc.st_buf.resize(dim_full);
                for (size_t k = 0; k < r0; ++k) sc.st_buf[k] = sc.g0_hat[k];
                sc.st_buf[r0] = 2.0 * sgn;
                try_start(sc.st_buf);
            }

            if (n_miss_a > 0) {
                const double y_lod_t = y_lod_med - 2.0 * sig_med_m;
                const size_t n_act = n_obs_a + n_miss_a;
                sc.a_sub.resize(n_act * dim_full);
                sc.y_sub.resize(n_act);
                size_t pos = 0;
                for (size_t s = 0; s < n_runs; ++s) {
                    if (!sc.obs_a[s] && !sc.miss_a[s]) continue;
                    std::copy_n(sc.x_full.data() + s * dim_full, dim_full, sc.a_sub.data() + pos * dim_full);
                    sc.y_sub[pos] = sc.obs_a[s] ? y_row[s] : y_lod_t;
                    ++pos;
                }
                sc.st_buf.resize(dim_full);
                gh_ols_lstsq(sc.a_sub.data(), sc.y_sub.data(), n_act, dim_full, sc.gram, sc.rhs, sc.e_work, sc.e_vals, sc.e_vecs, sc.st_buf.data());
                bool fin_st = true;
                for (size_t k = 0; k < dim_full; ++k) if (!std::isfinite(sc.st_buf[k])) fin_st = false;
                if (fin_st) {
                    sc.st_buf[r0] = std::clamp(sc.st_buf[r0], -2.0 * tau_beta, 2.0 * tau_beta);
                    try_start(sc.st_buf);
                }
            }

            if (std::isfinite(best_ll) && std::isfinite(ll_null) && best_ll < ll_null) {
                best_ll = ll_null;
                for (size_t k = 0; k < r0; ++k) sc.best_par[k] = sc.g0_hat[k];
                sc.best_par[r0] = 0.0;
                conv_full = conv_null;
            }

            if (std::isfinite(best_ll) && std::isfinite(ll_null) && std::isfinite(sc.best_par[r0])) {
                out_delta_hat[g] = sc.best_par[r0];
                out_ll_null[g] = ll_null;
                out_ll_full[g] = best_ll;
                out_f_lrt[g] = std::max(2.0 * (best_ll - ll_null), 0.0);
                out_ok[g] = (conv_null && conv_full) ? 1 : 0;
            }
        }
    }

    return 0;
    } catch (...) {
        return -3;
    }
}

int quickmaffs_gh_mnar_null_fisher_f64(
    const double* y_mat,
    const double* sigma0,
    const double* alpha_s,
    const double* beta_s,
    const double* pi0_s,
    size_t g_count,
    size_t n_runs,
    int link,
    size_t n_threads,
    double* out_mu0,
    double* out_info0
) {
    if (g_count == 0) return 0;
    if (!y_mat || !sigma0 || !alpha_s || !beta_s || !pi0_s || !out_mu0 || !out_info0) return -1;
    if (n_runs < 1 || (link != 0 && link != 1)) return -2;

    try {
    [[maybe_unused]] const int eff_threads = resolve_threads(n_threads);
    const int isa_lvl = detect_runtime_isa();
    const double qnan = std::numeric_limits<double>::quiet_NaN();

    std::vector<double> y50_all(n_runs);
    double min_beta_all = std::numeric_limits<double>::infinity();
    for (size_t s = 0; s < n_runs; ++s) {
        y50_all[s] = -alpha_s[s] / std::max(beta_s[s], 1e-12);
        if (beta_s[s] < min_beta_all) min_beta_all = beta_s[s];
    }
    std::vector<double> y50_copy = y50_all;
    const double y50_med = gh_median_vec(y50_copy);
    const double min_beta_safe = std::max(min_beta_all, 0.1);

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 32) num_threads(eff_threads) if (g_count >= 64 && eff_threads > 1)
#endif
    for (size_t g = 0; g < g_count; ++g) {
        const double* y_row = y_mat + g * n_runs;
        const double sig0 = std::max(sigma0[g], 1e-2);
        const double inv_s2 = 1.0 / (sig0 * sig0);

        struct MissTerm {
            double y50;
            double alp;
            double bet;
            double pi0;
        };
        std::vector<double> y_obs_sorted;
        std::vector<MissTerm> miss_sorted;
        y_obs_sorted.reserve(n_runs);
        miss_sorted.reserve(n_runs);

        for (size_t s = 0; s < n_runs; ++s) {
            const double yv = y_row[s];
            if (std::isfinite(yv)) {
                y_obs_sorted.push_back(yv);
            } else {
                miss_sorted.push_back(MissTerm{y50_all[s], alpha_s[s], beta_s[s], pi0_s[s]});
            }
        }

        const size_t n_obs = y_obs_sorted.size();
        const size_t n_miss = miss_sorted.size();
        if (n_obs < 2 || !std::isfinite(sig0)) {
            out_mu0[g] = qnan;
            out_info0[g] = 0.0;
            continue;
        }

        // Canonical sorted ordering guarantees 0-ULP S_N run-permutation invariance
        std::sort(y_obs_sorted.begin(), y_obs_sorted.end());
        double sum_y = 0.0;
        for (double yv : y_obs_sorted) sum_y += yv;
        const double y_bar = sum_y / static_cast<double>(n_obs);
        const double y_min_o = y_obs_sorted.front();
        const double y_max_o = y_obs_sorted.back();

        if (n_miss == 0) {
            out_mu0[g] = y_bar;
            out_info0[g] = static_cast<double>(n_obs) * inv_s2;
            continue;
        }

        std::sort(miss_sorted.begin(), miss_sorted.end(), [](const MissTerm& a, const MissTerm& b) {
            if (a.y50 != b.y50) return a.y50 < b.y50;
            if (a.alp != b.alp) return a.alp < b.alp;
            if (a.bet != b.bet) return a.bet < b.bet;
            return a.pi0 < b.pi0;
        });

        const double y50_min_g = miss_sorted.front().y50;
        const double y50_max_g = miss_sorted.back().y50;
        double sum_beta_m = 0.0;
        for (const MissTerm& mt : miss_sorted) sum_beta_m += mt.bet;

        const double obs_prec = static_cast<double>(n_obs) * inv_s2;
        const double mu_lo = std::min(y_min_o, y50_min_g) - 6.0 * sig0 - 10.0 / min_beta_safe;
        const double mu_hi = std::max(y_max_o, y50_max_g) + 6.0 * sig0 + (sig0 * sig0 / static_cast<double>(n_obs)) * sum_beta_m;

        auto eval_1d = [&](double mu_v, double& ll_out, double& d1_out, double& neg_d2_out) {
            double rss = 0.0;
            for (double yv : y_obs_sorted) {
                const double diff = yv - mu_v;
                rss += diff * diff;
            }
            double ll = -0.5 * rss * inv_s2;
            double d1 = (y_bar - mu_v) * obs_prec;
            double nd2 = obs_prec;
            for (const MissTerm& mt : miss_sorted) {
                double lm = 0.0, dm = 0.0;
                gh_eval_mnar_mix_one(mu_v, sig0, mt.alp, mt.bet, mt.pi0, link, isa_lvl, lm, dm);
                ll += lm;
                d1 += dm;
                nd2 += gh_eval_mnar_curv_one(mu_v, sig0, mt.alp, mt.bet, mt.pi0, link, isa_lvl);
            }
            ll_out = ll;
            d1_out = d1;
            neg_d2_out = nd2;
        };

        // Build sorted S_N-invariant candidate grid bracketing ALL individual missing-run
        // detection transitions (-alpha_s / beta_s) and MCAR-vs-MNAR switch points.
        const double mid_anc = 0.5 * (y_bar + y50_med);
        const double span_lo = std::min(y_min_o, y50_min_g);
        const double span_hi = std::max(y_max_o, y50_max_g);
        std::vector<double> grid;
        grid.reserve(128);
        grid.push_back(mu_lo);
        grid.push_back(mu_hi);
        grid.push_back(y_bar);
        grid.push_back(y_min_o);
        grid.push_back(y_max_o);
        grid.push_back(y50_med);
        grid.push_back(mid_anc);
        const double g_lo = std::max(mu_lo, span_lo - 2.0 * sig0);
        const double g_hi = std::min(mu_hi, span_hi + 2.0 * sig0);
        for (int k = 0; k <= 24; ++k) {
            grid.push_back(g_lo + (static_cast<double>(k) / 24.0) * (g_hi - g_lo));
        }

        // Deduplicated missing-run transitions (cap at 64 evenly spaced quantile entries for huge N)
        std::vector<MissTerm> uniq_tr;
        uniq_tr.reserve(n_miss);
        for (const MissTerm& mt : miss_sorted) {
            if (uniq_tr.empty()) {
                uniq_tr.push_back(mt);
            } else {
                const MissTerm& prev = uniq_tr.back();
                const double tol_y = 1e-9 * std::max(1.0, std::abs(mt.y50));
                if (std::abs(mt.y50 - prev.y50) > tol_y ||
                    std::abs(mt.bet - prev.bet) > 1e-9 * std::max(1.0, std::abs(mt.bet)) ||
                    std::abs(mt.pi0 - prev.pi0) > 1e-9) {
                    uniq_tr.push_back(mt);
                }
            }
        }
        const size_t n_ut = uniq_tr.size();
        const size_t max_tr = 64;
        const size_t n_pick = std::min(n_ut, max_tr);
        std::vector<double> uniq_y50;
        uniq_y50.reserve(n_pick);
        for (size_t i = 0; i < n_pick; ++i) {
            const size_t idx_u = (n_pick == n_ut) ? i : ((i * (n_ut - 1)) / (n_pick - 1));
            const MissTerm& mt = uniq_tr[idx_u];
            uniq_y50.push_back(mt.y50);
            const double bs = mt.bet * sig0;
            const double b_til = (link == 0) ? (mt.bet / std::sqrt(1.0 + bs * bs)) : mt.bet;
            const double sig_eff = 1.0 / std::max(b_til, 0.1);
            grid.push_back(mt.y50);
            grid.push_back(mt.y50 - sig_eff);
            grid.push_back(mt.y50 + sig_eff);
            if (mt.pi0 > 0.0 && mt.pi0 < 1.0) {
                const double delta_sw = (link == 0)
                    ? (std::sqrt(2.0 * std::log(1.0 / std::max(mt.pi0, 1e-12))) / std::max(b_til, 0.1))
                    : (std::log((1.0 - mt.pi0) / std::max(mt.pi0, 1e-12)) / std::max(mt.bet, 0.1));
                grid.push_back(mt.y50 + 0.5 * delta_sw);
                grid.push_back(mt.y50 + delta_sw);
                grid.push_back(mt.y50 + 1.5 * delta_sw);
            }
        }
        for (size_t i = 1; i < uniq_y50.size(); ++i) {
            grid.push_back(0.5 * (uniq_y50[i - 1] + uniq_y50[i]));
        }

        for (double& v : grid) v = std::clamp(v, mu_lo, mu_hi);
        std::sort(grid.begin(), grid.end());
        // Deduplicate relative to local scale (translation-invariant even when |mu| ~ 1e11)
        const double pt_tol = 1e-9 * std::max(sig0, std::max(1e-3, 1e-6 * (span_hi - span_lo)));
        std::vector<double> pts;
        pts.reserve(grid.size());
        for (double v : grid) {
            if (pts.empty() || (v - pts.back()) > pt_tol) {
                pts.push_back(v);
            }
        }

        const size_t n_pts = pts.size();
        std::vector<double> ll_pts(n_pts), d1_pts(n_pts), nd2_pts(n_pts);
        double best_mu = y_bar;
        double best_ll = -std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < n_pts; ++k) {
            eval_1d(pts[k], ll_pts[k], d1_pts[k], nd2_pts[k]);
            if (std::isfinite(ll_pts[k]) && ll_pts[k] > best_ll) {
                best_ll = ll_pts[k];
                best_mu = pts[k];
            }
        }

        // Solve EVERY positive-to-negative score crossing strictly inside its own bracket [pts[k], pts[k+1]]
        bool any_crossing = false;
        for (size_t k = 0; k + 1 < n_pts; ++k) {
            if (!(std::isfinite(d1_pts[k]) && std::isfinite(d1_pts[k + 1]))) continue;
            if (!(d1_pts[k] >= 0.0 && d1_pts[k + 1] <= 0.0)) continue;
            any_crossing = true;
            double lo_b = pts[k];
            double hi_b = pts[k + 1];
            double mu_c = (ll_pts[k] >= ll_pts[k + 1]) ? lo_b : hi_b;
            double ll_c = (ll_pts[k] >= ll_pts[k + 1]) ? ll_pts[k] : ll_pts[k + 1];
            double d1_c = (ll_pts[k] >= ll_pts[k + 1]) ? d1_pts[k] : d1_pts[k + 1];
            double nd2_c = (ll_pts[k] >= ll_pts[k + 1]) ? nd2_pts[k] : nd2_pts[k + 1];

            // Start from midpoint if boundary derivative is large, keeping strict sign bracket
            if (std::abs(d1_c) > 1e-12) {
                double mu_m = 0.5 * (lo_b + hi_b);
                double ll_m = 0.0, d1_m = 0.0, nd2_m = 0.0;
                eval_1d(mu_m, ll_m, d1_m, nd2_m);
                if (std::isfinite(d1_m)) {
                    if (d1_m > 0.0) lo_b = mu_m;
                    else hi_b = mu_m;
                    mu_c = mu_m; ll_c = ll_m; d1_c = d1_m; nd2_c = nd2_m;
                }
            }

            for (int it = 0; it < 45; ++it) {
                if (!std::isfinite(d1_c) || std::abs(d1_c) <= 1e-12) break;
                if (hi_b - lo_b <= std::max(1e-13 * std::max(sig0, 1.0), 8e-16 * std::abs(mu_c))) break;
                double mu_try = 0.5 * (lo_b + hi_b);
                if (nd2_c > 1e-12) {
                    const double step = std::clamp(d1_c / nd2_c, -(hi_b - lo_b), hi_b - lo_b);
                    const double mu_nr = mu_c + step;
                    if (mu_nr > lo_b && mu_nr < hi_b) mu_try = mu_nr;
                }
                double ll_t = 0.0, d1_t = 0.0, nd2_t = 0.0;
                eval_1d(mu_try, ll_t, d1_t, nd2_t);
                if (!std::isfinite(d1_t)) {
                    mu_try = 0.5 * (lo_b + hi_b);
                    eval_1d(mu_try, ll_t, d1_t, nd2_t);
                    if (!std::isfinite(d1_t)) break;
                }
                if (d1_t > 0.0) {
                    lo_b = mu_try;
                } else {
                    hi_b = mu_try;
                }
                mu_c = mu_try; ll_c = ll_t; d1_c = d1_t; nd2_c = nd2_t;
            }
            if (std::isfinite(ll_c) && ll_c > best_ll) {
                best_ll = ll_c;
                best_mu = mu_c;
            }
        }

        // Fallback safeguarded polish from best grid point if no explicit sign crossing occurred
        if (!any_crossing) {
            double lo_b = mu_lo, hi_b = mu_hi;
            double mu_c = best_mu, ll_c = best_ll, d1_c = 0.0, nd2_c = 0.0;
            eval_1d(mu_c, ll_c, d1_c, nd2_c);
            for (int it = 0; it < 35; ++it) {
                if (!std::isfinite(d1_c) || std::abs(d1_c) <= 1e-12) break;
                if (d1_c > 0.0 && mu_c > lo_b) lo_b = mu_c;
                if (d1_c < 0.0 && mu_c < hi_b) hi_b = mu_c;
                const double step_raw = (nd2_c > 1e-8) ? (d1_c / nd2_c) : (0.5 * ((d1_c > 0.0) ? (hi_b - mu_c) : (lo_b - mu_c)));
                double mu_try = mu_c + std::clamp(step_raw, -4.0 * sig0 - 2.0, 4.0 * sig0 + 2.0);
                if (mu_try <= lo_b || mu_try >= hi_b) mu_try = 0.5 * (lo_b + hi_b);
                double ll_t = 0.0, d1_t = 0.0, nd2_t = 0.0;
                eval_1d(mu_try, ll_t, d1_t, nd2_t);
                if (std::isfinite(ll_t) && ll_t >= ll_c - 1e-12) {
                    mu_c = mu_try; ll_c = ll_t; d1_c = d1_t; nd2_c = nd2_t;
                } else {
                    break;
                }
                if (hi_b - lo_b <= std::max(1e-13 * std::max(sig0, 1.0), 8e-16 * std::abs(mu_c))) break;
            }
            if (std::isfinite(ll_c) && ll_c > best_ll) {
                best_ll = ll_c;
                best_mu = mu_c;
            }
        }

        double info_g = obs_prec;
        for (const MissTerm& mt : miss_sorted) {
            info_g += gh_eval_mnar_curv_one(best_mu, sig0, mt.alp, mt.bet, mt.pi0, link, isa_lvl);
        }
        out_mu0[g] = best_mu;
        out_info0[g] = (std::isfinite(info_g) && info_g > 0.0) ? info_g : 0.0;
    }

    return 0;
    } catch (...) {
        return -3;
    }
}

}  // extern "C"
