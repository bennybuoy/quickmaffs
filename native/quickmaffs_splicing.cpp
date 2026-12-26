// Zero-dependency C++17 OpenMP native implementation of the quickmaffs
// Alternative Splicing / Differential Transcript Usage (Huberized Quasi-Beta-Binomial GLM) C-ABI.
// Build:
//   g++ -O3 -march=native -fopenmp -shared -fPIC -std=c++17 -Wall -Wextra -Werror native/quickmaffs_splicing.cpp -o native/libquickmaffs_splicing.so.tmp && mv -f native/libquickmaffs_splicing.so.tmp native/libquickmaffs_splicing.so

#include "quickmaffs_design.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(QUICKMAFFS_DISABLE_RUNTIME_ISA)
#include <immintrin.h>
#define QUICKMAFFS_SPLICING_HAS_RUNTIME_ISA 1
#define QUICKMAFFS_SPLICING_HAS_AVX512 1
#define QUICKMAFFS_SPLICING_HAS_AVX2 1
#define QUICKMAFFS_SP_TARGET_AVX512 __attribute__((target("avx512f,avx512dq,fma")))
#define QUICKMAFFS_SP_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define QUICKMAFFS_SP_NOINLINE __attribute__((noinline))
#else
#define QUICKMAFFS_SPLICING_HAS_RUNTIME_ISA 0
#define QUICKMAFFS_SPLICING_HAS_AVX512 0
#define QUICKMAFFS_SPLICING_HAS_AVX2 0
#define QUICKMAFFS_SP_TARGET_AVX512
#define QUICKMAFFS_SP_TARGET_AVX2
#define QUICKMAFFS_SP_NOINLINE
#endif

namespace {

static inline int splicing_detect_runtime_isa() {
    static const int cached = []() -> int {
#if QUICKMAFFS_SPLICING_HAS_RUNTIME_ISA
        if (__builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512dq") &&
            __builtin_cpu_supports("fma")) {
            return 2;
        }
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
            return 1;
        }
#endif
        return 0;
    }();
    return cached;
}

// ---------------------------------------------------------------------------
// Runtime FMV SIMD Hot-Loop Kernels (AVX-512 / AVX2 / Scalar)
// Zero zmm/ymm instructions outside target-attributed FMV functions.
// ---------------------------------------------------------------------------

static QUICKMAFFS_SP_NOINLINE double splicing_cm_score_grad_scalar(
    const double* r_row,
    const double* pi_row,
    const double* sum_r,
    const double* q_mat,
    size_t m,
    size_t k,
    double* u_out,
    double* grad_out
) {
    for (size_t i = 0; i < m; ++i) {
        u_out[i] = r_row[i] - pi_row[i] * sum_r[i];
    }
    double max_g = 0.0;
    for (size_t p = 0; p < k; ++p) {
        double sg = 0.0;
        for (size_t i = 0; i < m; ++i) {
            sg += u_out[i] * q_mat[i * k + p];
        }
        grad_out[p] = sg;
        const double ag = std::abs(sg);
        if (ag > max_g) max_g = ag;
    }
    return max_g;
}

#if QUICKMAFFS_SPLICING_HAS_AVX2
static QUICKMAFFS_SP_NOINLINE QUICKMAFFS_SP_TARGET_AVX2 double splicing_cm_score_grad_avx2(
    const double* r_row,
    const double* pi_row,
    const double* sum_r,
    const double* q_mat,
    size_t m,
    size_t k,
    double* u_out,
    double* grad_out
) {
    size_t i = 0;
    for (; i + 4 <= m; i += 4) {
        const __m256d vr = _mm256_loadu_pd(r_row + i);
        const __m256d vp = _mm256_loadu_pd(pi_row + i);
        const __m256d vs = _mm256_loadu_pd(sum_r + i);
        const __m256d vu = _mm256_fnmadd_pd(vp, vs, vr);
        _mm256_storeu_pd(u_out + i, vu);
    }
    for (; i < m; ++i) {
        u_out[i] = r_row[i] - pi_row[i] * sum_r[i];
    }
    double max_g = 0.0;
    if (k == 1) {
        __m256d acc = _mm256_setzero_pd();
        size_t j = 0;
        for (; j + 4 <= m; j += 4) {
            acc = _mm256_fmadd_pd(_mm256_loadu_pd(u_out + j), _mm256_loadu_pd(q_mat + j), acc);
        }
        alignas(32) double tmp[4];
        _mm256_store_pd(tmp, acc);
        double sg = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
        for (; j < m; ++j) sg += u_out[j] * q_mat[j];
        grad_out[0] = sg;
        return std::abs(sg);
    }
    for (size_t p = 0; p < k; ++p) {
        double sg = 0.0;
        for (size_t j = 0; j < m; ++j) {
            sg += u_out[j] * q_mat[j * k + p];
        }
        grad_out[p] = sg;
        const double ag = std::abs(sg);
        if (ag > max_g) max_g = ag;
    }
    return max_g;
}
#endif

#if QUICKMAFFS_SPLICING_HAS_AVX512
static QUICKMAFFS_SP_NOINLINE QUICKMAFFS_SP_TARGET_AVX512 double splicing_cm_score_grad_avx512(
    const double* r_row,
    const double* pi_row,
    const double* sum_r,
    const double* q_mat,
    size_t m,
    size_t k,
    double* u_out,
    double* grad_out
) {
    size_t i = 0;
    for (; i + 8 <= m; i += 8) {
        const __m512d vr = _mm512_loadu_pd(r_row + i);
        const __m512d vp = _mm512_loadu_pd(pi_row + i);
        const __m512d vs = _mm512_loadu_pd(sum_r + i);
        const __m512d vu = _mm512_fnmadd_pd(vp, vs, vr);
        _mm512_storeu_pd(u_out + i, vu);
    }
    for (; i < m; ++i) {
        u_out[i] = r_row[i] - pi_row[i] * sum_r[i];
    }
    double max_g = 0.0;
    if (k == 1) {
        __m512d acc = _mm512_setzero_pd();
        size_t j = 0;
        for (; j + 8 <= m; j += 8) {
            acc = _mm512_fmadd_pd(_mm512_loadu_pd(u_out + j), _mm512_loadu_pd(q_mat + j), acc);
        }
        double sg = _mm512_reduce_add_pd(acc);
        for (; j < m; ++j) sg += u_out[j] * q_mat[j];
        grad_out[0] = sg;
        return std::abs(sg);
    }
    for (size_t p = 0; p < k; ++p) {
        double sg = 0.0;
        for (size_t j = 0; j < m; ++j) {
            sg += u_out[j] * q_mat[j * k + p];
        }
        grad_out[p] = sg;
        const double ag = std::abs(sg);
        if (ag > max_g) max_g = ag;
    }
    return max_g;
}
#endif

static inline double splicing_cm_score_grad_dispatch(
    const double* r_row,
    const double* pi_row,
    const double* sum_r,
    const double* q_mat,
    size_t m,
    size_t k,
    double* u_out,
    double* grad_out
) {
    [[maybe_unused]] const int isa = splicing_detect_runtime_isa();
#if QUICKMAFFS_SPLICING_HAS_AVX512
    if (isa == 2 && m >= 8) {
        return splicing_cm_score_grad_avx512(r_row, pi_row, sum_r, q_mat, m, k, u_out, grad_out);
    }
#endif
#if QUICKMAFFS_SPLICING_HAS_AVX2
    if (isa >= 1 && m >= 4) {
        return splicing_cm_score_grad_avx2(r_row, pi_row, sum_r, q_mat, m, k, u_out, grad_out);
    }
#endif
    return splicing_cm_score_grad_scalar(r_row, pi_row, sum_r, q_mat, m, k, u_out, grad_out);
}

static QUICKMAFFS_SP_NOINLINE void splicing_bb_prof_grad_hess_scalar(
    const double* u_mat,
    const double* score_vec,
    const double* w_vec,
    size_t m_sub,
    size_t rk,
    double* grad,
    double* H
) {
    std::fill_n(grad, rk, 0.0);
    std::fill_n(H, rk * rk, 0.0);
    for (size_t i = 0; i < m_sub; ++i) {
        const double ui_s = score_vec[i];
        const double wi_s = w_vec[i];
        const double* ui = u_mat + i * rk;
        for (size_t a = 0; a < rk; ++a) {
            grad[a] += ui[a] * ui_s;
            const double wua = wi_s * ui[a];
            for (size_t b = a; b < rk; ++b) H[a * rk + b] += wua * ui[b];
        }
    }
}

#if QUICKMAFFS_SPLICING_HAS_AVX2
static QUICKMAFFS_SP_NOINLINE QUICKMAFFS_SP_TARGET_AVX2 void splicing_bb_prof_grad_hess_avx2(
    const double* u_mat,
    const double* score_vec,
    const double* w_vec,
    size_t m_sub,
    size_t rk,
    double* grad,
    double* H
) {
    std::fill_n(grad, rk, 0.0);
    std::fill_n(H, rk * rk, 0.0);
    for (size_t i = 0; i < m_sub; ++i) {
        const double ui_s = score_vec[i];
        const double wi_s = w_vec[i];
        const double* ui = u_mat + i * rk;
        const __m256d vs = _mm256_set1_pd(ui_s);
        size_t a = 0;
        for (; a + 4 <= rk; a += 4) {
            const __m256d vu = _mm256_loadu_pd(ui + a);
            const __m256d vg = _mm256_loadu_pd(grad + a);
            _mm256_storeu_pd(grad + a, _mm256_fmadd_pd(vu, vs, vg));
        }
        for (; a < rk; ++a) grad[a] += ui[a] * ui_s;
        for (a = 0; a < rk; ++a) {
            const double wua = wi_s * ui[a];
            const __m256d vwua = _mm256_set1_pd(wua);
            double* h_row = H + a * rk;
            size_t b = a;
            for (; b + 4 <= rk; b += 4) {
                const __m256d vb = _mm256_loadu_pd(ui + b);
                const __m256d vh = _mm256_loadu_pd(h_row + b);
                _mm256_storeu_pd(h_row + b, _mm256_fmadd_pd(vwua, vb, vh));
            }
            for (; b < rk; ++b) h_row[b] += wua * ui[b];
        }
    }
}
#endif

#if QUICKMAFFS_SPLICING_HAS_AVX512
static QUICKMAFFS_SP_NOINLINE QUICKMAFFS_SP_TARGET_AVX512 void splicing_bb_prof_grad_hess_avx512(
    const double* u_mat,
    const double* score_vec,
    const double* w_vec,
    size_t m_sub,
    size_t rk,
    double* grad,
    double* H
) {
    std::fill_n(grad, rk, 0.0);
    std::fill_n(H, rk * rk, 0.0);
    for (size_t i = 0; i < m_sub; ++i) {
        const double ui_s = score_vec[i];
        const double wi_s = w_vec[i];
        const double* ui = u_mat + i * rk;
        const __m512d vs = _mm512_set1_pd(ui_s);
        size_t a = 0;
        for (; a + 8 <= rk; a += 8) {
            const __m512d vu = _mm512_loadu_pd(ui + a);
            const __m512d vg = _mm512_loadu_pd(grad + a);
            _mm512_storeu_pd(grad + a, _mm512_fmadd_pd(vu, vs, vg));
        }
        for (; a < rk; ++a) grad[a] += ui[a] * ui_s;
        for (a = 0; a < rk; ++a) {
            const double wua = wi_s * ui[a];
            const __m512d vwua = _mm512_set1_pd(wua);
            double* h_row = H + a * rk;
            size_t b = a;
            for (; b + 8 <= rk; b += 8) {
                const __m512d vb = _mm512_loadu_pd(ui + b);
                const __m512d vh = _mm512_loadu_pd(h_row + b);
                _mm512_storeu_pd(h_row + b, _mm512_fmadd_pd(vwua, vb, vh));
            }
            for (; b < rk; ++b) h_row[b] += wua * ui[b];
        }
    }
}
#endif

static inline void splicing_bb_prof_grad_hess_dispatch(
    const double* u_mat,
    const double* score_vec,
    const double* w_vec,
    size_t m_sub,
    size_t rk,
    double* grad,
    double* H
) {
    [[maybe_unused]] const int isa = splicing_detect_runtime_isa();
#if QUICKMAFFS_SPLICING_HAS_AVX512
    if (isa == 2 && rk >= 8) {
        splicing_bb_prof_grad_hess_avx512(u_mat, score_vec, w_vec, m_sub, rk, grad, H);
        return;
    }
#endif
#if QUICKMAFFS_SPLICING_HAS_AVX2
    if (isa >= 1 && rk >= 4) {
        splicing_bb_prof_grad_hess_avx2(u_mat, score_vec, w_vec, m_sub, rk, grad, H);
        return;
    }
#endif
    splicing_bb_prof_grad_hess_scalar(u_mat, score_vec, w_vec, m_sub, rk, grad, H);
}

static QUICKMAFFS_SP_NOINLINE double splicing_hc2_pair_trace_scalar(
    const double* u_proj,
    const double* u_r,
    const double* g_w,
    const double* sample_k_df,
    size_t m_sub,
    size_t rk,
    double* h_diag
) {
    double tr_a2 = 0.0;
    for (size_t i = 0; i < m_sub; ++i) {
        const double* up_i = u_proj + i * rk;
        const double* ur_i = u_r + i * rk;
        const double gwi = g_w[i];
        const double ki = (sample_k_df != nullptr && sample_k_df[i] > 1.0) ? sample_k_df[i] : 1.0;
        for (size_t j = i + 1; j < m_sub; ++j) {
            const double* up_j = u_proj + j * rk;
            double h_ij = 0.0;
            double mmt_ij = 0.0;
            for (size_t k = 0; k < rk; ++k) {
                h_ij += up_i[k] * up_j[k];
                mmt_ij += ur_i[k] * up_j[k];
            }
            const double h_ij2 = h_ij * h_ij;
            h_diag[i] += h_ij2;
            h_diag[j] += h_ij2;
            const double kj = (sample_k_df != nullptr && sample_k_df[j] > 1.0) ? sample_k_df[j] : 1.0;
            const double t_ij = gwi * g_w[j] * (-mmt_ij);
            tr_a2 += 2.0 * (t_ij * t_ij) / std::sqrt(ki * kj);
        }
    }
    return tr_a2;
}

#if QUICKMAFFS_SPLICING_HAS_AVX2
static QUICKMAFFS_SP_NOINLINE QUICKMAFFS_SP_TARGET_AVX2 double splicing_hc2_pair_trace_avx2(
    const double* u_proj,
    const double* u_r,
    const double* g_w,
    const double* sample_k_df,
    size_t m_sub,
    size_t rk,
    double* h_diag
) {
    double tr_a2 = 0.0;
    for (size_t i = 0; i < m_sub; ++i) {
        const double* up_i = u_proj + i * rk;
        const double* ur_i = u_r + i * rk;
        const double gwi = g_w[i];
        const double ki = (sample_k_df != nullptr && sample_k_df[i] > 1.0) ? sample_k_df[i] : 1.0;
        for (size_t j = i + 1; j < m_sub; ++j) {
            const double* up_j = u_proj + j * rk;
            __m256d vh = _mm256_setzero_pd();
            __m256d vm = _mm256_setzero_pd();
            size_t k = 0;
            for (; k + 4 <= rk; k += 4) {
                const __m256d vj = _mm256_loadu_pd(up_j + k);
                vh = _mm256_fmadd_pd(_mm256_loadu_pd(up_i + k), vj, vh);
                vm = _mm256_fmadd_pd(_mm256_loadu_pd(ur_i + k), vj, vm);
            }
            alignas(32) double th[4], tm[4];
            _mm256_store_pd(th, vh);
            _mm256_store_pd(tm, vm);
            double h_ij = (th[0] + th[1]) + (th[2] + th[3]);
            double mmt_ij = (tm[0] + tm[1]) + (tm[2] + tm[3]);
            for (; k < rk; ++k) {
                h_ij += up_i[k] * up_j[k];
                mmt_ij += ur_i[k] * up_j[k];
            }
            const double h_ij2 = h_ij * h_ij;
            h_diag[i] += h_ij2;
            h_diag[j] += h_ij2;
            const double kj = (sample_k_df != nullptr && sample_k_df[j] > 1.0) ? sample_k_df[j] : 1.0;
            const double t_ij = gwi * g_w[j] * (-mmt_ij);
            tr_a2 += 2.0 * (t_ij * t_ij) / std::sqrt(ki * kj);
        }
    }
    return tr_a2;
}
#endif

#if QUICKMAFFS_SPLICING_HAS_AVX512
static QUICKMAFFS_SP_NOINLINE QUICKMAFFS_SP_TARGET_AVX512 double splicing_hc2_pair_trace_avx512(
    const double* u_proj,
    const double* u_r,
    const double* g_w,
    const double* sample_k_df,
    size_t m_sub,
    size_t rk,
    double* h_diag
) {
    double tr_a2 = 0.0;
    for (size_t i = 0; i < m_sub; ++i) {
        const double* up_i = u_proj + i * rk;
        const double* ur_i = u_r + i * rk;
        const double gwi = g_w[i];
        const double ki = (sample_k_df != nullptr && sample_k_df[i] > 1.0) ? sample_k_df[i] : 1.0;
        for (size_t j = i + 1; j < m_sub; ++j) {
            const double* up_j = u_proj + j * rk;
            __m512d vh = _mm512_setzero_pd();
            __m512d vm = _mm512_setzero_pd();
            size_t k = 0;
            for (; k + 8 <= rk; k += 8) {
                const __m512d vj = _mm512_loadu_pd(up_j + k);
                vh = _mm512_fmadd_pd(_mm512_loadu_pd(up_i + k), vj, vh);
                vm = _mm512_fmadd_pd(_mm512_loadu_pd(ur_i + k), vj, vm);
            }
            double h_ij = _mm512_reduce_add_pd(vh);
            double mmt_ij = _mm512_reduce_add_pd(vm);
            for (; k < rk; ++k) {
                h_ij += up_i[k] * up_j[k];
                mmt_ij += ur_i[k] * up_j[k];
            }
            const double h_ij2 = h_ij * h_ij;
            h_diag[i] += h_ij2;
            h_diag[j] += h_ij2;
            const double kj = (sample_k_df != nullptr && sample_k_df[j] > 1.0) ? sample_k_df[j] : 1.0;
            const double t_ij = gwi * g_w[j] * (-mmt_ij);
            tr_a2 += 2.0 * (t_ij * t_ij) / std::sqrt(ki * kj);
        }
    }
    return tr_a2;
}
#endif

static inline double splicing_hc2_pair_trace_dispatch(
    const double* u_proj,
    const double* u_r,
    const double* g_w,
    const double* sample_k_df,
    size_t m_sub,
    size_t rk,
    double* h_diag
) {
    [[maybe_unused]] const int isa = splicing_detect_runtime_isa();
#if QUICKMAFFS_SPLICING_HAS_AVX512
    if (isa == 2 && rk >= 8) {
        return splicing_hc2_pair_trace_avx512(u_proj, u_r, g_w, sample_k_df, m_sub, rk, h_diag);
    }
#endif
#if QUICKMAFFS_SPLICING_HAS_AVX2
    if (isa >= 1 && rk >= 4) {
        return splicing_hc2_pair_trace_avx2(u_proj, u_r, g_w, sample_k_df, m_sub, rk, h_diag);
    }
#endif
    return splicing_hc2_pair_trace_scalar(u_proj, u_r, g_w, sample_k_df, m_sub, rk, h_diag);
}

constexpr double PI = 3.141592653589793238462643383279502884;

inline double lgamma_exact(double x) {
    return std::lgamma(x);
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
        std::lgammal(static_cast<long double>(a) + static_cast<long double>(b)) -
        std::lgammal(static_cast<long double>(a)) -
        std::lgammal(static_cast<long double>(b));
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

[[maybe_unused]] inline double betainc(double a, double b, double x) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    return betainc_pair(a, b, x, 1.0 - x);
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

inline double logit_clamped(double p, double lo = 1e-6, double hi = 1.0 - 1e-6) {
    const double pc = std::clamp(p, lo, hi);
    return std::log(pc / (1.0 - pc));
}

inline double stirling_err_large(double x) {
    if (x < 16.0) {
        return lgamma_exact(x + 1.0) - (x + 0.5) * std::log(x) + x - 0.5 * std::log(2.0 * PI);
    }
    const double inv = 1.0 / x;
    const double inv2 = inv * inv;
    return inv * ((1.0 / 12.0) -
                  inv2 * ((1.0 / 360.0) -
                          inv2 * ((1.0 / 1260.0) - inv2 * ((1.0 / 1680.0) - inv2 * (1.0 / 1188.0)))));
}

// Cancellation-free h(x, n) = [lgamma(x + n) - lgamma(x)] - n * log(x) for x > 0, n >= 1
inline double lgamma_diff_minus_nlogx(double x, double n) {
    const double u = n / x;
    if (x >= 24.0 && u < 0.02) {
        // Note: lgamma(y) = lgamma(y+1) - log(y) = (y - 0.5)*log(y) - y + 0.5*log(2*pi) + stirling_err(y)
        // => [lgamma(x+n) - lgamma(x)] - n*log(x) = [x*log(1+u) - n] + (n - 0.5)*log(1+u) + delta(x+n) - delta(x)
        const double xlog_minus_n =
            n * u * (-0.5 + u * ((1.0 / 3.0) + u * (-0.25 + u * (0.2 + u * (-(1.0 / 6.0) + u * (1.0 / 7.0))))));
        return xlog_minus_n + (n - 0.5) * std::log1p(u) + stirling_err_large(x + n) - stirling_err_large(x);
    }
    const long double xl = static_cast<long double>(x);
    const long double nl = static_cast<long double>(n);
    return static_cast<double>((std::lgammal(xl + nl) - std::lgammal(xl)) - nl * std::log(xl));
}

// Cancellation-free M * [digamma(be + n) - digamma(be)] where be = (1 - p) * M, M = (1 - rho) / rho
inline double scaled_digamma_diff(double p, double n, double rho) {
    if (rho <= 1e-15) {
        return n / (1.0 - p);
    }
    const double omr = 1.0 - rho;
    const double M = omr / rho;
    const double be = (1.0 - p) * M;
    const double u = n / be;
    if (be >= 24.0 && u < 0.02) {
        // digamma(be + n) - digamma(be) = log(1 + u) + 0.5 * u / (be * (1 + u))
        //   + (1/12) * (1/be^2 - 1/(be+n)^2) - (1/120) * (1/be^4 - 1/(be+n)^4)
        const double log1pu_over_u =
            1.0 + u * (-0.5 + u * ((1.0 / 3.0) + u * (-0.25 + u * (0.2 - u * (1.0 / 6.0)))));
        const double term_log = (n / (1.0 - p)) * log1pu_over_u;
        const double inv_be = 1.0 / be;
        const double inv_ben = 1.0 / (be + n);
        const double inv_be2 = inv_be * inv_be;
        const double inv_ben2 = inv_ben * inv_ben;
        const double corr =
            0.5 * (inv_be - inv_ben) + (1.0 / 12.0) * (inv_be2 - inv_ben2) -
            (1.0 / 120.0) * (inv_be2 * inv_be2 - inv_ben2 * inv_ben2);
        return term_log + M * corr;
    }
    return M * (digamma_exact(be + n) - digamma_exact(be));
}

// Shifted Beta CDF triple (I_u(a,b), I_u(a+1,b), I_u(a+2,b))
inline void beta_cdf_and_steps(double u, double a, double b, double& f0, double& f1, double& f2) {
    if (u <= 0.0) {
        f0 = f1 = f2 = 0.0;
        return;
    }
    if (u >= 1.0) {
        f0 = f1 = f2 = 1.0;
        return;
    }
    f0 = betainc_pair(a, b, u, 1.0 - u);
    const long double log_beta_ab =
        std::lgammal(static_cast<long double>(a) + static_cast<long double>(b)) -
        std::lgammal(static_cast<long double>(a) + 1.0L) -
        std::lgammal(static_cast<long double>(b));
    const double log_t0 = static_cast<double>(log_beta_ab) + a * std::log(u) + b * std::log1p(-u);
    const double t0 = (log_t0 < -740.0) ? 0.0 : std::exp(log_t0);
    f1 = std::clamp(f0 - t0, 0.0, 1.0);
    const double t1 = t0 * u * (a + b) / (a + 1.0);
    f2 = std::clamp(f1 - t1, 0.0, 1.0);
}

// Exact O(1) Binomial(n_eff, psi) Huber moments
inline void binom_exact_moments_ext(
    double n, double psi, double c,
    double& out_a, double& out_m, double& out_q2,
    double& out_p_in, double& out_r1m, double& out_r2m, double& out_m3
) {
    const double v = std::max(n * psi * (1.0 - psi), 1e-300);
    const double sd = std::sqrt(v);
    const double mu = n * psi;
    const double j1 = std::max(0.0, std::ceil(mu - c * sd));
    const double j2 = std::min(n, std::floor(mu + c * sd));

    auto bin_steps = [&](double k, double& F0, double& F1, double& F2, double& F3) {
        if (k < 0.0) {
            F0 = F1 = F2 = F3 = 0.0;
            return;
        }
        if (k >= n) {
            F0 = F1 = F2 = F3 = 1.0;
            return;
        }
        F0 = betainc_pair(n - k, k + 1.0, 1.0 - psi, psi);
        F1 = F0;
        F2 = F0;
        F3 = F0;
        if (k >= 1.0) {
            const long double lg =
                std::lgammal(static_cast<long double>(n) + 1.0L) -
                std::lgammal(static_cast<long double>(k) + 1.0L) -
                std::lgammal(static_cast<long double>(n - k) + 1.0L);
            const double lpmf = static_cast<double>(lg) + k * std::log(psi) + (n - k) * std::log1p(-psi);
            const double pmf0 = (lpmf < -740.0) ? 0.0 : std::exp(lpmf);
            F1 = std::clamp(F0 - ((n - k) / n) * pmf0, 0.0, 1.0);
            if (k >= 2.0 && n >= 2.0) {
                const double pmf1 = (k / (n * psi)) * pmf0;
                F2 = std::clamp(F1 - ((n - k) / (n - 1.0)) * pmf1, 0.0, 1.0);
                if (k >= 3.0 && n >= 3.0) {
                    const double pmf2 = ((k - 1.0) / ((n - 1.0) * psi)) * pmf1;
                    F3 = std::clamp(F2 - ((n - k) / (n - 2.0)) * pmf2, 0.0, 1.0);
                } else {
                    F3 = 0.0;
                }
            } else {
                F2 = 0.0;
                F3 = 0.0;
            }
        } else {
            F1 = 0.0;
            F2 = 0.0;
            F3 = 0.0;
        }
    };

    double F0_2, F1_2, F2_2, F3_2;
    double F0_1, F1_1, F2_1, F3_1;
    bin_steps(j2, F0_2, F1_2, F2_2, F3_2);
    bin_steps(j1 - 1.0, F0_1, F1_1, F2_1, F3_1);

    const double pL = F0_1;
    const double pU = std::clamp(1.0 - F0_2, 0.0, 1.0);
    const double pM = std::clamp(F0_2 - F0_1, 0.0, 1.0);

    const double yL = mu * F1_1;
    const double yU = mu * std::clamp(1.0 - F1_2, 0.0, 1.0);
    const double yM = std::max(0.0, mu - yL - yU);

    const double yy_fac = n * (n - 1.0) * psi * psi;
    const double yy_m1_M = (j2 >= j1) ? (yy_fac * std::max(0.0, F2_2 - F2_1)) : 0.0;
    const double y2M = yy_m1_M + yM;
    const double r2M = std::max(0.0, (y2M - 2.0 * mu * yM + mu * mu * pM) / v);

    out_p_in = pM;
    out_r1m = (yM - mu * pM) / sd;
    out_r2m = r2M;
    out_a = -c * pL + c * pU + out_r1m;
    out_m = std::clamp(-c * (yL - mu * pL) / sd + c * (yU - mu * pU) / sd + r2M, 0.0, 1.0);
    out_q2 = std::clamp((c * c) * (pL + pU) + r2M, 0.0, 1.0);

    const double yyy_fac = n * (n - 1.0) * (n - 2.0) * psi * psi * psi;
    const double yyy_M = (j2 >= j1 && n >= 3.0) ? (yyy_fac * std::max(0.0, F3_2 - F3_1)) : 0.0;
    const double y3M = yyy_M + 3.0 * yy_m1_M + yM;
    const double r3M = (y3M - 3.0 * mu * y2M + 3.0 * mu * mu * yM - mu * mu * mu * pM) / (v * sd);
    out_m3 = (c * c) * ((yL - mu * pL) / sd + (yU - mu * pU) / sd) + r3M;
}

// Closed-form O(1) Beta-continuum moments matching exact BB mean & variance
inline void beta_continuum_moments_ext(
    double n, double psi, double rho, double c,
    double& out_a, double& out_m, double& out_q2,
    double& out_p_in, double& out_r1m, double& out_r2m, double& out_m3
) {
    const double rho_eff = std::clamp(rho + (1.0 - rho) / n, 1e-9, 1.0 - 1e-6);
    const double M = (1.0 - rho_eff) / rho_eff;
    const double al = psi * M;
    const double be = (1.0 - psi) * M;
    const double var_x = std::max(psi * (1.0 - psi) * rho_eff, 1e-300);
    const double sd_x = std::sqrt(var_x);

    const double x1 = std::clamp(psi - c * sd_x, 0.0, 1.0);
    const double x2 = std::clamp(psi + c * sd_x, 0.0, 1.0);

    auto beta_steps4 = [&](double x, double& F0, double& F1, double& F2, double& F3) {
        if (x <= 0.0) {
            F0 = F1 = F2 = F3 = 0.0;
            return;
        }
        if (x >= 1.0) {
            F0 = F1 = F2 = F3 = 1.0;
            return;
        }
        beta_cdf_and_steps(x, al, be, F0, F1, F2);
        const long double lb =
            std::lgammal(static_cast<long double>(al + be + 2.0)) -
            std::lgammal(static_cast<long double>(al + 3.0)) -
            std::lgammal(static_cast<long double>(be));
        const double lt2 = static_cast<double>(lb) + (al + 2.0) * std::log(x) + be * std::log1p(-x);
        const double t2 = (lt2 < -740.0) ? 0.0 : std::exp(lt2);
        F3 = std::clamp(F2 - t2, 0.0, 1.0);
    };

    double F0_1, F1_1, F2_1, F3_1;
    double F0_2, F1_2, F2_2, F3_2;
    beta_steps4(x1, F0_1, F1_1, F2_1, F3_1);
    beta_steps4(x2, F0_2, F1_2, F2_2, F3_2);

    const double pL = F0_1;
    const double pU = std::clamp(1.0 - F0_2, 0.0, 1.0);
    const double pM = std::clamp(F0_2 - F0_1, 0.0, 1.0);

    const double xL = psi * F1_1;
    const double xU = psi * std::clamp(1.0 - F1_2, 0.0, 1.0);
    const double xM = std::max(0.0, psi - xL - xU);

    const double ex2_tot = psi * (al + 1.0) / (al + be + 1.0);
    const double x2M = ex2_tot * std::max(0.0, F2_2 - F2_1);
    const double r2M = std::max(0.0, (x2M - 2.0 * psi * xM + psi * psi * pM) / var_x);

    const double ex3_tot = ex2_tot * (al + 2.0) / (al + be + 2.0);
    const double x3M = ex3_tot * std::max(0.0, F3_2 - F3_1);
    const double r3M = (x3M - 3.0 * psi * x2M + 3.0 * psi * psi * xM - psi * psi * psi * pM) / (var_x * sd_x);

    out_p_in = pM;
    out_r1m = (xM - psi * pM) / sd_x;
    out_r2m = r2M;
    out_a = -c * pL + c * pU + out_r1m;
    out_m = std::clamp(-c * (xL - psi * pL) / sd_x + c * (xU - psi * pU) / sd_x + r2M, 0.0, 1.0);
    out_q2 = std::clamp((c * c) * (pL + pU) + r2M, 0.0, 1.0);
    out_m3 = (c * c) * ((xL - psi * pL) / sd_x + (xU - psi * pU) / sd_x) + r3M;
}

// Large-n smooth skewness-matched Binomial(n_eff, psi) + Beta-continuum blend
inline void bb_large_interior_blend(
    double n_i, double psi, double rho, double c,
    double& out_a, double& out_m, double& out_q2,
    double& out_p_in, double& out_r1m, double& out_r2m, double& out_m3
) {
    const double rho_eff = std::clamp(rho + (1.0 - rho) / n_i, 1e-9, 1.0 - 1e-6);
    const double n_eff = std::max(std::rint(1.0 / rho_eff), 2.0);
    const double s_ratio = (1.0 + (2.0 * n_i - 1.0) * rho) / ((1.0 + rho) * (1.0 + (n_i - 1.0) * rho));
    const double w_beta = std::clamp((s_ratio - 1.0) * (1.0 + rho_eff) / std::max(1.0 - rho_eff, 1e-6), 0.0, 1.0);

    double a_b, m_b, q_b, pin_b, r1_b, r2_b, m3_b;
    beta_continuum_moments_ext(n_i, psi, rho, c, a_b, m_b, q_b, pin_b, r1_b, r2_b, m3_b);
    if (w_beta < 0.999) {
        double a_i, m_i, q_i, pin_i, r1_i, r2_i, m3_i;
        binom_exact_moments_ext(n_eff, psi, c, a_i, m_i, q_i, pin_i, r1_i, r2_i, m3_i);
        const double wb = w_beta;
        const double wi = 1.0 - wb;
        out_a = wi * a_i + wb * a_b;
        out_m = std::clamp(wi * m_i + wb * m_b, 0.0, 1.0);
        out_q2 = std::clamp(wi * q_i + wb * q_b, 0.0, 1.0);
        out_p_in = std::clamp(wi * pin_i + wb * pin_b, 0.0, 1.0);
        out_r1m = wi * r1_i + wb * r1_b;
        out_r2m = std::max(0.0, wi * r2_i + wb * r2_b);
        out_m3 = wi * m3_i + wb * m3_b;
    } else {
        out_a = a_b;
        out_m = m_b;
        out_q2 = q_b;
        out_p_in = pin_b;
        out_r1m = r1_b;
        out_r2m = r2_b;
        out_m3 = m3_b;
    }
}

// Exact/high-accuracy Beta-Binomial Huber moments + exact division-free bread sensitivity:
//   out_a       = E_BB[psi_c(r)]
//   out_m       = E_BB[psi_c(r) * r]                       in [0, 1] (unfloored!)
//   out_q2      = E_BB[psi_c(r)^2]                         in [0, 1] (unfloored!)
//   out_m_bread = (1 / g_i) * E_BB[psi_c(r) * d/deta log P_BB(K)]
//   out_r1m     = E_BB[r * 1_{|r|<=c}]
//   out_r2m     = E_BB[r^2 * 1_{|r|<=c}]
//   out_q2_s    = E_BB[psi_c(r)^2 * d/deta log P_BB(K)]    (exact Stefanski-Boos A_{rho,beta} term!)
inline void bb_huber_moments_ext_scalar(
    double n_in, double psi_in, double rho_in, double c,
    double& out_a, double& out_m, double& out_q2,
    double& out_m_bread, double& out_r1m, double& out_r2m, double& out_q2_s
) {
    if (std::isnan(n_in) || std::isnan(psi_in) || std::isnan(rho_in) || std::isnan(c)) {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        out_a = out_m = out_q2 = out_m_bread = out_r1m = out_r2m = out_q2_s = qnan;
        return;
    }
    if (n_in <= 0.0) {
        out_a = 0.0;
        out_m = 1.0;
        out_q2 = 1.0;
        out_m_bread = 1.0;
        out_r1m = 0.0;
        out_r2m = 1.0;
        out_q2_s = 0.0;
        return;
    }
    if (c <= 0.0) {
        out_a = out_m = out_q2 = out_m_bread = out_r1m = out_r2m = out_q2_s = 0.0;
        return;
    }
    const double n_i = std::max(n_in, 1.0);
    const double psi = std::clamp(psi_in, 1e-15, 1.0 - 1e-15);
    const double rho = std::clamp(rho_in, 0.0, 0.99);
    const double disp_fac = 1.0 + (n_i - 1.0) * rho;
    const double g_i = std::sqrt(std::max((n_i * psi * (1.0 - psi)) / disp_fac, 1e-300));

    if (!std::isfinite(c)) {
        out_a = 0.0;
        out_m = 1.0;
        out_q2 = 1.0;
        out_m_bread = 1.0;
        out_r1m = 0.0;
        out_r2m = 1.0;
        out_q2_s = 1.0 - 2.0 * psi;
        return;
    }

    const bool flip = (psi > 0.5);
    const double p = flip ? (1.0 - psi) : psi;
    const double v_p = std::max(n_i * p * (1.0 - p) * disp_fac, 1e-300);
    const double sd_p = std::sqrt(v_p);
    const double mu_p = n_i * p;
    const double j2_flip = std::floor(mu_p + c * sd_p);

    // Minority-count discrete crossover:
    // Use exact discrete BB recurrence + analytic clipped upper-tail remainder whenever
    // n <= 60 || min(n*psi, n*(1-psi)) <= 45 || j2_flip <= 160 (capped at <= 512 steps for ultra-huge n).
    if ((n_i <= 60.5) || (j2_flip <= 160.0) || (mu_p <= 45.0 && j2_flip <= 512.0)) {
        const int64_t n_int = std::max<int64_t>(1, static_cast<int64_t>(std::llround(n_i)));
        const double nf = static_cast<double>(n_int);
        const double vf = std::max(nf * p * (1.0 - p) * (1.0 + (nf - 1.0) * rho), 1e-300);
        const double sdf = std::sqrt(vf);
        const double inv_sdf = 1.0 / sdf;
        const double muf = nf * p;
        const double gf = std::sqrt(std::max((nf * p * (1.0 - p)) / (1.0 + (nf - 1.0) * rho), 1e-300));
        const int64_t j2_int = std::clamp<int64_t>(
            static_cast<int64_t>(std::floor(muf + c * sdf)), 0, n_int);

        const double omr = 1.0 - rho;
        double log_p0;
        double s0;
        if (rho <= 1e-15) {
            log_p0 = nf * std::log1p(-p);
            s0 = -nf * p;
        } else {
            const double M = omr / rho;
            const double be = (1.0 - p) * M;
            log_p0 = nf * std::log1p(-p) + lgamma_diff_minus_nlogx(be, nf) - lgamma_diff_minus_nlogx(M, nf);
            s0 = -p * (1.0 - p) * scaled_digamma_diff(p, nf, rho);
        }

        double pk = (log_p0 < -745.0) ? 0.0 : std::exp(std::min(log_p0, 0.0));
        double sk = s0;

        const double r0 = -muf * inv_sdf;
        const double pr0 = std::clamp(r0, -c, c);
        const bool in0 = (std::abs(r0) <= c);
        const double c2 = c * c;

        double p_acc = pk;
        double k_acc = 0.0;
        double ps_acc = pk * sk;
        double a_acc = pk * pr0;
        double m_acc = pk * pr0 * r0;
        double q2_acc = pk * pr0 * pr0;
        double es_acc = pk * pr0 * sk;
        double r1m_acc = in0 ? (pk * r0) : 0.0;
        double r2m_acc = in0 ? (pk * r0 * r0) : 0.0;
        double q2s_acc = pk * (pr0 * pr0 - c2) * sk;

        const double pq_omr = p * (1.0 - p) * omr;
        const double p_omr = p * omr;
        const double q_omr = (1.0 - p) * omr;

        for (int64_t k = 1; k <= j2_int; ++k) {
            const double kf = static_cast<double>(k);
            const double km1 = kf - 1.0;
            const double num_a = p_omr + km1 * rho;
            const double den_b = q_omr + (nf - kf) * rho;
            pk *= ((nf - km1) * num_a) / (kf * den_b);
            sk += pq_omr * ((1.0 / num_a) + (1.0 / den_b));

            const double rk = (kf - muf) * inv_sdf;
            const double prk = std::clamp(rk, -c, c);
            const bool ink = (std::abs(rk) <= c);

            p_acc += pk;
            k_acc += pk * kf;
            ps_acc += pk * sk;
            a_acc += pk * prk;
            m_acc += pk * prk * rk;
            q2_acc += pk * prk * prk;
            es_acc += pk * prk * sk;
            if (ink) {
                r1m_acc += pk * rk;
                r2m_acc += pk * rk * rk;
            }
            q2s_acc += pk * (prk * prk - c2) * sk;
        }

        // Exact analytic remainder for k > j2_int (where psi_c(r) == +c identically!)
        const double p_rem = std::clamp(1.0 - p_acc, 0.0, 1.0);
        const double k_rem = std::max(0.0, muf - k_acc);
        const double ps_rem = -ps_acc;

        a_acc += c * p_rem;
        m_acc += c * (k_rem - muf * p_rem) * inv_sdf;
        q2_acc += c2 * p_rem;
        es_acc += c * ps_rem;

        const double sgn = flip ? -1.0 : 1.0;
        out_a = sgn * a_acc;
        out_m = std::clamp(m_acc, 0.0, 1.0);
        out_q2 = std::clamp(q2_acc, 0.0, 1.0);
        out_m_bread = std::max(es_acc / gf, 0.0);
        out_r1m = sgn * r1m_acc;
        out_r2m = std::clamp(r2m_acc, 0.0, 1.0);
        out_q2_s = sgn * q2s_acc;
        return;
    }

    // Large-n smooth interior blend (n > 60 && min_mu > 45 && j2_flip > 160)
    double a0, m0, q20, pin0, r1m0, r2m0, m30;
    bb_large_interior_blend(n_i, psi, rho, c, a0, m0, q20, pin0, r1m0, r2m0, m30);

    // Smooth O(1) central difference in eta for da/deta & dq2/deta in the deep continuum interior
    const double eta0 = std::log(psi / (1.0 - psi));
    constexpr double DETA = 1e-4;
    const double psi_hi = 1.0 / (1.0 + std::exp(-(eta0 + DETA)));
    const double psi_lo = 1.0 / (1.0 + std::exp(-(eta0 - DETA)));
    double a_hi, m_hi, q2_hi, pin_t, r1_t, r2_t, m3_t;
    double a_lo, m_lo, q2_lo;
    bb_large_interior_blend(n_i, psi_hi, rho, c, a_hi, m_hi, q2_hi, pin_t, r1_t, r2_t, m3_t);
    bb_large_interior_blend(n_i, psi_lo, rho, c, a_lo, m_lo, q2_lo, pin_t, r1_t, r2_t, m3_t);
    const double da_deta = (a_hi - a_lo) / (2.0 * DETA);
    const double dq2_deta = (q2_hi - q2_lo) / (2.0 * DETA);

    // Exact identities:
    //   E[psi_c(r) * d/deta log P]   = da/deta + g_i * P(|r|<=c) + 0.5*(1 - 2*psi) * r1m
    //   E[psi_c(r)^2 * d/deta log P] = dq2/deta + 2 * g_i * r1m + (1 - 2*psi) * r2m
    const double es_cont = da_deta + g_i * pin0 + 0.5 * (1.0 - 2.0 * psi) * r1m0;
    const double q2s_cont = dq2_deta + 2.0 * g_i * r1m0 + (1.0 - 2.0 * psi) * r2m0;

    out_a = a0;
    out_m = m0;
    out_q2 = q20;
    out_m_bread = std::max(es_cont / g_i, 0.0);
    out_r1m = r1m0;
    out_r2m = r2m0;
    out_q2_s = q2s_cont;
}

inline void bb_huber_moments_scalar(
    double n_in, double psi_in, double rho_in, double c,
    double& out_a, double& out_m, double& out_q2
) {
    double mb, r1m, r2m, q2s;
    bb_huber_moments_ext_scalar(n_in, psi_in, rho_in, c, out_a, out_m, out_q2, mb, r1m, r2m, q2s);
}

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

// Cyclic Jacobi eigenvalues for small symmetric F x F covered-design Gram matrix
void symmetric_min_max_eig(
    const double* mat, size_t f, std::vector<double>& work, double& min_eig, double& max_eig
) {
    if (f == 0) {
        min_eig = 0.0;
        max_eig = 0.0;
        return;
    }
    if (f == 1) {
        min_eig = mat[0];
        max_eig = mat[0];
        return;
    }
    work.assign(mat, mat + f * f);
    for (int sweep = 0; sweep < 30; ++sweep) {
        double max_off = 0.0;
        for (size_t p = 0; p < f; ++p) {
            for (size_t q = p + 1; q < f; ++q) {
                const double apq = work[p * f + q];
                max_off = std::max(max_off, std::abs(apq));
                if (std::abs(apq) <= 1e-15 * (std::abs(work[p * f + p]) + std::abs(work[q * f + q]))) {
                    continue;
                }
                const double app = work[p * f + p];
                const double aqq = work[q * f + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                work[p * f + p] = app - t * apq;
                work[q * f + q] = aqq + t * apq;
                work[p * f + q] = 0.0;
                work[q * f + p] = 0.0;
                for (size_t r = 0; r < f; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = work[r * f + p];
                    const double arq = work[r * f + q];
                    work[r * f + p] = c * arp - s * arq;
                    work[p * f + r] = work[r * f + p];
                    work[r * f + q] = s * arp + c * arq;
                    work[q * f + r] = work[r * f + q];
                }
            }
        }
        if (max_off <= 1e-14) break;
    }
    min_eig = work[0];
    max_eig = work[0];
    for (size_t i = 1; i < f; ++i) {
        const double v = work[i * f + i];
        if (v < min_eig) min_eig = v;
        if (v > max_eig) max_eig = v;
    }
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
    for (size_t e = 0; e < ratio_sm.size(); ++e) {
        if (!use_mask[e]) continue;
        const double half_d = 0.5 * std::max(df_eff[e], 1.0);
        const double eg = std::log(ratio_sm[e]) - digamma_exact(half_d) + std::log(half_d);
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

inline bool is_cov_bb(double ki, double ni) {
    return (ni > 0.0) && std::isfinite(ni) && std::isfinite(ki);
}

struct BbTransform {
    std::vector<double> shift, rms, contrast;
    std::vector<double> constant;
    double unit;
    ObservedBasis basis;

    double coordinate(const double* x, size_t j) const {
        double value = 0.;
        for (size_t k = 0; k < basis.coordinates[j].size(); ++k)
            value += basis.coordinates[j][k] * ((x[k] - shift[k]) / rms[k]);
        return value;
    }
};

BbTransform covered_transform(const double* x, const double* depth, size_t n, size_t f,
                              const double* contrast) {
    BbTransform tr{std::vector<double>(f), std::vector<double>(f, 1.0),
                   std::vector<double>(f), std::vector<double>(f), 0.0, {}};
    std::vector<double> lo(f, INFINITY), hi(f, -INFINITY);
    size_t count = 0;
    for (size_t i = 0; i < n; ++i) {
        if (depth && !(depth[i] > 0)) continue;
        ++count;
        for (size_t j = 0; j < f; ++j) {
            lo[j] = std::min(lo[j], x[i*f+j]);
            hi[j] = std::max(hi[j], x[i*f+j]);
        }
    }
    for (size_t j = 0; j < f; ++j) {
        if (lo[j] == hi[j] && lo[j] != 0) {
            tr.constant[j] = 1.0 / lo[j];
            break;
        }
    }
    bool has_constant = std::any_of(tr.constant.begin(), tr.constant.end(), [](double v) { return v != 0; });
    if (!has_constant) {
        std::vector<size_t> rows;
        for (size_t i = 0; i < n; ++i) if (!depth || depth[i] > 0) rows.push_back(i);
        auto weights = implicit_intercept(rows.size(), f, [&](size_t i, size_t j) { return x[rows[i]*f+j]; });
        has_constant = !weights.empty();
        if (has_constant) tr.constant = std::move(weights);
    }
    const double c0 = std::inner_product(tr.constant.begin(), tr.constant.end(), contrast, 0.0);
    for (size_t j = 0; j < f; ++j) {
        if (has_constant && tr.constant[j] == 0 && lo[j] < hi[j])
            tr.shift[j] = 0.5*lo[j] + 0.5*hi[j];
        const double peak = std::max(std::abs(lo[j]-tr.shift[j]), std::abs(hi[j]-tr.shift[j]));
        if (peak > 0 && count) {
            double ss = 0;
            for (size_t i = 0; i < n; ++i) {
                if (depth && !(depth[i] > 0)) continue;
                const double v = (x[i*f+j]-tr.shift[j]) / peak;
                ss += v*v;
            }
            tr.rms[j] = peak * std::sqrt(ss/count);
        }
        tr.contrast[j] = (contrast[j] - c0*tr.shift[j])/tr.rms[j];
        tr.unit = std::max(tr.unit, std::abs(tr.contrast[j]));
    }
    std::vector<size_t> observed;
    for (size_t i = 0; i < n; ++i) if (!depth || depth[i] > 0) observed.push_back(i);
    tr.basis = observed_basis(observed.size(), f, [&](size_t i, size_t j){
        return (x[observed[i]*f+j] - tr.shift[j])/tr.rms[j];
    }, tr.contrast, tr.rms, tr.shift, tr.constant);
    const auto dual = tr.contrast;
    tr.unit = 0.;
    for (size_t j = 0; j < f; ++j) {
        const auto& column = tr.basis.coordinates[j];
        tr.contrast[j] = std::inner_product(column.begin(), column.end(), dual.begin(), 0.);
        tr.unit = std::max(tr.unit, std::abs(tr.contrast[j]));
    }
    if (tr.unit == 0) tr.unit = 1;
    for (double& c : tr.contrast) c /= tr.unit;
    return tr;
}

// Compute Mallows leverage weights AND hat diagonal strictly on covered rows (n_e[i] > 0)
void compute_covered_leverage(
    const double* x, const double* k_e, const double* n_e, size_t n, size_t f,
    double* out_hw, double* out_hat, std::vector<std::vector<double>>& q_cols
) {
    q_cols.clear();
    size_t nv = 0;
    for (size_t i = 0; i < n; ++i) {
        out_hw[i] = 0.0;
        out_hat[i] = 0.0;
        const bool cov = (!k_e) ? (n_e[i] > 0.0 && std::isfinite(n_e[i])) : is_cov_bb(k_e[i], n_e[i]);
        if (cov) ++nv;
    }
    if (nv == 0) return;

    for (size_t col = 0; col < f; ++col) {
        std::vector<double> v(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            const bool cov = (!k_e) ? (n_e[i] > 0.0 && std::isfinite(n_e[i])) : is_cov_bb(k_e[i], n_e[i]);
            if (cov) v[i] = x[i * f + col];
        }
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
    const double thresh =
        std::min(0.5, std::max(3.0 * q_cols.size() / static_cast<double>(std::max<size_t>(nv, 1)), 0.025));
    for (size_t i = 0; i < n; ++i) {
        const bool cov = (!k_e) ? (n_e[i] > 0.0 && std::isfinite(n_e[i])) : is_cov_bb(k_e[i], n_e[i]);
        if (!cov) continue;
        double hii = 0.0;
        for (const auto& q : q_cols) hii += q[i] * q[i];
        hii = std::clamp(hii, 0.0, 1.0);
        out_hat[i] = hii;
        out_hw[i] = (hii > thresh) ? std::sqrt(thresh / std::max(hii, 1e-12)) : 1.0;
    }
}

inline double disp_c_eff_bb(double ni, double psii, double c_disp) {
    // Ensures minor-allele counts {0, 1, 2} are unclipped at ultra-boundary PSI so U_rho(rho)
    // is strictly monotone decreasing everywhere (zero Binomial -> rho=0.95 runaway!).
    // Identically equals c_disp whenever n * min(psi, 1-psi) >= 0.65.
    const double p_min = std::min(psii, 1.0 - psii);
    const double mu_min = ni * p_min;
    const double sd_bin = std::sqrt(std::max(ni * p_min * (1.0 - p_min), 1e-12));
    return std::max(c_disp, (2.5 - mu_min) / sd_bin);
}

// Per-group safeguarded monotone Fisher-consistent BB intra-class correlation solver in [1e-4, 0.95]
void estimate_event_group_rho(
    const double* k_e, const double* n_e, const double* psi_e,
    const std::vector<std::vector<size_t>>& group_members,
    size_t f_dim, double c_disp,
    double* out_rho, double* out_nbar, int32_t* out_nvalid_k,
    std::vector<double>& scratch_z, std::vector<double>& scratch_abs
) {
    constexpr double RHO_MIN = 1e-4;
    constexpr double RHO_MAX = 0.95;
    const double l_min = logit_clamped(RHO_MIN, 1e-6, 1.0 - 1e-6);
    const double l_max = logit_clamped(RHO_MAX, 1e-6, 1.0 - 1e-6);
    const size_t k_count = group_members.size();

    size_t k_active_e = 0;
    for (size_t g = 0; g < k_count; ++g) {
        for (size_t i : group_members[g]) {
            const double ni = n_e[i];
            if (ni > 1.0 && is_cov_bb(k_e[i], ni)) {
                ++k_active_e;
                break;
            }
        }
    }

    for (size_t g = 0; g < k_count; ++g) {
        const auto& idxs = group_members[g];
        scratch_z.clear();
        scratch_abs.clear();
        double sum_n = 0.0;
        double sum_inv_n = 0.0;
        double sum_1m_inv_n = 0.0;
        size_t n_valid_gt1 = 0;
        size_t n_valid = 0;

        for (size_t i : idxs) {
            const double ni = n_e[i];
            if (!is_cov_bb(k_e[i], ni)) continue;
            ++n_valid;
            sum_n += ni;
            if (ni > 1.0) {
                ++n_valid_gt1;
                const double ki = std::clamp(k_e[i], 0.0, ni);
                const double psii = std::clamp(psi_e[i], 1e-6, 1.0 - 1e-6);
                const double p_hat = ki / ni;
                const double denom = std::sqrt(std::max(psii * (1.0 - psii), 1e-8));
                const double zp = (p_hat - psii) / denom;
                scratch_z.push_back(zp);
                scratch_abs.push_back(std::abs(zp));
                sum_inv_n += 1.0 / ni;
                sum_1m_inv_n += 1.0 - 1.0 / ni;
            }
        }
        out_nvalid_k[g] = static_cast<int32_t>(n_valid_gt1);
        out_nbar[g] = (n_valid > 0) ? (sum_n / static_cast<double>(n_valid)) : 0.0;

        if (n_valid_gt1 < 2 || sum_1m_inv_n < 1e-6) {
            out_rho[g] = 0.02;
            continue;
        }

        const double med_z = median_vec(scratch_z);
        for (double& val : scratch_z) val = std::abs(val - med_z);
        const double mad_p = 1.4826 * median_vec(scratch_z);

        const size_t q95_idx = std::min<size_t>(
            static_cast<size_t>(std::floor(0.95 * static_cast<double>(scratch_abs.size() - 1))),
            scratch_abs.size() - 1
        );
        std::nth_element(scratch_abs.begin(), scratch_abs.begin() + q95_idx, scratch_abs.end());
        const double q95_z = scratch_abs[q95_idx];

        const double mean_inv_n = sum_inv_n / static_cast<double>(n_valid_gt1);
        const double mean_1m_inv_n = sum_1m_inv_n / static_cast<double>(n_valid_gt1);
        const double rho_mad = std::clamp((mad_p * mad_p - mean_inv_n) / std::max(mean_1m_inv_n, 0.05), RHO_MIN, 0.90);

        double sum_num = 0.0;
        double sum_den = 0.0;
        for (size_t i : idxs) {
            const double ni = n_e[i];
            if (!(ni > 1.0) || !is_cov_bb(k_e[i], ni)) continue;
            const double ki = std::clamp(k_e[i], 0.0, ni);
            const double psii = std::clamp(psi_e[i], 1e-6, 1.0 - 1e-6);
            const double v_bin = ni * psii * (1.0 - psii);
            const double z_cap = std::max({3.5 * mad_p, q95_z, 3.5 / std::sqrt(ni)});
            const double dev_cap = std::min(std::abs(ki - ni * psii), ni * std::sqrt(std::max(psii * (1.0 - psii), 1e-8)) * z_cap);
            // Sum-then-clamp MoM: preserves E[(K - n*psi)^2 - n*psi*(1-psi)] == 0 under pure Binomial!
            sum_num += (dev_cap * dev_cap - v_bin);
            sum_den += (ni - 1.0) * v_bin;
        }
        const double rho_wmom = std::clamp(std::max(sum_num, 0.0) / std::max(sum_den, 1e-8), RHO_MIN, 0.90);
        const double rho_init = std::clamp(std::max(rho_mad, 0.75 * rho_wmom), RHO_MIN * 1.1, RHO_MAX * 0.98);

        const size_t dof_sub = (k_active_e <= 1) ? std::min<size_t>(f_dim, n_valid_gt1 - 1) : 1;
        const double df_scale = (n_valid_gt1 > dof_sub)
            ? (static_cast<double>(n_valid_gt1) / static_cast<double>(n_valid_gt1 - dof_sub))
            : 1.0;
        const double inv_m = 1.0 / static_cast<double>(n_valid_gt1);

        auto eval_u = [&](double rho_val) -> double {
            double sum_u = 0.0;
            for (size_t i : idxs) {
                const double ni = n_e[i];
                if (!(ni > 1.0) || !is_cov_bb(k_e[i], ni)) continue;
                const double ki = std::clamp(k_e[i], 0.0, ni);
                const double psii = std::clamp(psi_e[i], 1e-6, 1.0 - 1e-6);
                const double ci = disp_c_eff_bb(ni, psii, c_disp);
                const double vk = std::max(ni * psii * (1.0 - psii) * (1.0 + (ni - 1.0) * rho_val), 1e-18);
                const double rk = std::clamp((ki - ni * psii) / std::sqrt(vk), -ci, ci);
                double a_t, m_t, q2_t;
                bb_huber_moments_scalar(ni, psii, rho_val, ci, a_t, m_t, q2_t);
                sum_u += df_scale * (rk * rk) - q2_t;
            }
            return sum_u * inv_m;
        };

        double u_lo = eval_u(RHO_MIN);
        double rho_k;
        if (u_lo <= 0.0) {
            rho_k = RHO_MIN;
        } else {
            double u_hi = eval_u(RHO_MAX);
            if (u_hi >= 0.0) {
                rho_k = RHO_MAX;
            } else {
                double l_lo = l_min;
                double l_hi = l_max;
                const double u_scale = std::max(std::abs(u_lo), std::abs(u_hi));
                const double u_tol = 1e-9 * std::max(u_scale, 1e-30);

                const double l_init = logit_clamped(rho_init, 1e-6, 1.0 - 1e-6);
                const double u_init = eval_u(rho_init);
                if (u_init > 0.0) {
                    l_lo = l_init;
                    u_lo = u_init;
                } else {
                    l_hi = l_init;
                    u_hi = u_init;
                }
                for (int it = 0; it < 16; ++it) {
                    if (l_hi - l_lo < 1e-5) break;
                    double l_mid = 0.5 * (l_lo + l_hi);
                    if (it % 3 != 2 && u_lo > u_hi) {
                        const double frac = u_lo / (u_lo - u_hi);
                        if (frac > 0.1 && frac < 0.9) {
                            l_mid = l_lo + (l_hi - l_lo) * frac;
                        }
                    }
                    const double r_mid = 1.0 / (1.0 + std::exp(-l_mid));
                    const double u_mid = eval_u(r_mid);
                    if (u_mid > 0.0) {
                        l_lo = l_mid;
                        u_lo = u_mid;
                    } else {
                        l_hi = l_mid;
                        u_hi = u_mid;
                    }
                    if (std::abs(u_mid) <= u_tol) break;
                }
                const double l_fin = 0.5 * (l_lo + l_hi);
                rho_k = std::clamp(1.0 / (1.0 + std::exp(-l_fin)), RHO_MIN, RHO_MAX);
            }
        }
        out_rho[g] = rho_k;
    }
}

void apply_eb_rho_moderation(
    std::vector<double>& rho_group,
    const std::vector<double>& nbar_group,
    const std::vector<int32_t>& nvalid_group,
    const std::vector<uint8_t>& valid_event,
    size_t e_count,
    size_t k_count,
    const std::vector<std::vector<size_t>>& group_members,
    double prior_df
) {
    if (prior_df <= 0.0 || e_count <= 1) return;
    std::vector<double> log_n(e_count), rho_k(e_count), trend(e_count);
    std::vector<size_t> valid_events;
    valid_events.reserve(e_count);

    for (size_t k = 0; k < k_count; ++k) {
        if (group_members[k].empty()) continue;

        valid_events.clear();
        for (size_t e = 0; e < e_count; ++e) {
            const size_t idx = e * k_count + k;
            log_n[e] = std::log1p(std::max(nbar_group[idx], 0.0));
            rho_k[e] = rho_group[idx];
            if (valid_event[e] && nvalid_group[idx] >= 2) valid_events.push_back(e);
        }
        if (valid_events.empty()) continue;

        const size_t n_bins = std::min<size_t>(10, std::max<size_t>(1, valid_events.size() / 50));
        std::vector<double> valid_rho_all;
        valid_rho_all.reserve(valid_events.size());
        for (size_t e : valid_events) valid_rho_all.push_back(rho_k[e]);
        const double global_med = median_vec(valid_rho_all);
        std::fill(trend.begin(), trend.end(), global_med);

        if (n_bins > 1) {
            std::vector<double> sorted_ln;
            sorted_ln.reserve(valid_events.size());
            for (size_t e : valid_events) sorted_ln.push_back(log_n[e]);
            std::sort(sorted_ln.begin(), sorted_ln.end());

            std::vector<double> qs(n_bins + 1);
            for (size_t b = 0; b <= n_bins; ++b) {
                const double pos = static_cast<double>(b) / static_cast<double>(n_bins) *
                                   static_cast<double>(sorted_ln.size() - 1);
                const size_t lo = static_cast<size_t>(std::floor(pos));
                const size_t hi = static_cast<size_t>(std::ceil(pos));
                const double frac = pos - static_cast<double>(lo);
                qs[b] = sorted_ln[lo] * (1.0 - frac) + sorted_ln[hi] * frac;
            }
            qs[0] -= 1e-6;
            qs[n_bins] += 1e-6;

            std::vector<double> bin_vals;
            for (size_t b = 0; b < n_bins; ++b) {
                bin_vals.clear();
                for (size_t e : valid_events) {
                    if (log_n[e] >= qs[b] && log_n[e] <= qs[b + 1]) bin_vals.push_back(rho_k[e]);
                }
                if (!bin_vals.empty()) {
                    const double med = median_vec(bin_vals);
                    for (size_t e = 0; e < e_count; ++e) {
                        if (log_n[e] >= qs[b] && log_n[e] <= qs[b + 1]) trend[e] = med;
                    }
                }
            }
        }

        for (size_t e = 0; e < e_count; ++e) {
            if (!valid_event[e]) continue;
            const size_t idx = e * k_count + k;
            const int32_t nv = nvalid_group[idx];
            if (nv >= 100) continue;
            const double w_prior = prior_df / (prior_df + std::max(static_cast<double>(nv) - 1.0, 0.0));
            const double l_post = (1.0 - w_prior) * logit_clamped(rho_k[e], 1e-6, 1.0 - 1e-6) +
                                  w_prior * logit_clamped(trend[e], 1e-6, 1.0 - 1e-6);
            rho_group[idx] = std::clamp(1.0 / (1.0 + std::exp(-l_post)), 1e-4, 0.95);
        }
    }
}

std::vector<double> compute_sample_weights_bb_omp(
    const double* k_inc, const double* n_tot,
    const double* x, const double* x_eq_global,
    const std::vector<uint8_t>& full_covered,
    const std::vector<BbTransform>& partial,
    const std::vector<double>& beta, const std::vector<double>& rho_group,
    const std::vector<uint8_t>& valid_event,
    const std::vector<size_t>& group_inv, size_t e_count, size_t n, size_t f, size_t k_count,
    int eff_threads
) {
    constexpr double C_W = 2.5;
    const int n_th = std::max(eff_threads, 1);
    std::vector<uint8_t> any_cov_s(n, 0);
    for (size_t e = 0; e < e_count; ++e) {
        if (!valid_event[e]) continue;
        const double* k_e = k_inc + e * n;
        const double* n_e = n_tot + e * n;
        for (size_t i = 0; i < n; ++i) {
            if (!any_cov_s[i] && is_cov_bb(k_e[i], n_e[i])) any_cov_s[i] = 1;
        }
    }
    size_t n_active_samp = 0;
    for (uint8_t c : any_cov_s) n_active_samp += c;
    if (n_active_samp == 0) n_active_samp = std::max<size_t>(n, 1);

    std::vector<double> thread_sq(static_cast<size_t>(n_th) * n, 0.0);
    std::vector<size_t> thread_cnt(static_cast<size_t>(n_th) * n, 0);
    std::vector<size_t> thread_info(static_cast<size_t>(n_th), 0);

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
        size_t* local_cnt = thread_cnt.data() + static_cast<size_t>(tid) * n;
        size_t local_info = 0;

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t e = 0; e < e_count; ++e) {
            if (!valid_event[e]) continue;
            const double* k_e = k_inc + e * n;
            const double* n_e = n_tot + e * n;
            const double* b_e = beta.data() + e * f;
            const auto& tr = partial[e];
            const double* rho_e = rho_group.data() + e * k_count;
            const bool is_full = (full_covered[e] != 0);

            size_t nv = 0;
            double sum_n = 0.0, sum_psi = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double ni = n_e[i];
                if (!is_cov_bb(k_e[i], ni)) continue;
                ++nv;
                sum_n += ni;
                double eta = 0.0;
                if (is_full) {
                    const double* xi = x_eq_global + i * f;
                    for (size_t j = 0; j < f; ++j) eta += b_e[j] * xi[j];
                } else {
                    const double* xi = x + i * f;
                    for (size_t j = 0; j < f; ++j) eta += b_e[j] * tr.coordinate(xi, j);
                }
                const double psii = std::clamp(1.0 / (1.0 + std::exp(-std::clamp(eta, -12.0, 12.0))), 1e-5, 1.0 - 1e-5);
                sum_psi += psii;
            }
            if (nv == 0) continue;
            const double valid_frac = static_cast<double>(nv) / static_cast<double>(n_active_samp);
            const double mean_n = sum_n / static_cast<double>(nv);
            const double mean_psi = sum_psi / static_cast<double>(nv);
            if (valid_frac < 0.4 || mean_n < 8.0 || mean_psi < 0.02 || mean_psi > 0.98) continue;
            ++local_info;

            for (size_t i = 0; i < n; ++i) {
                const double ni = n_e[i];
                if (!is_cov_bb(k_e[i], ni)) continue;
                double eta = 0.0;
                if (is_full) {
                    const double* xi = x_eq_global + i * f;
                    for (size_t j = 0; j < f; ++j) eta += b_e[j] * xi[j];
                } else {
                    const double* xi = x + i * f;
                    for (size_t j = 0; j < f; ++j) eta += b_e[j] * tr.coordinate(xi, j);
                }
                const double psii = std::clamp(1.0 / (1.0 + std::exp(-std::clamp(eta, -12.0, 12.0))), 1e-5, 1.0 - 1e-5);
                const double rhoi = rho_e[group_inv[i]];
                const double ki = std::clamp(k_e[i], 0.0, ni);
                const double mui = ni * psii;
                const double v = std::max(ni * psii * (1.0 - psii) * (1.0 + (ni - 1.0) * rhoi), 1e-12);
                const double r_clip = std::clamp((ki - mui) / std::sqrt(v), -C_W, C_W);
                double a_t, m_t, exp_q2;
                bb_huber_moments_scalar(ni, psii, rhoi, C_W, a_t, m_t, exp_q2);
                local_sq[i] += (r_clip * r_clip) / std::max(exp_q2, 0.1);
                local_cnt[i] += 1;
            }
        }
        thread_info[static_cast<size_t>(tid)] = local_info;
    }

    size_t total_info = 0;
    for (size_t c : thread_info) total_info += c;
    if (total_info < 4) return std::vector<double>(n, 1.0);

    std::vector<double> total_sq(n, 0.0);
    std::vector<size_t> total_cnt(n, 0);
    for (int t = 0; t < n_th; ++t) {
        const double* lsq = thread_sq.data() + static_cast<size_t>(t) * n;
        const size_t* lcnt = thread_cnt.data() + static_cast<size_t>(t) * n;
        for (size_t i = 0; i < n; ++i) {
            total_sq[i] += lsq[i];
            total_cnt[i] += lcnt[i];
        }
    }

    std::vector<double> valid_vars;
    valid_vars.reserve(n);
    std::vector<double> sample_var(n, 1.0);
    for (size_t i = 0; i < n; ++i) {
        if (total_cnt[i] >= 10) {
            sample_var[i] = total_sq[i] / static_cast<double>(total_cnt[i]);
            valid_vars.push_back(sample_var[i]);
        }
    }
    if (valid_vars.size() < 4) return std::vector<double>(n, 1.0);

    const double med_v = median_vec(valid_vars);
    if (!(med_v > 0.0) || !std::isfinite(med_v)) return std::vector<double>(n, 1.0);

    std::vector<double> w(n, 1.0);
    double sum_w = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (total_cnt[i] >= 10) {
            w[i] = std::clamp(med_v / std::max(sample_var[i], 0.25 * med_v), 0.2, 2.5);
        }
        sum_w += w[i];
    }
    const double mean_w = sum_w / static_cast<double>(std::max<size_t>(n, 1));
    if (mean_w > 0.0) {
        for (double& wi : w) wi /= mean_w;
    }
    return w;
}

}  // namespace

extern "C" {

int quickmaffs_bb_huber_moments_f64(
    const double* n_ptr,
    const double* psi_ptr,
    const double* rho_ptr,
    size_t len,
    double c_huber,
    double* out_a,
    double* out_m,
    double* out_q2
) {
    if (!n_ptr || !psi_ptr || !rho_ptr || !out_a || !out_m || !out_q2) return -1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (len > 2048)
#endif
    for (size_t i = 0; i < len; ++i) {
        bb_huber_moments_scalar(n_ptr[i], psi_ptr[i], rho_ptr[i], c_huber, out_a[i], out_m[i], out_q2[i]);
    }
    return 0;
}

int quickmaffs_bb_huber_moments_ext_f64(
    const double* n_ptr,
    const double* psi_ptr,
    const double* rho_ptr,
    size_t len,
    double c_huber,
    double* out_a,
    double* out_m,
    double* out_q2,
    double* out_m_bread
) {
    if (!n_ptr || !psi_ptr || !rho_ptr || !out_a || !out_m || !out_q2 || !out_m_bread) return -1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (len > 2048)
#endif
    for (size_t i = 0; i < len; ++i) {
        double r1m, r2m, q2s;
        bb_huber_moments_ext_scalar(
            n_ptr[i], psi_ptr[i], rho_ptr[i], c_huber,
            out_a[i], out_m[i], out_q2[i], out_m_bread[i], r1m, r2m, q2s);
    }
    return 0;
}

int quickmaffs_fit_huber_bb_f64(
    const double* k_inc,
    const double* n_tot,
    const double* x,
    const double* contrast,
    const int32_t* groups,
    const int32_t* clusters,
    size_t e_count,
    size_t n,
    size_t f,
    double c_huber,
    int use_sample_weights,
    size_t max_iter,
    double tol,
    double eb_small_n_threshold,
    size_t n_threads,
    double* out_beta,
    double* out_delta_logit,
    double* out_se_logit,
    double* out_se_model_logit,
    double* out_t_stat,
    double* out_df_eff,
    double* out_p_raw,
    double* out_rho_group,
    double* out_sample_weights,
    uint8_t* out_converged,
    int32_t* out_n_iter
) {
    if (!k_inc || !n_tot || !x || !contrast || !out_beta || !out_delta_logit ||
        !out_se_logit || !out_se_model_logit || !out_t_stat || !out_df_eff || !out_p_raw) {
        return -1;
    }
    if (n == 0 || f == 0) {
        return -1;
    }
    if (std::isnan(c_huber) || c_huber <= 0.0) {
        return -1;
    }

#ifdef _OPENMP
    const int max_t = std::max(omp_get_max_threads(), 1);
    const int eff_threads = (n_threads > 0)
        ? static_cast<int>(std::min<size_t>(n_threads, static_cast<size_t>(max_t)))
        : max_t;
#else
    (void)n_threads;
    const int eff_threads = 1;
#endif

    const bool finite_c = std::isfinite(c_huber);
    constexpr double C_DISP = 2.5;
    constexpr double PRIOR_DF = 4.0;

    // Build group buckets
    size_t k_count = 1;
    std::vector<size_t> group_inv(n, 0);
    std::vector<std::vector<size_t>> group_members;
    if (!groups) {
        group_members.resize(1);
        group_members[0].resize(n);
        for (size_t i = 0; i < n; ++i) group_members[0][i] = i;
    } else {
        std::vector<int32_t> uniq(groups, groups + n);
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        k_count = std::max<size_t>(uniq.size(), 1);
        group_members.resize(k_count);
        for (size_t i = 0; i < n; ++i) {
            const size_t idx = static_cast<size_t>(
                std::lower_bound(uniq.begin(), uniq.end(), groups[i]) - uniq.begin());
            group_inv[i] = idx;
            group_members[idx].push_back(i);
        }
    }

    // Build cluster buckets (reject P < 2 even when e_count == 0)
    const bool has_clusters = (clusters != nullptr);
    size_t p_clusters = n;
    std::vector<std::vector<size_t>> cluster_members;
    if (has_clusters) {
        std::vector<int32_t> uniq(clusters, clusters + n);
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        p_clusters = uniq.size();
        if (p_clusters < 2) {
            return -2;
        }
        cluster_members.resize(p_clusters);
        for (size_t i = 0; i < n; ++i) {
            const size_t idx = static_cast<size_t>(
                std::lower_bound(uniq.begin(), uniq.end(), clusters[i]) - uniq.begin());
            cluster_members[idx].push_back(i);
        }
    }

    if (e_count == 0) {
        if (out_sample_weights) {
            std::fill(out_sample_weights, out_sample_weights + n, 1.0);
        }
        return 0;
    }

    // Global column RMS equilibration & global leverage/hat diagonal for fully covered events (nv == n fast path)
    const auto global = covered_transform(x, nullptr, n, f, contrast);
    std::vector<BbTransform> partial(e_count);
    std::vector<double> x_eq_global(n*f);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < f; ++j)
            x_eq_global[i*f+j] = global.coordinate(x+i*f, j);

    std::vector<double> all_pos(n, 1.0);
    std::vector<double> h_w_global(n, 1.0), hat_global(n, 0.0);
    {
        std::vector<std::vector<double>> q_tmp;
        compute_covered_leverage(x_eq_global.data(), nullptr, all_pos.data(), n, f, h_w_global.data(), hat_global.data(), q_tmp);
    }

    std::vector<double> beta(e_count * f, 0.0);
    std::vector<double> rho_group(e_count * k_count, 0.02);
    std::vector<double> rho_raw_group(e_count * k_count, 0.02);
    std::vector<double> nbar_group(e_count * k_count, 0.0);
    std::vector<int32_t> nvalid_group(e_count * k_count, 0);
    std::vector<uint32_t> event_nvalid(e_count, 0);
    std::vector<uint8_t> invalid_count(e_count, 0);
    std::vector<uint8_t> valid_event(e_count, 0);
    std::vector<uint8_t> is_separated(e_count, 0);
    std::vector<uint8_t> cluster_replicated(e_count, 1);
    std::vector<uint8_t> converged(e_count, 0);
    std::vector<int32_t> n_iter(e_count, 0);

    // Precompute per-event covered leverage & Firth hat diagonal for partially covered events ONLY
    // Store compactly: full_covered[e] ? global : per-event slice
    std::vector<uint8_t> full_covered(e_count, 1);
    std::vector<double> hw_mat(e_count * n, 1.0);
    std::vector<double> hat_mat(e_count * n, 0.0);

    // PASS 1: Covered-design identifiability, separation detection, empirical-logit + 3-step Quasi-BB warm-start, initial rho
#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
#endif
    {
        std::vector<double> psi_buf(n), rhs(f), xtx_e(f * f), grad(f), hess(f * f);
        std::vector<double> l(f * f), y_tmp(f), sol(f), eig_work(f * f);
        std::vector<double> x_ev_buf(n * f);
        std::vector<double> scratch_z, scratch_abs;
        std::vector<std::vector<double>> q_cols;
        scratch_z.reserve(n);
        scratch_abs.reserve(n);
        q_cols.reserve(f);

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t e = 0; e < e_count; ++e) {
            const double* k_e = k_inc + e * n;
            const double* n_e = n_tot + e * n;
            double* b_e = beta.data() + e * f;
            auto& tr = partial[e];
            double* hw_e = hw_mat.data() + e * n;
            double* hat_e = hat_mat.data() + e * n;

            size_t nv = 0;
            double sum_k_tot = 0.0;
            double sum_n_tot = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double ni = n_e[i];
                if (!std::isfinite(ni) || !std::isfinite(k_e[i]) || k_e[i] < 0 || k_e[i] > ni) {
                    invalid_count[e] = 1;
                    break;
                }
                if (!is_cov_bb(k_e[i], ni)) continue;
                ++nv;
                const double ki = std::clamp(k_e[i], 0.0, ni);
                sum_k_tot += ki;
                sum_n_tot += ni;
            }
            if (invalid_count[e]) continue;
            event_nvalid[e] = static_cast<uint32_t>(nv);

            const double* x_e = x_eq_global.data();
            if (nv == n) {
                full_covered[e] = 1;
            } else {
                full_covered[e] = 0;
                if (nv > 0) {
                    tr = covered_transform(x, n_e, n, f, contrast);
                    std::fill(x_ev_buf.begin(), x_ev_buf.end(), 0.0);
                    for (size_t i = 0; i < n; ++i) {
                        if (!is_cov_bb(k_e[i], n_e[i])) continue;
                        const double* xi = x + i * f;
                        double* xei = x_ev_buf.data() + i * f;
                        for (size_t j = 0; j < f; ++j) {
                            xei[j] = tr.coordinate(xi, j);
                        }
                    }
                    x_e = x_ev_buf.data();
                }
            }

            std::fill(xtx_e.begin(), xtx_e.end(), 0.0);
            for (size_t i = 0; i < n; ++i) {
                if (!is_cov_bb(k_e[i], n_e[i])) continue;
                const double* xi = x_e + i * f;
                for (size_t r = 0; r < f; ++r) {
                    const double xir = xi[r];
                    double* row = xtx_e.data() + r * f;
                    for (size_t c = r; c < f; ++c) row[c] += xir * xi[c];
                }
            }
            for (size_t r = 0; r < f; ++r) {
                for (size_t c = 0; c < r; ++c) xtx_e[r * f + c] = xtx_e[c * f + r];
            }

            const auto& basis = (full_covered[e] ? global : tr).basis;
            for (size_t j : basis.dropped) xtx_e[j*f+j] = nv;
            double min_eig = 0.0, max_eig = 0.0;
            if (nv >= basis.rank + 1) {
                symmetric_min_max_eig(xtx_e.data(), f, eig_work, min_eig, max_eig);
            }
            const bool gram_ok = (min_eig > 1e-8 * std::max(max_eig, 1e-12)) && (min_eig > 1e-10);
            const bool non_const = (sum_k_tot > 0.0) && (sum_k_tot < sum_n_tot);

            if (!basis.estimable || !basis.rank || nv < basis.rank + 1 || !gram_ok || !non_const) {
                valid_event[e] = 0;
                for (size_t j = 0; j < f; ++j) b_e[j] = 0.0;
                for (size_t k = 0; k < k_count; ++k) {
                    rho_raw_group[e * k_count + k] = 0.02;
                    rho_group[e * k_count + k] = 0.02;
                    nbar_group[e * k_count + k] = 0.0;
                    nvalid_group[e * k_count + k] = 0;
                }
                converged[e] = 1;
                n_iter[e] = 0;
                continue;
            }
            valid_event[e] = 1;

            if (nv == n) {
                std::copy(h_w_global.begin(), h_w_global.end(), hw_e);
                std::copy(hat_global.begin(), hat_global.end(), hat_e);
            } else {
                compute_covered_leverage(x_e, k_e, n_e, n, f, hw_e, hat_e, q_cols);
            }

            // Contrast-independent boundary separation detection on genuine two-level design columns
            bool sep = false;
            for (size_t j_col = 0; j_col < f; ++j_col) {
                double xc_min = std::numeric_limits<double>::infinity();
                double xc_max = -std::numeric_limits<double>::infinity();
                for (size_t i = 0; i < n; ++i) {
                    if (!is_cov_bb(k_e[i], n_e[i])) continue;
                    const double v = x_e[i * f + j_col];
                    xc_min = std::min(xc_min, v);
                    xc_max = std::max(xc_max, v);
                }
                const double span_j = xc_max - xc_min;
                if (!(span_j > 1e-9)) continue;
                bool two_level = true;
                size_t cnt_lo = 0, cnt_hi = 0;
                double k_lo = 0.0, n_lo = 0.0, k_hi = 0.0, n_hi = 0.0;
                const double tol_lvl = 1e-6 * span_j;
                for (size_t i = 0; i < n; ++i) {
                    const double ni = n_e[i];
                    if (!is_cov_bb(k_e[i], ni)) continue;
                    const double v = x_e[i * f + j_col];
                    const double ki = std::clamp(k_e[i], 0.0, ni);
                    if (std::abs(v - xc_min) <= tol_lvl) {
                        ++cnt_lo;
                        k_lo += ki;
                        n_lo += ni;
                    } else if (std::abs(v - xc_max) <= tol_lvl) {
                        ++cnt_hi;
                        k_hi += ki;
                        n_hi += ni;
                    } else {
                        two_level = false;
                        break;
                    }
                }
                if (!two_level) continue;
                if (std::min(cnt_lo, cnt_hi) < 2 && basis.rank > 2) continue;
                if ((n_lo > 0.0 && (k_lo == 0.0 || k_lo == n_lo)) ||
                    (n_hi > 0.0 && (k_hi == 0.0 || k_hi == n_hi))) {
                    sep = true;
                    break;
                }
            }
            is_separated[e] = sep ? 1 : 0;

            // Masked empirical-logit WLS initialization
            std::fill(hess.begin(), hess.end(), 0.0);
            std::fill(rhs.begin(), rhs.end(), 0.0);
            for (size_t i = 0; i < n; ++i) {
                const double ni = n_e[i];
                if (!is_cov_bb(k_e[i], ni)) continue;
                const double ki = std::clamp(k_e[i], 0.0, ni);
                const double p0 = (ki + 0.5) / (ni + 1.0);
                const double y_log = std::log(p0 / (1.0 - p0));
                const double w0 = std::min(ni, 50.0);
                const double* xi = x_e + i * f;
                for (size_t r = 0; r < f; ++r) {
                    const double wxr = w0 * xi[r];
                    rhs[r] += wxr * y_log;
                    double* hr = hess.data() + r * f;
                    for (size_t c = r; c < f; ++c) hr[c] += wxr * xi[c];
                }
            }
            for (size_t r = 0; r < f; ++r) {
                for (size_t c = 0; c < r; ++c) hess[r * f + c] = hess[c * f + r];
            }
            solve_spd_with_ridge(hess.data(), rhs.data(), f, 1e-4, l, y_tmp, sol);
            for (size_t j = 0; j < f; ++j) b_e[j] = sol[j];

            // 3-step mean-unbiased unclipped Quasi-BB(rho=0.05) IRLS warm-start
            // (eliminates depth-dependent Jensen bias of (k+0.5)/(n+1) before initial rho estimation!)
            for (int ws = 0; ws < 3; ++ws) {
                std::fill(grad.begin(), grad.end(), 0.0);
                std::fill(hess.begin(), hess.end(), 0.0);
                for (size_t i = 0; i < n; ++i) {
                    const double ni = n_e[i];
                    if (!is_cov_bb(k_e[i], ni)) continue;
                    const double* xi = x_e + i * f;
                    double eta = 0.0;
                    for (size_t j = 0; j < f; ++j) eta += b_e[j] * xi[j];
                    eta = std::clamp(eta, -10.0, 10.0);
                    const double psii = 1.0 / (1.0 + std::exp(-eta));
                    const double ki = std::clamp(k_e[i], 0.0, ni);
                    const double disp0 = 1.0 + (ni - 1.0) * 0.05;
                    const double hwi = hw_e[i];
                    double g_sc = hwi * (ki - ni * psii) / disp0;
                    double bwi = hwi * (ni * psii * (1.0 - psii)) / disp0;
                    if (is_separated[e]) {
                        g_sc += (hat_e[i] / disp0) * (0.5 - psii);
                        bwi += (hat_e[i] * psii * (1.0 - psii)) / disp0;
                    }
                    for (size_t r = 0; r < f; ++r) {
                        const double xir = xi[r];
                        grad[r] += g_sc * xir;
                        const double bwr = bwi * xir;
                        double* hr = hess.data() + r * f;
                        for (size_t c = r; c < f; ++c) hr[c] += bwr * xi[c];
                    }
                }
                for (size_t r = 0; r < f; ++r) {
                    for (size_t c = 0; c < r; ++c) hess[r * f + c] = hess[c * f + r];
                }
                solve_spd_with_ridge(hess.data(), grad.data(), f, 1e-6, l, y_tmp, sol);
                double max_step = predictor_step(x_e, n, sol);
                if (max_step > 2.0) {
                    const double sc = 2.0 / max_step;
                    for (double& d : sol) d *= sc;
                }
                for (size_t j = 0; j < f; ++j) b_e[j] = b_e[j] + sol[j];
            }

            for (size_t i = 0; i < n; ++i) {
                if (!is_cov_bb(k_e[i], n_e[i])) {
                    psi_buf[i] = 0.5;
                    continue;
                }
                const double* xi = x_e + i * f;
                double eta = 0.0;
                for (size_t j = 0; j < f; ++j) eta += b_e[j] * xi[j];
                psi_buf[i] = 1.0 / (1.0 + std::exp(-std::clamp(eta, -12.0, 12.0)));
            }

            estimate_event_group_rho(
                k_e, n_e, psi_buf.data(), group_members, (full_covered[e] ? global : tr).basis.rank, C_DISP,
                rho_raw_group.data() + e * k_count,
                nbar_group.data() + e * k_count,
                nvalid_group.data() + e * k_count,
                scratch_z, scratch_abs
            );
        }
    }
    rho_group = rho_raw_group;
    apply_eb_rho_moderation(rho_group, nbar_group, nvalid_group, valid_event, e_count, k_count, group_members, PRIOR_DF);

    // PASS 2: Optional sample-level quality weights
    std::vector<double> sample_w =
        use_sample_weights
            ? compute_sample_weights_bb_omp(k_inc, n_tot, x, x_eq_global.data(), full_covered, partial,
                                            beta, rho_group, valid_event, group_inv,
                                            e_count, n, f, k_count, eff_threads)
            : std::vector<double>(n, 1.0);

    // PASS 3: Fisher-consistent Huberized Logistic-BB IRLS (with exact BB bread sensitivity m_bread!)
    auto run_irls_phase = [&](size_t iter_start, size_t iter_end) {
#ifdef _OPENMP
        #pragma omp parallel num_threads(eff_threads)
#endif
        {
            std::vector<double> grad(f), hess(f * f), l(f * f), y_tmp(f), delta(f), x_ev_buf(n * f);

#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 16)
#endif
            for (size_t e = 0; e < e_count; ++e) {
                if (converged[e] || !valid_event[e]) continue;
                const double* k_e = k_inc + e * n;
                const double* n_e = n_tot + e * n;
                const double* hw_e = hw_mat.data() + e * n;
                const double* hat_e = hat_mat.data() + e * n;
                double* b_e = beta.data() + e * f;
                const auto& tr = partial[e];
                const double* rho_e = rho_group.data() + e * k_count;

                const double* x_e = x_eq_global.data();
                if (!full_covered[e]) {
                    for (size_t i = 0; i < n; ++i) {
                        const double* xi = x + i * f;
                        double* xei = x_ev_buf.data() + i * f;
                        for (size_t j = 0; j < f; ++j) xei[j] = n_e[i] > 0. ? tr.coordinate(xi, j) : 0.;
                    }
                    x_e = x_ev_buf.data();
                }

                // Normalize sample_w strictly over covered samples so zero-coverage rows NEVER leak into weights
                double sw_cov_sum = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    if (is_cov_bb(k_e[i], n_e[i])) sw_cov_sum += sample_w[i];
                }
                const double sw_norm = (sw_cov_sum > 0.0)
                    ? (static_cast<double>(event_nvalid[e]) / sw_cov_sum)
                    : 1.0;

                for (size_t it = iter_start; it <= iter_end; ++it) {
                    std::fill(grad.begin(), grad.end(), 0.0);
                    std::fill(hess.begin(), hess.end(), 0.0);
                    double max_abs_eta = 0.0;

                    for (size_t i = 0; i < n; ++i) {
                        const double ni = n_e[i];
                        if (!is_cov_bb(k_e[i], ni)) continue;

                        const double* xi = x_e + i * f;
                        double eta = 0.0;
                        for (size_t j = 0; j < f; ++j) eta += b_e[j] * xi[j];
                        max_abs_eta = std::max(max_abs_eta, std::abs(eta));
                        eta = std::clamp(eta, -12.0, 12.0);
                        const double psii = 1.0 / (1.0 + std::exp(-eta));
                        const double psi_1m = psii * (1.0 - psii);
                        const double rhoi = rho_e[group_inv[i]];
                        const double disp_fac = 1.0 + (ni - 1.0) * rhoi;
                        const double v_bb = std::max(ni * psi_1m * disp_fac, 1e-18);
                        const double sd_bb = std::sqrt(v_bb);
                        const double ki = std::clamp(k_e[i], 0.0, ni);
                        const double r_bb = (ki - ni * psii) / sd_bb;

                        double psi_adj, m_bread_val;
                        if (finite_c) {
                            double a_i, m_i, q2_i, mb_i, r1m_i, r2m_i, q2s_i;
                            bb_huber_moments_ext_scalar(ni, psii, rhoi, c_huber, a_i, m_i, q2_i, mb_i, r1m_i, r2m_i, q2s_i);
                            psi_adj = std::clamp(r_bb, -c_huber, c_huber) - a_i;
                            m_bread_val = std::max(mb_i, 1e-8);
                        } else {
                            psi_adj = r_bb;
                            m_bread_val = 1.0;
                        }

                        const double info_base = (ni * psi_1m) / disp_fac;
                        const double swi = (sample_w[i] * sw_norm) * hw_e[i];
                        double g_sc = swi * std::sqrt(info_base) * psi_adj;
                        double bwi = swi * info_base * m_bread_val;

                        if (is_separated[e]) {
                            g_sc += (hat_e[i] / disp_fac) * (0.5 - psii);
                            bwi += (hat_e[i] * psi_1m) / disp_fac;
                        }

                        for (size_t r = 0; r < f; ++r) {
                            const double xir = xi[r];
                            grad[r] += g_sc * xir;
                            const double bwr = bwi * xir;
                            double* h_row = hess.data() + r * f;
                            for (size_t c = r; c < f; ++c) h_row[c] += bwr * xi[c];
                        }
                    }
                    if (!is_separated[e] && max_abs_eta > 8.5) {
                        // Quasi-complete separation on general covariate design -> activate Firth stabilization in-place!
                        is_separated[e] = 1;
                        for (size_t i = 0; i < n; ++i) {
                            const double ni = n_e[i];
                            if (!is_cov_bb(k_e[i], ni)) continue;
                            const double* xi = x_e + i * f;
                            double eta = 0.0;
                            for (size_t j = 0; j < f; ++j) eta += b_e[j] * xi[j];
                            eta = std::clamp(eta, -12.0, 12.0);
                            const double psii = 1.0 / (1.0 + std::exp(-eta));
                            const double psi_1m = psii * (1.0 - psii);
                            const double disp_fac = 1.0 + (ni - 1.0) * rho_e[group_inv[i]];
                            const double g_f = (hat_e[i] / disp_fac) * (0.5 - psii);
                            const double bw_f = (hat_e[i] * psi_1m) / disp_fac;
                            for (size_t r = 0; r < f; ++r) {
                                const double xir = xi[r];
                                grad[r] += g_f * xir;
                                const double bwr = bw_f * xir;
                                double* h_row = hess.data() + r * f;
                                for (size_t c = r; c < f; ++c) h_row[c] += bwr * xi[c];
                            }
                        }
                    }
                    for (size_t r = 0; r < f; ++r) {
                        for (size_t c = 0; c < r; ++c) hess[r * f + c] = hess[c * f + r];
                    }

                    solve_spd_with_ridge(hess.data(), grad.data(), f, 1e-8, l, y_tmp, delta);
                    const double max_app = predictor_step(x_e, n, delta);
                    const double damping = 2.0 / std::max(2.0, max_app);
                    for (size_t j = 0; j < f; ++j) b_e[j] += damping * delta[j];
                    n_iter[e] = static_cast<int32_t>(it);
                    if (max_app < tol) {
                        converged[e] = 1;
                        break;
                    }
                }
            }
        }
    };

    auto refresh_rho = [&](double damp) {
        std::vector<double> rho_prev = rho_group;
#ifdef _OPENMP
        #pragma omp parallel num_threads(eff_threads)
#endif
        {
            std::vector<double> psi_buf(n), scratch_z, scratch_abs;
            scratch_z.reserve(n);
            scratch_abs.reserve(n);

#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t e = 0; e < e_count; ++e) {
                if (!valid_event[e]) continue;
                const double* k_e = k_inc + e * n;
                const double* n_e = n_tot + e * n;
                const double* b_e = beta.data() + e * f;
                const auto& tr = partial[e];
                const bool is_full = (full_covered[e] != 0);
                for (size_t i = 0; i < n; ++i) {
                    if (!is_cov_bb(k_e[i], n_e[i])) {
                        psi_buf[i] = 0.5;
                        continue;
                    }
                    double eta = 0.0;
                    if (is_full) {
                        const double* xi = x_eq_global.data() + i * f;
                        for (size_t j = 0; j < f; ++j) eta += b_e[j] * xi[j];
                    } else {
                        const double* xi = x + i * f;
                        for (size_t j = 0; j < f; ++j) eta += b_e[j] * tr.coordinate(xi, j);
                    }
                    psi_buf[i] = 1.0 / (1.0 + std::exp(-std::clamp(eta, -12.0, 12.0)));
                }
                estimate_event_group_rho(
                    k_e, n_e, psi_buf.data(), group_members, (full_covered[e] ? global : tr).basis.rank, C_DISP,
                    rho_raw_group.data() + e * k_count,
                    nbar_group.data() + e * k_count,
                    nvalid_group.data() + e * k_count,
                    scratch_z, scratch_abs
                );
            }
        }
        rho_group = rho_raw_group;
        apply_eb_rho_moderation(rho_group, nbar_group, nvalid_group, valid_event, e_count, k_count, group_members, PRIOR_DF);
        if (damp < 1.0) {
            const double w_old = 1.0 - damp;
            for (size_t idx = 0; idx < rho_group.size(); ++idx) {
                const double l_d = w_old * logit_clamped(rho_prev[idx], 1e-6, 1.0 - 1e-6) +
                                   damp * logit_clamped(rho_group[idx], 1e-6, 1.0 - 1e-6);
                rho_group[idx] = std::clamp(1.0 / (1.0 + std::exp(-l_d)), 1e-4, 0.95);
            }
        }
    };

    const size_t first_end = std::min<size_t>(max_iter, 5);
    if (first_end >= 1) run_irls_phase(1, first_end);

    if (max_iter >= 6) {
        refresh_rho(0.5);
        if (use_sample_weights) {
            sample_w = compute_sample_weights_bb_omp(k_inc, n_tot, x, x_eq_global.data(), full_covered, partial,
                                                     beta, rho_group, valid_event, group_inv,
                                                     e_count, n, f, k_count, eff_threads);
        }
        for (size_t e = 0; e < e_count; ++e) {
            if (valid_event[e]) converged[e] = 0;
        }
        const size_t second_end = std::min<size_t>(max_iter, 11);
        run_irls_phase(6, second_end);
    }

    if (max_iter >= 12) {
        refresh_rho(0.5);
        for (size_t e = 0; e < e_count; ++e) {
            if (valid_event[e]) converged[e] = 0;
        }
        const size_t third_end = std::min<size_t>(max_iter, 16);
        run_irls_phase(12, third_end);
    }

    if (max_iter >= 17) {
        refresh_rho(0.5);
        for (size_t e = 0; e < e_count; ++e) {
            if (valid_event[e]) converged[e] = 0;
        }
        // Final IRLS polish phase at fixed final rho_group guarantees sum_i u_i x_i = 0!
        run_irls_phase(17, max_iter);
    }

    // PASS 4: Exact Bread, Full Model Sandwich, Full (F+K)x(F+K) Schur-Complement Stefanski-Boos & CR2/HC3 with Trace-Ratio df
    std::vector<double> var_sand(e_count, 0.0), model_var_raw(e_count, 1e-18), df_eff(e_count, 1.0);

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads)
#endif
    {
        std::vector<double> u_sc(n), bw(n), mw(n), sw_eff(n), psi_buf(n), r1m_buf(n), xv_buf(n), u_joint(n), psi_rho_buf(n);
        std::vector<double> hess(f * f), l(f * f), linv(f * f), b_inv(f * f), v_e(f), v_tilde(f), g_p(f);
        std::vector<double> x_ev_buf(n * f);
        std::vector<double> a_tilde(f * f), a_tilde_t(f * f), aug_m(f * f), aug_b(f);
        std::vector<double> a_bp_all(k_count * f), a_pb_k(f), s_k_vec(k_count);
        std::vector<size_t> m_k_vec(k_count);
        std::vector<double> g_sum(f * f), bg_mat(f * f);
        std::vector<double> eig_work(f * f), eig_h(f), u_h(f * f), b_half(f * f), h_half(f * f);
        std::vector<double> m_p(f * f), tmp_f(f * f), s_p_mat(f * f), lam_p(f), q_p(f * f);
        std::vector<double> v_w(f), v_sb(f), bg_p(f), vt(f), vsb_t(f), bg_t(f), b_t(f), b_p(f);
        std::vector<double> cl_psi_k(k_count);

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t e = 0; e < e_count; ++e) {
            if (!valid_event[e]) continue;
            const double* k_e = k_inc + e * n;
            const double* n_e = n_tot + e * n;
            const double* hw_e = hw_mat.data() + e * n;
            const double* hat_e = hat_mat.data() + e * n;
            const double* b_e = beta.data() + e * f;
            const auto& tr = partial[e];
            const double* rho_e = rho_group.data() + e * k_count;
            const double* rho_raw_e = rho_raw_group.data() + e * k_count;

            const double* x_e = x_eq_global.data();
            const double* c_e = global.contrast.data();
            if (!full_covered[e]) {
                for (size_t i = 0; i < n; ++i) {
                    const double* xi = x + i * f;
                    double* xei = x_ev_buf.data() + i * f;
                    for (size_t j = 0; j < f; ++j) xei[j] = n_e[i] > 0. ? tr.coordinate(xi, j) : 0.;
                }
                x_e = x_ev_buf.data();
                c_e = tr.contrast.data();
            }

            double sw_cov_sum = 0.0;
            for (size_t i = 0; i < n; ++i) {
                if (is_cov_bb(k_e[i], n_e[i])) sw_cov_sum += sample_w[i];
            }
            const double sw_norm = (sw_cov_sum > 0.0)
                ? (static_cast<double>(event_nvalid[e]) / sw_cov_sum)
                : 1.0;

            std::fill(hess.begin(), hess.end(), 0.0);

            for (size_t i = 0; i < n; ++i) {
                const double ni = n_e[i];
                if (!is_cov_bb(k_e[i], ni)) {
                    u_sc[i] = 0.0;
                    bw[i] = 0.0;
                    mw[i] = 0.0;
                    sw_eff[i] = 0.0;
                    psi_buf[i] = 0.5;
                    r1m_buf[i] = 0.0;
                    psi_rho_buf[i] = 0.0;
                    continue;
                }
                const double* xi = x_e + i * f;
                double eta = 0.0;
                for (size_t j = 0; j < f; ++j) eta += b_e[j] * xi[j];
                eta = std::clamp(eta, -12.0, 12.0);
                const double psii = 1.0 / (1.0 + std::exp(-eta));
                psi_buf[i] = psii;
                const double psi_1m = psii * (1.0 - psii);
                const double rhoi = rho_e[group_inv[i]];
                const double disp_fac = 1.0 + (ni - 1.0) * rhoi;
                const double v_bb = std::max(ni * psi_1m * disp_fac, 1e-18);
                const double sd_bb = std::sqrt(v_bb);
                const double ki = std::clamp(k_e[i], 0.0, ni);
                const double r_bb = (ki - ni * psii) / sd_bb;

                double psi_adj, m_bread_val, var_psi, r1m_i = 0.0;
                if (finite_c) {
                    double a_i, m_i, q2_i, mb_i, r2m_i, q2s_i;
                    bb_huber_moments_ext_scalar(ni, psii, rhoi, c_huber, a_i, m_i, q2_i, mb_i, r1m_i, r2m_i, q2s_i);
                    psi_adj = std::clamp(r_bb, -c_huber, c_huber) - a_i;
                    m_bread_val = std::max(mb_i, 1e-8);
                    var_psi = std::max(q2_i - a_i * a_i, 1e-12);
                } else {
                    psi_adj = r_bb;
                    m_bread_val = 1.0;
                    var_psi = 1.0;
                }
                r1m_buf[i] = r1m_i;

                const double info_base = (ni * psi_1m) / disp_fac;
                const double swi = (sample_w[i] * sw_norm) * hw_e[i];
                sw_eff[i] = swi;
                double usc_i = swi * std::sqrt(info_base) * psi_adj;
                double bwi = swi * info_base * m_bread_val;
                double mwi = (swi * swi) * info_base * var_psi;

                if (is_separated[e]) {
                    const double b_firth = (hat_e[i] * psi_1m) / disp_fac;
                    usc_i += (hat_e[i] / disp_fac) * (0.5 - psii);
                    bwi += b_firth;
                    mwi += b_firth;
                }
                u_sc[i] = usc_i;
                bw[i] = bwi;
                mw[i] = mwi;

                for (size_t r = 0; r < f; ++r) {
                    const double bwr = bwi * xi[r];
                    double* h_row = hess.data() + r * f;
                    for (size_t c = r; c < f; ++c) h_row[c] += bwr * xi[c];
                }
            }
            for (size_t r = 0; r < f; ++r) {
                for (size_t c = 0; c < r; ++c) hess[r * f + c] = hess[c * f + r];
            }

            invert_spd_with_ridge(hess.data(), f, 1e-8, l, linv, b_inv);
            for (size_t r = 0; r < f; ++r) {
                double sum = 0.0;
                for (size_t c = 0; c < f; ++c) sum += b_inv[r * f + c] * c_e[c];
                v_e[r] = sum;
            }
            // Full M-estimator model sandwich: v_e^T (sum_i mw[i] x_i x_i^T) v_e where mw[i] uses (q2 - a^2)!
            double mvar = 0.0;
            for (size_t i = 0; i < n; ++i) {
                if (bw[i] <= 0.0) {
                    xv_buf[i] = 0.0;
                    continue;
                }
                const double* xi = x_e + i * f;
                double xvi = 0.0;
                for (size_t r = 0; r < f; ++r) xvi += xi[r] * v_e[r];
                xv_buf[i] = xvi;
                mvar += mw[i] * xvi * xvi;
            }
            model_var_raw[e] = std::max(mvar, 1e-18);

            // Full (F+K)x(F+K) block Schur-complement Stefanski-Boos joint M-estimation influence:
            //   A_tilde = A_bb - sum_k s_k * A_{beta,rho_k} * A_{rho_k,beta}
            //   A_tilde^T v_tilde = c_e
            //   u_joint_i = (v_tilde^T x_i) u_sc_i - (s_k * (v_tilde^T A_{beta,rho_k}) / m_k) * psi_{rho,i}
            bool sb_active = false;
            if (finite_c && !is_separated[e]) {
                a_tilde = hess;
                for (size_t r = 0; r < f; ++r) a_tilde[r * f + r] += 1e-8;
                std::fill(s_k_vec.begin(), s_k_vec.end(), 0.0);
                std::fill(m_k_vec.begin(), m_k_vec.end(), 0);
                std::fill(psi_rho_buf.begin(), psi_rho_buf.end(), 0.0);

                size_t k_act_sb = 0;
                for (size_t k = 0; k < k_count; ++k) {
                    size_t mk_chk = 0;
                    for (size_t i : group_members[k]) {
                        if (n_e[i] > 1.0 && is_cov_bb(k_e[i], n_e[i])) ++mk_chk;
                    }
                    m_k_vec[k] = mk_chk;
                    if (mk_chk >= 1) ++k_act_sb;
                }

                for (size_t k = 0; k < k_count; ++k) {
                    const auto& idxs = group_members[k];
                    double* abp_k = a_bp_all.data() + k * f;
                    std::fill(abp_k, abp_k + f, 0.0);

                    const size_t m_k = m_k_vec[k];
                    if (m_k < 2) continue;

                    std::fill(a_pb_k.begin(), a_pb_k.end(), 0.0);
                    const double rk0 = rho_e[k];
                    const double dr = std::max(1e-3 * rk0, 2e-5);
                    const double r_hi = std::min(rk0 + dr, 0.96);
                    const double r_lo = std::max(rk0 - dr, 1e-6);
                    const double inv_d2 = 1.0 / std::max(r_hi - r_lo, 1e-12);

                    const size_t dof_sub = (k_act_sb <= 1) ? std::min<size_t>((full_covered[e] ? global : tr).basis.rank, m_k - 1) : 1;
                    const double df_scale = (m_k > dof_sub)
                        ? (static_cast<double>(m_k) / static_cast<double>(m_k - dof_sub))
                        : 1.0;

                    double sum_hpp = 0.0;
                    double sum_psi_rho = 0.0;

                    for (size_t i : idxs) {
                        const double ni = n_e[i];
                        if (!is_cov_bb(k_e[i], ni)) continue;
                        const double psii = psi_buf[i];
                        const double psi_1m = psii * (1.0 - psii);
                        const double* xi = x_e + i * f;
                        const double disp0 = 1.0 + (ni - 1.0) * rk0;
                        const double g_i = std::sqrt(std::max((ni * psi_1m) / disp0, 1e-300));

                        // A_{beta, rho_k} = -E[d/drho u_{beta,i}] (includes prefactor & residual scaling!)
                        double a_hi, m_tmp, q2_tmp, a_lo;
                        bb_huber_moments_scalar(ni, psii, r_hi, c_huber, a_hi, m_tmp, q2_tmp);
                        bb_huber_moments_scalar(ni, psii, r_lo, c_huber, a_lo, m_tmp, q2_tmp);
                        const double da_drho = (a_hi - a_lo) * inv_d2;
                        const double abp_sc = sw_eff[i] * g_i *
                                              (((ni - 1.0) / (2.0 * disp0)) * r1m_buf[i] + da_drho);
                        for (size_t r = 0; r < f; ++r) abp_k[r] += abp_sc * xi[r];

                        if (!(ni > 1.0)) continue;
                        const double ki = std::clamp(k_e[i], 0.0, ni);
                        const double ci = disp_c_eff_bb(ni, psii, C_DISP);
                        double a_d, m_d, q2_d, mb_d, r1m_d, r2m_d, q2s_d;
                        bb_huber_moments_ext_scalar(ni, psii, rk0, ci, a_d, m_d, q2_d, mb_d, r1m_d, r2m_d, q2s_d);

                        double q2_hi, q2_lo;
                        bb_huber_moments_scalar(ni, psii, r_hi, ci, a_hi, m_tmp, q2_hi);
                        bb_huber_moments_scalar(ni, psii, r_lo, ci, a_lo, m_tmp, q2_lo);
                        const double dq2_drho = (q2_hi - q2_lo) * inv_d2;
                        sum_hpp += df_scale * ((ni - 1.0) / disp0) * r2m_d + dq2_drho;

                        // Exact A_{rho_k, beta}: -E[d/deta psi_{rho,i}] = df_scale * q2s_d - (df_scale - 1) * dq2_deta
                        double dq2_deta = 0.0;
                        if (df_scale > 1.000001) {
                            const double eta_i = std::log(psii / (1.0 - psii));
                            const double p_ep = 1.0 / (1.0 + std::exp(-(eta_i + 1e-4)));
                            const double p_em = 1.0 / (1.0 + std::exp(-(eta_i - 1e-4)));
                            double qe_hi, qe_lo;
                            bb_huber_moments_scalar(ni, p_ep, rk0, ci, a_hi, m_tmp, qe_hi);
                            bb_huber_moments_scalar(ni, p_em, rk0, ci, a_lo, m_tmp, qe_lo);
                            dq2_deta = (qe_hi - qe_lo) / 2e-4;
                        }
                        const double apb_sc = df_scale * q2s_d - (df_scale - 1.0) * dq2_deta;
                        for (size_t r = 0; r < f; ++r) a_pb_k[r] += apb_sc * xi[r];

                        const double vk = std::max(ni * psi_1m * disp0, 1e-18);
                        const double rk_d = std::clamp((ki - ni * psii) / std::sqrt(vk), -ci, ci);
                        const double pr_i = df_scale * (rk_d * rk_d) - q2_d;
                        psi_rho_buf[i] = pr_i;
                        sum_psi_rho += pr_i;
                    }

                    const double inv_mk = 1.0 / static_cast<double>(m_k);
                    const double h_pp = sum_hpp * inv_mk;
                    const double mean_pr = sum_psi_rho * inv_mk;
                    for (size_t i : idxs) {
                        if (n_e[i] > 1.0 && is_cov_bb(k_e[i], n_e[i])) psi_rho_buf[i] -= mean_pr;
                    }
                    for (size_t r = 0; r < f; ++r) a_pb_k[r] *= inv_mk;

                    const double w_prior = (m_k < 100 && PRIOR_DF > 0.0)
                        ? (PRIOR_DF / (PRIOR_DF + std::max(static_cast<double>(m_k) - 1.0, 0.0)))
                        : 0.0;
                    const double r_raw = rho_raw_e[k];
                    const bool bnd_ok = (r_raw > 1.05e-4) && (r_raw < 0.949) && (h_pp > 1e-8);
                    double alpha_eb = 1.0 - w_prior;
                    if (bnd_ok && w_prior > 0.0) {
                        // Logit-scale EB chain-rule factor d(rho_post)/d(rho_raw)
                        const double jac_ratio = (rk0 * (1.0 - rk0)) / std::max(r_raw * (1.0 - r_raw), 1e-8);
                        alpha_eb *= std::clamp(jac_ratio, 0.1, 10.0);
                    }
                    const double s_k = bnd_ok ? (alpha_eb / h_pp) : 0.0;
                    s_k_vec[k] = s_k;
                    if (s_k > 0.0) {
                        for (size_t r = 0; r < f; ++r) {
                            const double sabp = s_k * abp_k[r];
                            double* row = a_tilde.data() + r * f;
                            for (size_t c = 0; c < f; ++c) row[c] -= sabp * a_pb_k[c];
                        }
                    }
                }

                for (size_t r = 0; r < f; ++r) {
                    for (size_t c = 0; c < f; ++c) a_tilde_t[r * f + c] = a_tilde[c * f + r];
                }
                bool solved = solve_linear_pp(a_tilde_t.data(), c_e, f, aug_m, aug_b, v_tilde);
                if (solved) {
                    double nv_e = 0.0, nv_t = 0.0;
                    for (size_t r = 0; r < f; ++r) {
                        nv_e += v_e[r] * v_e[r];
                        nv_t += v_tilde[r] * v_tilde[r];
                    }
                    if (nv_t > 100.0 * std::max(nv_e, 1e-24)) solved = false;
                }
                if (solved) {
                    sb_active = true;
                    if (!has_clusters) {
                        for (size_t i = 0; i < n; ++i) {
                            if (bw[i] <= 0.0) {
                                u_joint[i] = 0.0;
                                continue;
                            }
                            const double* xi = x_e + i * f;
                            double xvt = 0.0;
                            for (size_t r = 0; r < f; ++r) xvt += xi[r] * v_tilde[r];
                            u_joint[i] = u_sc[i] * xvt;
                        }
                        for (size_t k = 0; k < k_count; ++k) {
                            const double s_k = s_k_vec[k];
                            if (s_k <= 0.0 || m_k_vec[k] < 2) continue;
                            const auto& idxs = group_members[k];
                            const double* abp_k = a_bp_all.data() + k * f;
                            double v_dot_abp = 0.0;
                            for (size_t r = 0; r < f; ++r) v_dot_abp += v_tilde[r] * abp_k[r];
                            const double coef = (-s_k * v_dot_abp) / static_cast<double>(m_k_vec[k]);
                            for (size_t i : idxs) {
                                if (n_e[i] > 1.0 && is_cov_bb(k_e[i], n_e[i])) {
                                    u_joint[i] += coef * psi_rho_buf[i];
                                }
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
                symmetric_eigh(hess.data(), f, eig_work, eig_h, u_h);
                double d_max_u = 0.0;
                for (size_t j = 0; j < f; ++j) d_max_u = std::max(d_max_u, eig_h[j]);
                bool rep_u = (d_max_u > 1e-30) && std::isfinite(d_max_u);
                const double tol_rank_u = 1e-12 * d_max_u;
                if (rep_u) {
                    double c_norm2 = 0.0, c_null2 = 0.0;
                    for (size_t r = 0; r < f; ++r) c_norm2 += c_e[r] * c_e[r];
                    for (size_t j = 0; j < f; ++j) {
                        if (eig_h[j] <= tol_rank_u) {
                            double proj = 0.0;
                            for (size_t r = 0; r < f; ++r) proj += u_h[r * f + j] * c_e[r];
                            c_null2 += proj * proj;
                        }
                    }
                    if (c_null2 > 1e-8 * std::max(c_norm2, 1e-30)) rep_u = false;
                }

                double sum_d = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    if (bw[i] > 0.0) sum_d += bw[i] * xv_buf[i] * xv_buf[i];
                }
                const double d_thresh = 1e-4 * std::max(sum_d, 1e-30);
                size_t n_sig_d = 0;
                bool has_unit_lev = false;

                double sum_z2 = 0.0, tr_k = 0.0, diag_corr = 0.0;
                std::fill(g_sum.begin(), g_sum.end(), 0.0);
                for (size_t i = 0; i < n; ++i) {
                    if (bw[i] <= 0.0) continue;
                    const double* xi = x_e + i * f;
                    const double xvi = xv_buf[i];
                    double qform = 0.0;
                    for (size_t r = 0; r < f; ++r) {
                        const double xir = xi[r];
                        double bxr = 0.0;
                        const double* b_row = b_inv.data() + r * f;
                        for (size_t c = 0; c < f; ++c) bxr += b_row[c] * xi[c];
                        qform += xir * bxr;
                    }
                    const double h_raw = std::clamp(bw[i] * qform, 0.0, 1.0);
                    const double d_i = bw[i] * xvi * xvi;
                    if (d_i > d_thresh) {
                        ++n_sig_d;
                        if (h_raw >= 1.0 - 1e-6) has_unit_lev = true;
                    }

                    const double h_cap = std::min(h_raw, 0.95);
                    const double denom = std::max(1.0 - h_cap, 0.1);
                    const double z_i = u_joint[i] / denom;
                    sum_z2 += z_i * z_i;

                    if (d_i > 1e-30) {
                        const double a_i_sq = 1.0 / (denom * denom);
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
                if (!rep_u || has_unit_lev || n_sig_d < 2) {
                    cluster_replicated[e] = 0;
                    var_sand[e] = 1e12;
                    df_eff[e] = 1.0;
                } else {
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
                    double vs = std::max(sum_z2, 1e-6 * model_var_raw[e]);
                    if (is_separated[e]) vs = std::max(vs, model_var_raw[e]);
                    var_sand[e] = vs;
                    const double max_df = std::max(static_cast<double>(event_nvalid[e]) - (full_covered[e] ? global : tr).basis.rank, 1.0);
                    const double df_raw = (tr_k > 1e-30) ? ((tr_k * tr_k) / tr_k2) : 1.0;
                    df_eff[e] = std::clamp(df_raw, 1.0, max_df);
                }
            } else {
                // Exact O(P F^2 + F^3) Full-Matrix Bell-McCaffrey CR2 + Pustejovsky-Tipton df_BM
                // + Exact Contrast-Specific Independent-Cluster Replication Guard!
                symmetric_eigh(hess.data(), f, eig_work, eig_h, u_h);
                double d_max = 0.0;
                for (size_t j = 0; j < f; ++j) d_max = std::max(d_max, eig_h[j]);
                bool replicated = (d_max > 1e-30) && std::isfinite(d_max);
                const double tol_rank = 1e-12 * d_max;
                if (replicated) {
                    double c_norm2 = 0.0, c_null2 = 0.0;
                    for (size_t r = 0; r < f; ++r) c_norm2 += c_e[r] * c_e[r];
                    for (size_t j = 0; j < f; ++j) {
                        if (eig_h[j] <= tol_rank) {
                            double proj = 0.0;
                            for (size_t r = 0; r < f; ++r) proj += u_h[r * f + j] * c_e[r];
                            c_null2 += proj * proj;
                        }
                    }
                    if (c_null2 > 1e-8 * std::max(c_norm2, 1e-30)) replicated = false;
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
                            vw_r += bh_row[c] * c_e[c];
                            if (sb_active) vsb_r += hh_row[c] * v_tilde[c];
                        }
                        v_w[r] = vw_r;
                        v_sb[r] = sb_active ? vsb_r : vw_r;
                        v_norm2 += vw_r * vw_r;
                    }
                    if (!(v_norm2 > 1e-30)) replicated = false;
                }

                double sum_z2 = 0.0, tr_k = 0.0, sum_ab2 = 0.0, sum_ab_b2 = 0.0;
                size_t n_active_cl = 0;
                size_t n_cov_cl = 0;
                std::fill(g_sum.begin(), g_sum.end(), 0.0);

                if (replicated) {
                    for (size_t p_idx = 0; p_idx < p_clusters; ++p_idx) {
                        const auto& members = cluster_members[p_idx];
                        std::fill(m_p.begin(), m_p.end(), 0.0);
                        std::fill(g_p.begin(), g_p.end(), 0.0);
                        if (sb_active) std::fill(cl_psi_k.begin(), cl_psi_k.end(), 0.0);
                        bool has_cov = false;
                        for (size_t i : members) {
                            const double bwi = bw[i];
                            if (bwi <= 0.0) continue;
                            has_cov = true;
                            const double* xi = x_e + i * f;
                            const double usi = u_sc[i];
                            for (size_t r = 0; r < f; ++r) {
                                const double bwr = bwi * xi[r];
                                double* mr = m_p.data() + r * f;
                                for (size_t c = r; c < f; ++c) mr[c] += bwr * xi[c];
                                g_p[r] += usi * xi[r];
                            }
                            if (sb_active && n_e[i] > 1.0 && is_cov_bb(k_e[i], n_e[i])) {
                                const size_t gk = group_inv[i];
                                if (s_k_vec[gk] > 0.0 && m_k_vec[gk] >= 2) cl_psi_k[gk] += psi_rho_buf[i];
                            }
                        }
                        if (!has_cov) continue;
                        ++n_cov_cl;
                        if (sb_active) {
                            for (size_t k = 0; k < k_count; ++k) {
                                if (s_k_vec[k] > 0.0 && m_k_vec[k] >= 2 && cl_psi_k[k] != 0.0) {
                                    const double fac = -(s_k_vec[k] / static_cast<double>(m_k_vec[k])) * cl_psi_k[k];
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
                            if (lam_p[j] > 0.0) cl_info += lam_p[j] * vtj * vtj;
                        }
                        if (proj_unit_sq > 1e-8 * v_norm2) {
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
                    replicated = (n_cov_cl >= 2) && (n_active_cl >= 2) && (df_raw >= 1.0 - 1e-5);
                }

                if (!replicated) {
                    cluster_replicated[e] = 0;
                    var_sand[e] = 1e12;
                    df_eff[e] = 1.0;
                } else {
                    double vs = std::max(sum_z2, 1e-6 * model_var_raw[e]);
                    if (is_separated[e]) vs = std::max(vs, model_var_raw[e]);
                    var_sand[e] = vs;
                    const double pf = static_cast<double>(n_cov_cl);
                    const double max_df = std::max(pf - 1.0, 1.0);
                    df_eff[e] = std::clamp(df_raw, 1.0, max_df);
                }
            }
        }
    }

    // PASS 5: Exact Smyth (2004) digamma/trigamma EB variance moderation
    // (fit prior strictly on non-separated valid replicated events so boundary-zero events never bias s0^2/d0!)
    std::vector<double> ratio_sm(e_count, 1.0);
    std::vector<uint8_t> fit_eb_mask(e_count, 0);
    std::vector<uint8_t> apply_eb_mask(e_count, 0);
    std::vector<double> valid_dfs;
    valid_dfs.reserve(e_count);
    for (size_t e = 0; e < e_count; ++e) {
        if (valid_event[e] && cluster_replicated[e]) {
            ratio_sm[e] = std::clamp(var_sand[e] / std::max(model_var_raw[e], 1e-18), 1e-4, 1e4);
            apply_eb_mask[e] = 1;
            valid_dfs.push_back(df_eff[e]);
            if (!is_separated[e]) fit_eb_mask[e] = 1;
        }
    }
    size_t n_fit_eb = 0;
    for (uint8_t m : fit_eb_mask) n_fit_eb += m;
    if (n_fit_eb < 2) {
        fit_eb_mask = apply_eb_mask;
        n_fit_eb = valid_dfs.size();
    }

    const double med_df = valid_dfs.empty() ? 1.0 : median_vec(valid_dfs);
    std::vector<double> var_final = var_sand;
    std::vector<double> df_post = df_eff;

    if (eb_small_n_threshold > 0.0 && med_df < eb_small_n_threshold && valid_dfs.size() > 1) {
        if (!has_clusters) {
            double d0 = 1e6, prior_ratio = 1.0;
            bool d0_inf = false;
            smyth_eb_fit(ratio_sm, df_eff, fit_eb_mask, 0.01, 100.0, d0, prior_ratio, d0_inf);
            const double df_add = d0_inf ? 50.0 : std::min(d0, 50.0);
            for (size_t e = 0; e < e_count; ++e) {
                if (!apply_eb_mask[e]) continue;
                if (d0_inf) {
                    var_final[e] = prior_ratio * model_var_raw[e];
                } else {
                    const double post_ratio = (df_eff[e] * ratio_sm[e] + d0 * prior_ratio) / (df_eff[e] + d0);
                    var_final[e] = post_ratio * model_var_raw[e];
                }
                df_post[e] = df_eff[e] + df_add;
                if (is_separated[e]) {
                    var_final[e] = std::max(var_final[e], model_var_raw[e]);
                }
            }
        } else {
            // Coverage/information-trended Smyth EB for clustered BB + conservative prior df cap (CARB-R2-01)
            std::vector<double> info_x(e_count, 0.0), log_r(e_count, 0.0), trend_shift(e_count, 0.0);
            std::vector<double> fit_lr, fit_ix;
            fit_lr.reserve(n_fit_eb);
            fit_ix.reserve(n_fit_eb);
            for (size_t e = 0; e < e_count; ++e) {
                info_x[e] = -std::log(std::max(model_var_raw[e], 1e-18));
                log_r[e] = std::log(ratio_sm[e]);
                if (fit_eb_mask[e]) {
                    fit_lr.push_back(log_r[e]);
                    fit_ix.push_back(info_x[e]);
                }
            }
            const double global_med_lr = fit_lr.empty() ? 0.0 : median_vec(fit_lr);
            const size_t n_bins_eb = std::min<size_t>(10, std::max<size_t>(1, fit_ix.size() / 25));
            if (n_bins_eb > 1 && !fit_ix.empty()) {
                std::sort(fit_ix.begin(), fit_ix.end());
                std::vector<double> qs(n_bins_eb + 1, 0.0);
                for (size_t b = 0; b <= n_bins_eb; ++b) {
                    const double pos = static_cast<double>(b) / static_cast<double>(n_bins_eb) *
                                       static_cast<double>(fit_ix.size() - 1);
                    const size_t lo = static_cast<size_t>(std::floor(pos));
                    const size_t hi = static_cast<size_t>(std::ceil(pos));
                    const double frac = pos - static_cast<double>(lo);
                    qs[b] = fit_ix[lo] * (1.0 - frac) + fit_ix[hi] * frac;
                }
                qs[0] -= 1e-6;
                qs[n_bins_eb] += 1e-6;
                bool has_first = false;
                double first_med = global_med_lr;
                double last_med = global_med_lr;
                std::vector<double> bin_vals;
                for (size_t b = 0; b < n_bins_eb; ++b) {
                    bin_vals.clear();
                    for (size_t e = 0; e < e_count; ++e) {
                        if (fit_eb_mask[e] && info_x[e] >= qs[b] && info_x[e] <= qs[b + 1]) {
                            bin_vals.push_back(log_r[e]);
                        }
                    }
                    if (!bin_vals.empty()) {
                        const double b_med = median_vec(bin_vals);
                        if (!has_first) {
                            first_med = b_med;
                            has_first = true;
                        }
                        last_med = b_med;
                        const double shift_b = b_med - global_med_lr;
                        for (size_t e = 0; e < e_count; ++e) {
                            if (info_x[e] >= qs[b] && info_x[e] <= qs[b + 1]) {
                                trend_shift[e] = shift_b;
                            }
                        }
                    }
                }
                if (has_first) {
                    for (size_t e = 0; e < e_count; ++e) {
                        if (info_x[e] < qs[0]) trend_shift[e] = first_med - global_med_lr;
                    }
                }
                for (size_t e = 0; e < e_count; ++e) {
                    if (info_x[e] > qs[n_bins_eb]) trend_shift[e] = last_med - global_med_lr;
                }
            }
            std::vector<double> ratio_detrend(e_count, 1.0);
            for (size_t e = 0; e < e_count; ++e) {
                ratio_detrend[e] = std::clamp(ratio_sm[e] * std::exp(-trend_shift[e]), 1e-4, 1e4);
            }
            double d0 = 1e6, s0_base = 1.0;
            bool d0_inf = false;
            smyth_eb_fit(ratio_detrend, df_eff, fit_eb_mask, 0.25, 100.0, d0, s0_base, d0_inf);
            const double d0_cap = std::min(20.0, 2.0 * std::max(med_df, 1.0));
            const double d0_use = d0_inf ? d0_cap : std::min(d0, d0_cap);
            for (size_t e = 0; e < e_count; ++e) {
                if (!apply_eb_mask[e]) continue;
                const double prior_e = std::clamp(s0_base * std::exp(trend_shift[e]), 0.25, 1e4);
                const double post_ratio = (df_eff[e] * ratio_sm[e] + d0_use * prior_e) / (df_eff[e] + d0_use);
                var_final[e] = post_ratio * model_var_raw[e];
                df_post[e] = df_eff[e] + d0_use;
                if (is_separated[e]) {
                    var_final[e] = std::max(var_final[e], model_var_raw[e]);
                }
            }
        }
    }

    for (size_t e = 0; e < e_count; ++e) {
        double* b_e = beta.data() + e * f;
        const auto& tr = full_covered[e] ? global : partial[e];
        if (invalid_count[e]) {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            std::fill_n(b_e, f, nan);
            std::fill_n(rho_group.data() + e*k_count, k_count, nan);
            out_delta_logit[e] = out_se_logit[e] = out_se_model_logit[e] = nan;
            out_t_stat[e] = out_df_eff[e] = out_p_raw[e] = nan;
            converged[e] = 0;
            continue;
        }
        if (!valid_event[e]) {
            for (size_t j = 0; j < f; ++j) b_e[j] = 0.0;
            out_delta_logit[e] = 0.0;
            out_se_logit[e] = 1e6;
            out_se_model_logit[e] = 1e6;
            out_t_stat[e] = 0.0;
            out_df_eff[e] = 1.0;
            out_p_raw[e] = 1.0;
            continue;
        }
        double dlogit = 0.0;
        for (size_t j = 0; j < f; ++j) {
            dlogit += b_e[j] * tr.contrast[j];
        }
        tr.basis.restore(b_e);
        for (size_t j = 0; j < f; ++j) b_e[j] /= tr.rms[j];
        const double correction = std::inner_product(tr.shift.begin(), tr.shift.end(), b_e, 0.0);
        for (size_t j = 0; j < f; ++j) b_e[j] -= tr.constant[j] * correction;
        tr.basis.minimum_norm(b_e);
        const double se_m = std::sqrt(std::max(model_var_raw[e], 1e-18));
        if (!cluster_replicated[e]) {
            out_delta_logit[e] = dlogit * tr.unit;
            out_se_logit[e] = 1e6;
            out_se_model_logit[e] = se_m * tr.unit;
            out_t_stat[e] = 0.0;
            out_df_eff[e] = 1.0;
            out_p_raw[e] = 1.0;
            continue;
        }
        const double se = std::sqrt(std::max(var_final[e], 1e-18));
        const double t_val = dlogit / std::max(se, 1e-12);
        out_delta_logit[e] = dlogit * tr.unit;
        out_se_logit[e] = se * tr.unit;
        out_se_model_logit[e] = se_m * tr.unit;
        out_t_stat[e] = t_val;
        out_df_eff[e] = df_post[e];
        out_p_raw[e] = student_t_two_sided_p(t_val, df_post[e]);
    }

    std::copy(beta.begin(), beta.end(), out_beta);
    if (out_rho_group) std::copy(rho_group.begin(), rho_group.end(), out_rho_group);
    if (out_sample_weights) std::copy(sample_w.begin(), sample_w.end(), out_sample_weights);
    if (out_converged) std::copy(converged.begin(), converged.end(), out_converged);
    if (out_n_iter) std::copy(n_iter.begin(), n_iter.end(), out_n_iter);

    return 0;
}

}  // extern "C"

// ============================================================================
// QuickMAFFS v1.4 Wave 1A: Native OpenMP Beta-Binomial Quasi-Deviance LRT (QL-BB-HC2)
// ============================================================================

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-fast-math", "fp-contract=off")
#elif defined(__clang__)
#pragma float_control(precise, on, push)
#pragma STDC FP_CONTRACT OFF
#endif

namespace {

inline double bb_ql_clamp(double x, double lo, double hi) {
    if (std::isnan(x)) return x;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

inline double bb_ql_softplus(double x) {
    if (std::isnan(x)) return x;
    if (x > 0.0) {
        return x + std::log1p(std::exp(-x));
    }
    return std::log1p(std::exp(x));
}

inline void bb_ql_expit_pair(double eta, double& p, double& q) {
    const double ec = bb_ql_clamp(eta, -500.0, 500.0);
    if (ec >= 0.0) {
        const double e = std::exp(-ec);
        const double inv = 1.0 / (1.0 + e);
        p = inv;
        q = e * inv;
    } else {
        const double e = std::exp(ec);
        const double inv = 1.0 / (1.0 + e);
        p = e * inv;
        q = inv;
    }
}

inline double bb_ql_eff_phi(double n, double phi_in) {
    if (!(n > 1.0) || !(phi_in > 0.0)) return 0.0;
    return phi_in * ((n - 1.0) / n);
}

inline double bb_ql_nb_half_dev_precomp(
    double y,
    double log_y,
    double log_1py,
    double n,
    double log_n,
    double eta_s,
    double prob,
    double diff_s,
    double phi_eff,
    double log_phi_eff
) {
    if (diff_s == 0.0) return 0.0;
    const double mu = n * prob;

    if (y <= 0.0) {
        const double pm = phi_eff * mu;
        if (pm < 1e-4 && pm >= 0.0 && mu > 0.0) {
            const double res = 2.0 * mu * (1.0 + pm * (-0.5 + pm * ((1.0 / 3.0) + pm * (-0.25 + 0.2 * pm))));
            return (std::isnan(res) || res > 0.0) ? res : 0.0;
        }
        if (pm < 1e100 && std::isfinite(pm)) {
            const double res = 2.0 * std::log1p(pm) / phi_eff;
            return (std::isnan(res) || res > 0.0) ? res : 0.0;
        }
        const double log_m = log_n - bb_ql_softplus(-eta_s);
        const double log_pm = log_phi_eff + log_m;
        const double res = (log_pm > 500.0) ? (2.0 * log_pm / phi_eff) : (2.0 * std::log1p(pm) / phi_eff);
        return (std::isnan(res) || res > 0.0) ? res : 0.0;
    }

    const double abs_d = std::abs(diff_s);
    const double min_ym = (y < mu) ? y : mu;
    if (mu > 0.0 && abs_d <= 0.1 * min_ym) {
        static constexpr double GL6_X[6] = {
            0.033765242898423986,
            0.16939530676686774,
            0.38069040695840155,
            0.6193095930415985,
            0.8306046932331323,
            0.966234757101576,
        };
        static constexpr double GL6_W1MX[6] = {
            0.08566224618958517 * (1.0 - 0.033765242898423986),
            0.1803807865240693  * (1.0 - 0.16939530676686774),
            0.23395696728634552 * (1.0 - 0.38069040695840155),
            0.23395696728634552 * (1.0 - 0.6193095930415985),
            0.1803807865240693  * (1.0 - 0.8306046932331323),
            0.08566224618958517 * (1.0 - 0.966234757101576),
        };
        // Exact algebraic GL6 fast path (0 transcendentals!) when strictly safe from overflow/underflow
        if (abs_d > 1e-100 && abs_d < 1e100 && mu < 1e100 && y < 1e100 && phi_eff < 1e50) {
            const double d2 = diff_s * diff_s;
            double acc = 0.0;
            for (int q_i = 0; q_i < 6; ++q_i) {
                const double ms = mu + GL6_X[q_i] * diff_s;
                acc += GL6_W1MX[q_i] / (ms * (1.0 + phi_eff * ms));
            }
            const double res = 2.0 * d2 * acc;
            return (std::isnan(res) || res > 0.0) ? res : 0.0;
        }
        const double two_log_abs_d = 2.0 * std::log(abs_d);
        double acc = 0.0;
        for (int q_i = 0; q_i < 6; ++q_i) {
            const double ms = mu + GL6_X[q_i] * diff_s;
            const double log_ms = std::log(ms);
            const double log_1p_pm = bb_ql_softplus(log_phi_eff + log_ms);
            const double log_term = bb_ql_clamp(two_log_abs_d - log_ms - log_1p_pm, -745.0, 709.0);
            acc += GL6_W1MX[q_i] * std::exp(log_term);
        }
        const double res = 2.0 * acc;
        return (std::isnan(res) || res > 0.0) ? res : 0.0;
    }

    const double log_m = log_n - bb_ql_softplus(-eta_s);
    const double pm = phi_eff * mu;
    const double log_1pm = (pm < 1e100 && std::isfinite(pm)) ? std::log1p(pm) : bb_ql_softplus(log_phi_eff + log_m);
    const double log_abs_d = std::log(abs_d);
    const double sgn_d = (diff_s > 0.0) ? 1.0 : -1.0;

    const double log_abs_t1 = log_abs_d - log_m - log_1py;
    double term_a;
    if (log_abs_t1 < -40.0) {
        const double log_prod = log_y + log_abs_t1;
        term_a = (log_prod < -745.0)
            ? 0.0
            : (sgn_d * std::exp(bb_ql_clamp(log_prod, -745.0, 709.0)));
    } else if (log_abs_t1 < -2.3) {
        const double t1_val = sgn_d * std::exp(bb_ql_clamp(log_abs_t1, -745.0, 0.0));
        term_a = y * std::log1p(t1_val);
    } else {
        term_a = y * ((log_y - log_m) + (log_1pm - log_1py));
    }

    const double log_abs_u = log_phi_eff + log_abs_d - log_1pm;
    double term_b;
    if (log_abs_u < -9.21) {
        const double u_val = (log_abs_u < -40.0)
            ? 0.0
            : (sgn_d * std::exp(bb_ql_clamp(log_abs_u, -745.0, 0.0)));
        const double denom_inv = std::exp(-log_1pm);
        term_b = (diff_s * denom_inv) *
                 (1.0 + u_val * (-0.5 + u_val * ((1.0 / 3.0) + u_val * (-0.25 + 0.2 * u_val))));
    } else {
        term_b = (log_1py - log_1pm) / phi_eff;
    }
    const double res = 2.0 * (term_a - term_b);
    return (std::isnan(res) || res > 0.0) ? res : 0.0;
}

inline double bb_ql_pair_nb_dev_precomp(
    double k,
    double m_k,
    double n,
    double log_n,
    double log_k,
    double log_mk,
    double log_1pk,
    double log_1pmk,
    double eta,
    double phi_eff,
    double log_phi_eff
) {
    if (std::isnan(eta)) return std::numeric_limits<double>::quiet_NaN();
    const double ec = bb_ql_clamp(eta, -500.0, 500.0);
    double p, q;
    bb_ql_expit_pair(ec, p, q);
    const double diff = k * q - m_k * p;

    if (phi_eff <= 0.0) {
        if (k <= 0.0) return 2.0 * n * bb_ql_softplus(ec);
        if (m_k <= 0.0) return 2.0 * n * bb_ql_softplus(-ec);
        if (diff == 0.0) return 0.0;
        const double mu1 = n * p;
        const double mu2 = n * q;
        const double abs_d = std::abs(diff);
        const double min_c = std::min(std::min(k, mu1), std::min(m_k, mu2));
        if (min_c > 0.0 && abs_d <= 0.1 * min_c) {
            static constexpr double GL6_X[6] = {
                0.033765242898423986,
                0.16939530676686774,
                0.38069040695840155,
                0.6193095930415985,
                0.8306046932331323,
                0.966234757101576,
            };
            static constexpr double GL6_W1MX[6] = {
                0.08566224618958517 * (1.0 - 0.033765242898423986),
                0.1803807865240693  * (1.0 - 0.16939530676686774),
                0.23395696728634552 * (1.0 - 0.38069040695840155),
                0.23395696728634552 * (1.0 - 0.6193095930415985),
                0.1803807865240693  * (1.0 - 0.8306046932331323),
                0.08566224618958517 * (1.0 - 0.966234757101576),
            };
            if (abs_d > 1e-100 && abs_d < 1e100 && n < 1e100) {
                const double nd2 = n * (diff * diff);
                double acc = 0.0;
                for (int q_i = 0; q_i < 6; ++q_i) {
                    const double s1 = mu1 + GL6_X[q_i] * diff;
                    const double s2 = mu2 - GL6_X[q_i] * diff;
                    acc += GL6_W1MX[q_i] / (s1 * s2);
                }
                const double res = 2.0 * nd2 * acc;
                return (std::isnan(res) || res > 0.0) ? res : 0.0;
            }
            const double num_log = log_n + 2.0 * std::log(abs_d);
            double acc = 0.0;
            for (int q_i = 0; q_i < 6; ++q_i) {
                const double s1 = mu1 + GL6_X[q_i] * diff;
                const double s2 = mu2 - GL6_X[q_i] * diff;
                const double log_term = bb_ql_clamp(num_log - std::log(s1) - std::log(s2), -745.0, 709.0);
                acc += GL6_W1MX[q_i] * std::exp(log_term);
            }
            const double res = 2.0 * acc;
            return (std::isnan(res) || res > 0.0) ? res : 0.0;
        }
        const double res = 2.0 * (
            ((k <= m_k)
                ? (k * (log_k - log_n + bb_ql_softplus(-ec)) +
                   ((std::abs(diff) < 0.5 * mu2)
                       ? (m_k * std::log1p(-diff / mu2))
                       : (m_k * (log_mk - log_n + bb_ql_softplus(ec)))))
                : (m_k * (log_mk - log_n + bb_ql_softplus(ec)) +
                   ((std::abs(diff) < 0.5 * mu1)
                       ? (k * std::log1p(diff / mu1))
                       : (k * (log_k - log_n + bb_ql_softplus(-ec))))))
        );
        return (std::isnan(res) || res > 0.0) ? res : 0.0;
    }

    const double d1 = bb_ql_nb_half_dev_precomp(k, log_k, log_1pk, n, log_n, ec, p, diff, phi_eff, log_phi_eff);
    const double d2 = bb_ql_nb_half_dev_precomp(m_k, log_mk, log_1pmk, n, log_n, -ec, q, -diff, phi_eff, log_phi_eff);
    const double res = d1 + d2;
    return (std::isnan(res) || res > 0.0) ? res : 0.0;
}

// Exact cancellation-free paired-isoform Quasi-NB-Binomial deviance d(k, n, eta; phi) >= 0.
// Reduces identically to exact Binomial deviance when phi == 0 or n <= 1.
inline double bb_ql_pair_nb_dev_elem(double k, double n, double eta, double phi_in) {
    if (std::isnan(k) || std::isnan(n) || std::isnan(eta) || std::isnan(phi_in) || !(n > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double m_k = n - k;
    const double phi_eff = bb_ql_eff_phi(n, phi_in);
    const double log_n = std::log(n);
    const double log_k = (k > 0.0) ? std::log(k) : 0.0;
    const double log_mk = (m_k > 0.0) ? std::log(m_k) : 0.0;
    const double log_phi_eff = (phi_eff > 0.0) ? std::log(phi_eff) : 0.0;
    const double log_1pk = (phi_eff > 0.0 && k > 0.0) ? bb_ql_softplus(log_phi_eff + log_k) : 0.0;
    const double log_1pmk = (phi_eff > 0.0 && m_k > 0.0) ? bb_ql_softplus(log_phi_eff + log_mk) : 0.0;
    return bb_ql_pair_nb_dev_precomp(
        k, m_k, n, log_n, log_k, log_mk, log_1pk, log_1pmk, eta, phi_eff, log_phi_eff
    );
}

inline void bb_ql_score_weight(
    double k,
    double n,
    double eta,
    double phi_in,
    double& out_u,
    double& out_w,
    double& out_fac,
    double& out_diff
) {
    double p, q;
    bb_ql_expit_pair(eta, p, q);
    const double phi_eff = bb_ql_eff_phi(n, phi_in);
    const double diff = k * q - (n - k) * p;
    double fac = 1.0;
    if (phi_eff > 0.0) {
        const double den1 = 1.0 + phi_eff * (n * p);
        const double den2 = 1.0 + phi_eff * (n * q);
        fac = (q / den1) + (p / den2);
    }
    out_diff = diff;
    out_fac = fac;
    out_u = diff * fac;
    out_w = (n * p * q) * fac;
}

struct BbQlScratch {
    std::vector<double> k_sub;
    std::vector<double> n_sub;
    std::vector<double> phi_sub;
    std::vector<double> mk_sub;
    std::vector<double> log_n_sub;
    std::vector<double> log_k_sub;
    std::vector<double> log_mk_sub;
    std::vector<double> log_1pk_sub;
    std::vector<double> log_1pmk_sub;
    std::vector<double> log_kn_sub;
    std::vector<double> log_mkn_sub;
    std::vector<double> phi_eff_sub;
    std::vector<double> log_pe_sub;
    std::vector<double> u_null;
    std::vector<double> u_full;
    std::vector<double> u_nf;
    std::vector<double> c_sub;
    std::vector<double> c_nf;
    std::vector<double> w_svd;
    std::vector<double> v_svd;
    std::vector<double> s_svd;
    std::vector<double> gamma_cur;
    std::vector<double> gamma_alt;
    std::vector<double> gamma_try;
    std::vector<double> eta_null;
    std::vector<double> eta_full;
    std::vector<double> eta_sub;
    std::vector<double> eta_alt;
    std::vector<double> eta_try;
    std::vector<double> d_eta;
    std::vector<double> u_vec;
    std::vector<double> w_vec;
    std::vector<double> grad;
    std::vector<double> delta;
    std::vector<double> h_mat;
    std::vector<double> h_inv;
    std::vector<double> chol_l;
    std::vector<double> chol_y;
    std::vector<double> eig_work;
    std::vector<double> eig_vals;
    std::vector<double> eig_vecs;
    // HC2 / CR2 buffers
    std::vector<double> w_null_all;
    std::vector<double> fac_null_all;
    std::vector<double> w_sub;
    std::vector<double> fac_sub;
    std::vector<double> w_norm;
    std::vector<double> d_obs_sub;
    std::vector<double> u_full_sub;
    std::vector<double> w_full_sub;
    std::vector<double> v_vec;
    std::vector<double> g_w;
    std::vector<double> h_diag;
    std::vector<double> u_proj;
    std::vector<double> r_mat;
    std::vector<double> u_r;
    std::vector<double> hc2_dg;
    std::vector<double> hc2_ar;
    std::vector<double> hc2_ap;
    std::vector<double> hc2_ha;
    std::vector<double> hc2_hb;
    std::vector<double> hc2_at;
    std::vector<double> hc2_bt;
    // Clustered CR2 buffers
    std::vector<double> b_half;
    std::vector<double> v_w;
    std::vector<double> m_p;
    std::vector<double> tmp_f;
    std::vector<double> s_p_mat;
    std::vector<double> lam_p;
    std::vector<double> q_p;
    std::vector<double> g_p;
    std::vector<double> bg_p;
    std::vector<double> vt;
    std::vector<double> bg_t;
    std::vector<double> b_t;
    std::vector<double> b_p;
    std::vector<double> g_sum;
    std::vector<double> cl_w;
    std::vector<double> cl_u;
    std::vector<double> cl_a;
    std::vector<size_t> idx_null;
    std::vector<size_t> idx_full;
    std::vector<size_t> cl_offsets;
    std::vector<size_t> cl_counts;
    std::vector<size_t> cl_rows;

    BbQlScratch(size_t m, size_t f, size_t p_cl)
        : k_sub(m),
          n_sub(m),
          phi_sub(m),
          mk_sub(m),
          log_n_sub(m),
          log_k_sub(m),
          log_mk_sub(m),
          log_1pk_sub(m),
          log_1pmk_sub(m),
          log_kn_sub(m),
          log_mkn_sub(m),
          phi_eff_sub(m),
          log_pe_sub(m),
          u_null(m * f),
          u_full(m * f),
          u_nf(m * f),
          c_sub(f),
          c_nf(f),
          w_svd(m * f),
          v_svd(f * f),
          s_svd(f),
          gamma_cur(f),
          gamma_alt(f),
          gamma_try(f),
          eta_null(m),
          eta_full(m),
          eta_sub(m),
          eta_alt(m),
          eta_try(m),
          d_eta(m),
          u_vec(m),
          w_vec(m),
          grad(f),
          delta(f),
          h_mat(f * f),
          h_inv(f * f),
          chol_l(f * f),
          chol_y(f),
          eig_work(f * f),
          eig_vals(f),
          eig_vecs(f * f),
          w_null_all(m),
          fac_null_all(m),
          w_sub(m),
          fac_sub(m),
          w_norm(m),
          d_obs_sub(m),
          u_full_sub(m),
          w_full_sub(m),
          v_vec(f),
          g_w(m),
          h_diag(m),
          u_proj(m * f),
          r_mat(f * f),
          u_r(m * f),
          hc2_dg(f * f),
          hc2_ar(f * f),
          hc2_ap(f * f),
          hc2_ha(4 * f * f),
          hc2_hb(4 * f * f),
          hc2_at(2 * f),
          hc2_bt(2 * f),
          b_half(f * f),
          v_w(f),
          m_p(f * f),
          tmp_f(f * f),
          s_p_mat(f * f),
          lam_p(f),
          q_p(f * f),
          g_p(f),
          bg_p(f),
          vt(f),
          bg_t(f),
          b_t(f),
          b_p(f),
          g_sum(f * f),
          cl_w(p_cl),
          cl_u(p_cl),
          cl_a(p_cl * f),
          idx_null(m),
          idx_full(m),
          cl_offsets(p_cl + 1),
          cl_counts(p_cl),
          cl_rows(m) {}
};

// Scale-invariant SPD Cholesky solve H * x = rhs with symmetric_eigh pseudo-inverse fallback.
inline void bb_ql_solve_spd(
    const double* h_mat,
    const double* rhs,
    size_t k,
    BbQlScratch& sc,
    double* x_out
) {
    if (k == 0) return;
    if (k == 1) {
        const double h00 = h_mat[0];
        x_out[0] = (std::isfinite(h00) && h00 > 0.0) ? (rhs[0] / h00) : 0.0;
        return;
    }
    double* L = sc.chol_l.data();
    double* cy = sc.chol_y.data();
    bool chol_ok = true;
    for (size_t i = 0; i < k; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double s = h_mat[i * k + j];
            for (size_t r = 0; r < j; ++r) s -= L[i * k + r] * L[j * k + r];
            if (i == j) {
                if (!(s > 0.0) || !std::isfinite(s)) {
                    chol_ok = false;
                    break;
                }
                L[i * k + j] = std::sqrt(s);
            } else {
                L[i * k + j] = s / L[j * k + j];
            }
        }
        if (!chol_ok) break;
    }
    if (chol_ok) {
        for (size_t i = 0; i < k; ++i) {
            double s = rhs[i];
            for (size_t r = 0; r < i; ++r) s -= L[i * k + r] * cy[r];
            cy[i] = s / L[i * k + i];
        }
        for (size_t ii = k; ii-- > 0;) {
            double s = cy[ii];
            for (size_t r = ii + 1; r < k; ++r) s -= L[r * k + ii] * x_out[r];
            x_out[ii] = s / L[ii * k + ii];
        }
        bool fin = true;
        for (size_t i = 0; i < k; ++i) {
            if (!std::isfinite(x_out[i])) { fin = false; break; }
        }
        if (fin) return;
    }

    symmetric_eigh(h_mat, k, sc.eig_work, sc.eig_vals, sc.eig_vecs);
    double emax = 0.0;
    for (size_t j = 0; j < k; ++j) {
        if (std::isfinite(sc.eig_vals[j]) && sc.eig_vals[j] > emax) emax = sc.eig_vals[j];
    }
    if (!(emax > 0.0)) {
        std::fill_n(x_out, k, 0.0);
        return;
    }
    const double cut = 1e-12 * emax;
    const double* V = sc.eig_vecs.data();
    std::fill_n(x_out, k, 0.0);
    for (size_t j = 0; j < k; ++j) {
        const double ev = sc.eig_vals[j];
        if (!(ev > cut)) continue;
        double dot = 0.0;
        for (size_t i = 0; i < k; ++i) dot += V[i * k + j] * rhs[i];
        const double coeff = dot / ev;
        for (size_t i = 0; i < k; ++i) x_out[i] += V[i * k + j] * coeff;
    }
}

// One-sided Jacobi thin SVD on Q_in[idx, :] (m_sub x k_in) to extract orthonormal basis U_sub (m_sub x rk).
// If want_c_sub is true, maps contrast e_{k_in - 1} into U_sub coordinates and verifies identifiability.
inline void bb_ql_extract_sub_basis(
    const double* q_in,
    size_t m,
    size_t k_in,
    const size_t* idx,
    size_t m_sub,
    bool want_c_sub,
    BbQlScratch& sc,
    double* out_u,
    size_t& out_rk,
    double* out_c_sub,
    bool& out_c_identifiable
) {
    out_rk = 0;
    out_c_identifiable = false;
    if (m_sub == 0 || k_in == 0) return;

    if (m_sub == m) {
        std::copy_n(q_in, m * k_in, out_u);
        out_rk = k_in;
        if (want_c_sub && out_c_sub != nullptr) {
            std::fill_n(out_c_sub, k_in, 0.0);
            out_c_sub[k_in - 1] = 1.0;
            out_c_identifiable = true;
        }
        return;
    }

    double* W = sc.w_svd.data();
    double* V = sc.v_svd.data();
    for (size_t i = 0; i < m_sub; ++i) {
        const double* q_row = q_in + idx[i] * k_in;
        double* w_row = W + i * k_in;
        for (size_t j = 0; j < k_in; ++j) w_row[j] = q_row[j];
    }
    std::fill_n(V, k_in * k_in, 0.0);
    for (size_t j = 0; j < k_in; ++j) V[j * k_in + j] = 1.0;

    for (int sweep = 0; sweep < 60; ++sweep) {
        bool rotated = false;
        for (size_t p = 0; p < k_in; ++p) {
            for (size_t q = p + 1; q < k_in; ++q) {
                double alpha = 0.0, beta = 0.0, gamma = 0.0;
                for (size_t i = 0; i < m_sub; ++i) {
                    const double wp = W[i * k_in + p];
                    const double wq = W[i * k_in + q];
                    alpha += wp * wp;
                    beta += wq * wq;
                    gamma += wp * wq;
                }
                if (!(alpha > 0.0) || !(beta > 0.0)) continue;
                if (std::abs(gamma) <= 1e-15 * std::sqrt(alpha) * std::sqrt(beta)) continue;
                rotated = true;
                const double zeta = (beta - alpha) / (2.0 * gamma);
                const double t = (zeta >= 0.0)
                    ? (1.0 / (zeta + std::hypot(1.0, zeta)))
                    : (-1.0 / (-zeta + std::hypot(1.0, zeta)));
                const double c = 1.0 / std::hypot(1.0, t);
                const double s = t * c;
                for (size_t i = 0; i < m_sub; ++i) {
                    const double wp = W[i * k_in + p];
                    const double wq = W[i * k_in + q];
                    W[i * k_in + p] = c * wp - s * wq;
                    W[i * k_in + q] = s * wp + c * wq;
                }
                for (size_t r = 0; r < k_in; ++r) {
                    const double vp = V[r * k_in + p];
                    const double vq = V[r * k_in + q];
                    V[r * k_in + p] = c * vp - s * vq;
                    V[r * k_in + q] = s * vp + c * vq;
                }
            }
        }
        if (!rotated) break;
    }

    double* s_vals = sc.s_svd.data();
    double s_max = 0.0;
    for (size_t k = 0; k < k_in; ++k) {
        double ss = 0.0;
        for (size_t i = 0; i < m_sub; ++i) {
            const double wk = W[i * k_in + k];
            ss += wk * wk;
        }
        const double sk = std::sqrt(ss);
        s_vals[k] = sk;
        if (sk > s_max) s_max = sk;
    }
    if (!(std::isfinite(s_max) && s_max > 0.0)) return;

    const double tol_rk = static_cast<double>(std::max(m_sub, k_in)) *
                          std::numeric_limits<double>::epsilon() * s_max;
    size_t rk = 0;
    for (size_t k = 0; k < k_in; ++k) {
        if (s_vals[k] > tol_rk) ++rk;
    }
    if (rk == 0) return;

    size_t dst = 0;
    double c_proj_sq = 0.0;
    for (size_t k = 0; k < k_in; ++k) {
        if (s_vals[k] <= tol_rk) continue;
        const double inv_sk = 1.0 / s_vals[k];
        if (want_c_sub && out_c_sub != nullptr) {
            const double vk = V[(k_in - 1) * k_in + k];
            c_proj_sq += vk * vk;
            out_c_sub[dst] = vk * inv_sk;
        }
        for (size_t i = 0; i < m_sub; ++i) {
            out_u[i * rk + dst] = W[i * k_in + k] * inv_sk;
        }
        ++dst;
    }
    out_rk = rk;
    if (want_c_sub && out_c_sub != nullptr) {
        out_c_identifiable = (std::abs(1.0 - c_proj_sq) < 1e-8);
    }
}

// Fisher scoring with strictly positive-definite expected Fisher weights and monotone
// backtracking line search on orthonormal basis U (m_sub x rk).
inline void bb_ql_fit_on_basis(
    const double* k_sub,
    const double* n_sub,
    const double* phi_sub,
    const double* u_mat,
    size_t m_sub,
    size_t rk,
    const double* gamma_warm,  // nullable: warm-start coordinates in U
    int max_iter,
    double tol,
    BbQlScratch& sc,
    double* gamma_out,
    double* eta_out,
    double& dev_out,
    bool& conv_out
) {
    // Precompute per-observation constants once before IRLS loop (bit-identical, zero repeated logs)
    for (size_t i = 0; i < m_sub; ++i) {
        const double ki = k_sub[i];
        const double ni = n_sub[i];
        const double mki = ni - ki;
        const double pe = bb_ql_eff_phi(ni, phi_sub[i]);
        const double lpe = (pe > 0.0) ? std::log(pe) : 0.0;
        const double lk = (ki > 0.0) ? std::log(ki) : 0.0;
        const double lmk = (mki > 0.0) ? std::log(mki) : 0.0;
        sc.mk_sub[i] = mki;
        sc.log_n_sub[i] = std::log(ni);
        sc.log_k_sub[i] = lk;
        sc.log_mk_sub[i] = lmk;
        sc.log_1pk_sub[i] = (pe > 0.0 && ki > 0.0) ? bb_ql_softplus(lpe + lk) : 0.0;
        sc.log_1pmk_sub[i] = (pe > 0.0 && mki > 0.0) ? bb_ql_softplus(lpe + lmk) : 0.0;
        sc.phi_eff_sub[i] = pe;
        sc.log_pe_sub[i] = lpe;
    }

    auto eval_dev = [&](const double* eta_v) -> double {
        double s = 0.0;
        for (size_t i = 0; i < m_sub; ++i) {
            s += bb_ql_pair_nb_dev_precomp(
                k_sub[i], sc.mk_sub[i], n_sub[i], sc.log_n_sub[i],
                sc.log_k_sub[i], sc.log_mk_sub[i], sc.log_1pk_sub[i], sc.log_1pmk_sub[i],
                eta_v[i], sc.phi_eff_sub[i], sc.log_pe_sub[i]
            );
        }
        return s;
    };

    if (m_sub == 0 || rk == 0) {
        std::fill_n(eta_out, m_sub, 0.0);
        dev_out = eval_dev(eta_out);
        conv_out = true;
        return;
    }

    // Candidate 1: warm start (or zero start if null)
    double* g_cur = sc.gamma_cur.data();
    double* e_cur = sc.eta_sub.data();
    if (gamma_warm != nullptr) {
        std::copy_n(gamma_warm, rk, g_cur);
        for (size_t i = 0; i < m_sub; ++i) {
            double s = 0.0;
            const double* ui = u_mat + i * rk;
            for (size_t j = 0; j < rk; ++j) s += ui[j] * g_cur[j];
            e_cur[i] = bb_ql_clamp(s, -500.0, 500.0);
        }
    } else {
        std::fill_n(g_cur, rk, 0.0);
        std::fill_n(e_cur, m_sub, 0.0);
    }
    double dev = eval_dev(e_cur);

    // Candidate 2: projected Jeffreys empirical logit (exact k <-> n-k symmetry)
    double* g_alt = sc.gamma_alt.data();
    double* e_alt = sc.eta_alt.data();
    for (size_t j = 0; j < rk; ++j) g_alt[j] = 0.0;
    for (size_t i = 0; i < m_sub; ++i) {
        const double l_emp = std::log((k_sub[i] + 0.5) / (n_sub[i] - k_sub[i] + 0.5));
        const double* ui = u_mat + i * rk;
        for (size_t j = 0; j < rk; ++j) g_alt[j] += ui[j] * l_emp;
    }
    double max_ea = 0.0;
    for (size_t i = 0; i < m_sub; ++i) {
        double s = 0.0;
        const double* ui = u_mat + i * rk;
        for (size_t j = 0; j < rk; ++j) s += ui[j] * g_alt[j];
        e_alt[i] = s;
        if (std::abs(s) > max_ea) max_ea = std::abs(s);
    }
    if (max_ea > 30.0) {
        const double sc_f = 30.0 / max_ea;
        for (size_t j = 0; j < rk; ++j) g_alt[j] *= sc_f;
        for (size_t i = 0; i < m_sub; ++i) e_alt[i] *= sc_f;
    }
    const double dev_alt = eval_dev(e_alt);
    if (std::isfinite(dev_alt) && (!std::isfinite(dev) || dev_alt < dev)) {
        std::copy_n(g_alt, rk, g_cur);
        std::copy_n(e_alt, m_sub, e_cur);
        dev = dev_alt;
    }

    double* u_v = sc.u_vec.data();
    double* w_v = sc.w_vec.data();
    double* grad = sc.grad.data();
    double* delta = sc.delta.data();
    double* H = sc.h_mat.data();
    double* d_eta = sc.d_eta.data();
    double* g_try = sc.gamma_try.data();
    double* e_try = sc.eta_try.data();

    bool converged = false;
    for (int it = 0; it < max_iter; ++it) {
        double max_w = 0.0;
        for (size_t i = 0; i < m_sub; ++i) {
            double ui_val, wi_val, fac_val, diff_val;
            bb_ql_score_weight(k_sub[i], n_sub[i], e_cur[i], phi_sub[i], ui_val, wi_val, fac_val, diff_val);
            u_v[i] = ui_val;
            w_v[i] = wi_val;
            if (wi_val > max_w) max_w = wi_val;
        }
        if (!(max_w > 0.0) || !std::isfinite(max_w)) {
            converged = true;
            break;
        }

        double max_g = 0.0;
        for (size_t a = 0; a < rk; ++a) {
            double sg = 0.0;
            for (size_t i = 0; i < m_sub; ++i) sg += u_mat[i * rk + a] * u_v[i];
            grad[a] = sg;
            if (std::abs(sg) > max_g) max_g = std::abs(sg);
        }
        if (max_g <= 1e-12 * std::max(1.0, max_w)) {
            converged = true;
            break;
        }

        const double ridge = 1e-12 * std::max(max_w, 1e-30);
        for (size_t a = 0; a < rk; ++a) {
            for (size_t b = 0; b <= a; ++b) {
                double sh = 0.0;
                for (size_t i = 0; i < m_sub; ++i) {
                    sh += w_v[i] * u_mat[i * rk + a] * u_mat[i * rk + b];
                }
                if (a == b) sh += ridge;
                H[a * rk + b] = sh;
                H[b * rk + a] = sh;
            }
        }

        bb_ql_solve_spd(H, grad, rk, sc, delta);
        double max_de = 0.0;
        double dir_deriv = 0.0;
        for (size_t a = 0; a < rk; ++a) dir_deriv += grad[a] * delta[a];
        if (!(dir_deriv > 0.0) || !std::isfinite(dir_deriv)) {
            // Fallback to steepest ascent direction if numerical curvature degenerates
            for (size_t a = 0; a < rk; ++a) delta[a] = grad[a] / std::max(max_w, 1e-30);
        }
        for (size_t i = 0; i < m_sub; ++i) {
            double s = 0.0;
            const double* ui = u_mat + i * rk;
            for (size_t a = 0; a < rk; ++a) s += ui[a] * delta[a];
            d_eta[i] = s;
            if (std::abs(s) > max_de) max_de = std::abs(s);
        }
        if (max_de > 6.0) {
            const double sc_d = 6.0 / max_de;
            for (size_t a = 0; a < rk; ++a) delta[a] *= sc_d;
            for (size_t i = 0; i < m_sub; ++i) d_eta[i] *= sc_d;
            max_de = 6.0;
        }
        if (max_de <= 1e-12) {
            converged = true;
            break;
        }

        double step = 1.0;
        bool accepted = false;
        double dev_new = dev;
        for (int ls = 0; ls < 20; ++ls) {
            for (size_t a = 0; a < rk; ++a) g_try[a] = g_cur[a] + step * delta[a];
            for (size_t i = 0; i < m_sub; ++i) {
                e_try[i] = bb_ql_clamp(e_cur[i] + step * d_eta[i], -500.0, 500.0);
            }
            dev_new = eval_dev(e_try);
            if (std::isfinite(dev_new) && dev_new <= dev + 1e-14 * std::max(dev, 1.0)) {
                accepted = true;
                break;
            }
            step *= 0.5;
        }

        if (!accepted) {
            converged = (max_g <= 1e-8 * std::max(1.0, max_w));
            break;
        }

        const double dev_drop = dev - dev_new;
        const double step_de = step * max_de;
        std::copy_n(g_try, rk, g_cur);
        std::copy_n(e_try, m_sub, e_cur);
        dev = (dev_new < dev) ? dev_new : dev;

        if ((std::abs(dev_drop) <= tol * std::max(1.0, dev) && step_de <= 1e-8) ||
            step_de <= 1e-11) {
            converged = true;
            break;
        }
    }

    std::copy_n(g_cur, rk, gamma_out);
    std::copy_n(e_cur, m_sub, eta_out);
    dev_out = dev;
    conv_out = converged;
}

// Compute exact null-weight deviance-residual HC2 ratio, contrast-weighted Binomial floor,
// model variance, and Bell-McCaffrey df_hc2_null on orthonormal basis U_sub (m_sub x rk).
// Exact O(m * rk^2) Gram-matrix trace identity for homoscedastic Bell-McCaffrey Satterthwaite df,
// with provable O(rk^2) cancellation guard and exact O(m^2) fallback on extreme-leverage cases.
inline void splicing_hc2_hom_trace_exact(
    const double* u_proj,
    const double* u_r,
    const double* r_mat,
    const double* g_w,
    const double* sample_k_df,
    size_t m_sub,
    size_t rk,
    BbQlScratch& sc,
    double* h_diag,
    double& out_tr_a,
    double& out_tr_a2
) {
    out_tr_a = 0.0;
    out_tr_a2 = 0.0;
    double g_max = 0.0;
    for (size_t i = 0; i < m_sub; ++i) {
        const double ag = std::abs(g_w[i]);
        if (!std::isfinite(ag)) return;
        if (ag > g_max) g_max = ag;
    }
    if (!(g_max > 0.0)) return;
    const double inv_gmax = 1.0 / g_max;

    if (m_sub > 2 * rk + 8) {
        // r_mat = 2*I - G  =>  dg = G - I = I - r_mat
        double* dg = sc.hc2_dg.data();
        double* ar = sc.hc2_ar.data();
        double* ap = sc.hc2_ap.data();
        for (size_t a = 0; a < rk; ++a) {
            for (size_t b = 0; b < rk; ++b) {
                const double eye_ab = (a == b) ? 1.0 : 0.0;
                dg[a * rk + b] = eye_ab - r_mat[a * rk + b];
                ar[a * rk + b] = 0.0;
                ap[a * rk + b] = 0.0;
            }
        }

        double tr_a = 0.0;
        double tr_a2_diag = 0.0;
        double diag_sub = 0.0;

        for (size_t i = 0; i < m_sub; ++i) {
            const double* up_i = u_proj + i * rk;
            const double* ur_i = u_r + i * rk;
            double raw_h = 0.0;
            double dot_rp = 0.0;
            for (size_t a = 0; a < rk; ++a) {
                raw_h += up_i[a] * up_i[a];
                dot_rp += ur_i[a] * up_i[a];
            }

            double off_h = 0.0;
            if (raw_h > 0.75) {
                // At most floor(rk / 0.75) rows have raw_h > 0.75 (since sum raw_h = rk);
                // direct off-diagonal sum guarantees zero cancellation near leverage 1.
                for (size_t j = 0; j < m_sub; ++j) {
                    if (j == i) continue;
                    const double* up_j = u_proj + j * rk;
                    double h_ij = 0.0;
                    for (size_t a = 0; a < rk; ++a) h_ij += up_i[a] * up_j[a];
                    off_h += h_ij * h_ij;
                }
            } else {
                double dg_quad = 0.0;
                for (size_t a = 0; a < rk; ++a) {
                    const double up_ia = up_i[a];
                    const double* dg_row = dg + a * rk;
                    double s = 0.0;
                    for (size_t b = 0; b < rk; ++b) s += dg_row[b] * up_i[b];
                    dg_quad += up_ia * s;
                }
                off_h = std::max(raw_h * (1.0 - raw_h) + dg_quad, 0.0);
            }

            const double m_ii = 1.0 - raw_h;
            const double h_diag_i = m_ii * m_ii + off_h;
            h_diag[i] = h_diag_i;

            const double ki = (sample_k_df != nullptr && sample_k_df[i] > 1.0) ? sample_k_df[i] : 1.0;
            const double gn = g_w[i] * inv_gmax;
            const double gn2 = gn * gn;
            const double t_ii = gn2 * h_diag_i;
            tr_a += t_ii;
            tr_a2_diag += (t_ii * t_ii) / ki;

            const double di = gn2 / std::sqrt(ki);
            const double d_rp = di * dot_rp;
            diag_sub += d_rp * d_rp;
            for (size_t a = 0; a < rk; ++a) {
                const double dar = di * ur_i[a];
                const double dap = di * up_i[a];
                double* ar_row = ar + a * rk;
                double* ap_row = ap + a * rk;
                for (size_t b = a; b < rk; ++b) {
                    ar_row[b] += dar * ur_i[b];
                    ap_row[b] += dap * up_i[b];
                }
            }
        }

        double total_tr = 0.0;
        double abs_tr = 0.0;
        for (size_t a = 0; a < rk; ++a) {
            const double p_aa = ar[a * rk + a] * ap[a * rk + a];
            total_tr += p_aa;
            abs_tr += std::abs(p_aa);
            for (size_t b = a + 1; b < rk; ++b) {
                const double p_ab = ar[a * rk + b] * ap[a * rk + b];
                total_tr += 2.0 * p_ab;
                abs_tr += 2.0 * std::abs(p_ab);
            }
        }
        const double tr_a2_off = std::max(total_tr - diag_sub, 0.0);
        const double tr_a2_fast = tr_a2_off + tr_a2_diag;
        if (std::isfinite(tr_a) && tr_a > 0.0 && std::isfinite(tr_a2_fast) && tr_a2_fast > 0.0 &&
            (abs_tr + diag_sub) <= 100.0 * tr_a2_fast) {
            out_tr_a = tr_a;
            out_tr_a2 = tr_a2_fast;
            return;
        }
    }

    // Exact O(m^2) fallback for small m or extreme-leverage cancellation (> 2 digits).
    for (size_t i = 0; i < m_sub; ++i) {
        const double* up_i = u_proj + i * rk;
        double raw_h = 0.0;
        for (size_t a = 0; a < rk; ++a) raw_h += up_i[a] * up_i[a];
        const double m_ii = 1.0 - raw_h;
        h_diag[i] = m_ii * m_ii;
    }
    double tr_a2 = splicing_hc2_pair_trace_dispatch(
        u_proj, u_r, g_w, sample_k_df, m_sub, rk, h_diag
    );
    double tr_a = 0.0;
    for (size_t i = 0; i < m_sub; ++i) {
        const double ki = (sample_k_df != nullptr && sample_k_df[i] > 1.0) ? sample_k_df[i] : 1.0;
        const double t_ii = g_w[i] * g_w[i] * h_diag[i];
        tr_a += t_ii;
        tr_a2 += (t_ii * t_ii) / ki;
    }
    out_tr_a = tr_a;
    out_tr_a2 = tr_a2;
}

// Exact O(m * rk^2) Gram-matrix trace identity for heteroscedastic M Sigma M^T Satterthwaite df,
// using rank-(2*rk) bilinear factorization with provable cancellation guard and O(m^2) fallback.
inline void splicing_hc2_het_trace_exact(
    const double* u_proj,
    const double* u_r,
    const double* var_scale_sub,
    const double* g_w,
    const double* sample_k_df,
    size_t m_sub,
    size_t rk,
    double s_min_v,
    double s_max_v,
    BbQlScratch& sc,
    double* h_diag,
    double& out_tr_a_s,
    double& out_tr_a2_s
) {
    out_tr_a_s = 0.0;
    out_tr_a2_s = 0.0;
    double g_max = 0.0;
    for (size_t i = 0; i < m_sub; ++i) {
        const double ag = std::abs(g_w[i]);
        if (!std::isfinite(ag)) return;
        if (ag > g_max) g_max = ag;
    }
    if (!(g_max > 0.0)) return;
    const double inv_gmax = 1.0 / g_max;
    // Scale by s_max_v (not geometric mean) so 0 < si <= 1.0 always -> zero overflow even if s_min=1e-300.
    const double inv_s = (std::isfinite(s_max_v) && s_max_v > 0.0) ? (1.0 / s_max_v) : 1.0;

    // Require bounded variance dynamic range (s_max / s_min <= 1e3) so U^T Sigma U cannot absorb
    // small-variance orthogonal subspaces in binary64; extreme ratios fall back to exact O(m^2).
    if (m_sub > 2 * rk + 8 && s_max_v <= 1e3 * s_min_v) {
        const size_t d2 = 2 * rk;
        double* ha = sc.hc2_ha.data();
        double* hb = sc.hc2_hb.data();
        double* at = sc.hc2_at.data();
        double* bt = sc.hc2_bt.data();
        std::fill_n(ha, d2 * d2, 0.0);
        std::fill_n(hb, d2 * d2, 0.0);

        double tr_a_s = 0.0;
        double tr_a2_s_diag = 0.0;
        double diag_sub_s = 0.0;

        for (size_t i = 0; i < m_sub; ++i) {
            const double* up_i = u_proj + i * rk;
            const double* ur_i = u_r + i * rk;
            const double si = var_scale_sub[i] * inv_s;

            double raw_h = 0.0;
            double dot_us = 0.0;
            for (size_t a = 0; a < rk; ++a) {
                const double up_ia = up_i[a];
                const double ur_ia = ur_i[a] * inv_s;
                raw_h += up_ia * up_ia;
                dot_us += up_ia * ur_ia;
                at[a] = ur_ia - si * up_ia;
                at[rk + a] = -up_ia;
                bt[a] = up_ia;
                bt[rk + a] = si * up_ia;
            }

            double off_hs = 0.0;
            if (raw_h > 0.5) {
                // At most floor(2 * rk) rows can have raw_h > 0.5; direct sum eliminates any
                // cancellation when h_ii -> 1 regardless of var_scale heterogeneity.
                for (size_t j = 0; j < m_sub; ++j) {
                    if (j == i) continue;
                    const double* up_j = u_proj + j * rk;
                    double h_ij = 0.0;
                    for (size_t a = 0; a < rk; ++a) h_ij += up_i[a] * up_j[a];
                    off_hs += (h_ij * h_ij) * (var_scale_sub[j] * inv_s);
                }
            } else {
                off_hs = std::max(dot_us - si * (raw_h * raw_h), 0.0);
            }

            const double m_ii = 1.0 - raw_h;
            const double h_diag_i = (m_ii * m_ii) * si + off_hs;
            h_diag[i] = h_diag_i;

            const double ki = (sample_k_df != nullptr && sample_k_df[i] > 1.0) ? sample_k_df[i] : 1.0;
            const double gn = g_w[i] * inv_gmax;
            const double gn2 = gn * gn;
            const double t_ii = gn2 * h_diag_i;
            tr_a_s += t_ii;
            tr_a2_s_diag += (t_ii * t_ii) / ki;

            const double di = gn2 / std::sqrt(ki);
            const double msmt_ii = dot_us - 2.0 * si * raw_h;
            const double d_ii = di * msmt_ii;
            diag_sub_s += d_ii * d_ii;

            for (size_t p = 0; p < d2; ++p) {
                const double dap = di * at[p];
                const double dbp = di * bt[p];
                double* ha_row = ha + p * d2;
                double* hb_row = hb + p * d2;
                for (size_t q = p; q < d2; ++q) {
                    ha_row[q] += dap * at[q];
                    hb_row[q] += dbp * bt[q];
                }
            }
        }

        double total_tr_s = 0.0;
        double abs_tr_s = 0.0;
        for (size_t p = 0; p < d2; ++p) {
            const double p_pp = ha[p * d2 + p] * hb[p * d2 + p];
            total_tr_s += p_pp;
            abs_tr_s += std::abs(p_pp);
            for (size_t q = p + 1; q < d2; ++q) {
                const double p_pq = ha[p * d2 + q] * hb[p * d2 + q];
                total_tr_s += 2.0 * p_pq;
                abs_tr_s += 2.0 * std::abs(p_pq);
            }
        }
        const double tr_a2_s_off = std::max(total_tr_s - diag_sub_s, 0.0);
        const double tr_a2_s_fast = tr_a2_s_off + tr_a2_s_diag;
        if (std::isfinite(tr_a_s) && tr_a_s > 0.0 && std::isfinite(tr_a2_s_fast) && tr_a2_s_fast > 0.0 &&
            (abs_tr_s + diag_sub_s) <= 100.0 * tr_a2_s_fast) {
            out_tr_a_s = tr_a_s;
            out_tr_a2_s = tr_a2_s_fast;
            return;
        }
    }

    // Exact O(m^2) fallback for small m or extreme-leverage / extreme-Sigma cancellation.
    for (size_t i = 0; i < m_sub; ++i) {
        const double* up_i = u_proj + i * rk;
        double raw_h = 0.0;
        for (size_t b = 0; b < rk; ++b) raw_h += up_i[b] * up_i[b];
        const double m_ii = 1.0 - raw_h;
        h_diag[i] = (m_ii * m_ii) * (var_scale_sub[i] * inv_s);
    }
    double tr_a2_s = 0.0;
    for (size_t i = 0; i < m_sub; ++i) {
        const double* up_i = u_proj + i * rk;
        const double* ur_i = u_r + i * rk;
        const double gwi = g_w[i] * inv_gmax;
        const double si = var_scale_sub[i] * inv_s;
        const double ki = (sample_k_df != nullptr && sample_k_df[i] > 1.0) ? sample_k_df[i] : 1.0;
        for (size_t j = i + 1; j < m_sub; ++j) {
            const double* up_j = u_proj + j * rk;
            const double sj = var_scale_sub[j] * inv_s;
            double h_ij = 0.0;
            double ug_ij = 0.0;
            for (size_t k = 0; k < rk; ++k) {
                h_ij += up_i[k] * up_j[k];
                ug_ij += (ur_i[k] * inv_s) * up_j[k];
            }
            const double h_ij2 = h_ij * h_ij;
            h_diag[i] += h_ij2 * sj;
            h_diag[j] += h_ij2 * si;
            const double kj = (sample_k_df != nullptr && sample_k_df[j] > 1.0) ? sample_k_df[j] : 1.0;
            const double msmt_ij = -(si + sj) * h_ij + ug_ij;
            const double t_ij = gwi * (g_w[j] * inv_gmax) * msmt_ij;
            tr_a2_s += 2.0 * (t_ij * t_ij) / std::sqrt(ki * kj);
        }
    }
    double tr_a_s = 0.0;
    for (size_t i = 0; i < m_sub; ++i) {
        const double ki = (sample_k_df != nullptr && sample_k_df[i] > 1.0) ? sample_k_df[i] : 1.0;
        const double gn = g_w[i] * inv_gmax;
        const double t_ii = (gn * gn) * h_diag[i];
        tr_a_s += t_ii;
        tr_a2_s += (t_ii * t_ii) / ki;
    }
    out_tr_a_s = tr_a_s;
    out_tr_a2_s = tr_a2_s;
}

inline void bb_ql_hc2_null_from_basis(
    const double* u_mat,
    size_t m_sub,
    size_t rk,
    const double* c_sub,
    const double* w_null_sub,
    const double* fac_null_sub,
    const double* d_obs_sub,
    BbQlScratch& sc,
    double& out_r_hc2,
    double& out_df_hc2,
    double& out_v_model,
    double& out_bin_floor
) {
    double w_max = 0.0;
    for (size_t i = 0; i < m_sub; ++i) {
        const double wi = w_null_sub[i];
        if (!std::isfinite(wi)) return;
        if (wi > w_max) w_max = wi;
    }
    if (!(w_max > 0.0)) return;

    double* wn = sc.w_norm.data();
    const double inv_wmax = 1.0 / w_max;
    for (size_t i = 0; i < m_sub; ++i) {
        wn[i] = (w_null_sub[i] > 0.0) ? (w_null_sub[i] * inv_wmax) : 0.0;
    }

    double* H = sc.h_mat.data();
    for (size_t a = 0; a < rk; ++a) {
        for (size_t b = 0; b <= a; ++b) {
            double s = 0.0;
            for (size_t i = 0; i < m_sub; ++i) {
                s += wn[i] * u_mat[i * rk + a] * u_mat[i * rk + b];
            }
            if (!std::isfinite(s)) return;
            H[a * rk + b] = s;
            H[b * rk + a] = s;
        }
    }

    symmetric_eigh(H, rk, sc.eig_work, sc.eig_vals, sc.eig_vecs);
    double e_min = sc.eig_vals[0];
    double e_max = sc.eig_vals[0];
    for (size_t k = 0; k < rk; ++k) {
        const double ev = sc.eig_vals[k];
        if (!std::isfinite(ev)) return;
        if (ev < e_min) e_min = ev;
        if (ev > e_max) e_max = ev;
    }
    if (!(e_max > 0.0) || !(e_min > 1e-12 * e_max)) return;

    const double* V = sc.eig_vecs.data();
    double* H_inv = sc.h_inv.data();
    for (size_t a = 0; a < rk; ++a) {
        for (size_t b = 0; b <= a; ++b) {
            double s = 0.0;
            for (size_t k = 0; k < rk; ++k) {
                s += (V[a * rk + k] * V[b * rk + k]) / sc.eig_vals[k];
            }
            H_inv[a * rk + b] = s;
            H_inv[b * rk + a] = s;
        }
    }

    double* v_vec = sc.v_vec.data();
    double v_mod_norm = 0.0;
    for (size_t a = 0; a < rk; ++a) {
        double s = 0.0;
        for (size_t b = 0; b < rk; ++b) s += H_inv[a * rk + b] * c_sub[b];
        v_vec[a] = s;
        v_mod_norm += c_sub[a] * s;
    }
    if (!(std::isfinite(v_mod_norm) && v_mod_norm > 0.0)) return;

    double* g_w = sc.g_w.data();
    double* h_diag = sc.h_diag.data();
    double* u_proj = sc.u_proj.data();

    double v_hc2_norm = 0.0;
    double v_bin_norm = 0.0;
    for (size_t i = 0; i < m_sub; ++i) {
        const double swi = std::sqrt(wn[i]);
        const double* ui = u_mat + i * rk;
        double ag_i = 0.0;
        for (size_t a = 0; a < rk; ++a) ag_i += ui[a] * v_vec[a];

        double raw_h = 0.0;
        double* up_i = u_proj + i * rk;
        for (size_t k = 0; k < rk; ++k) {
            double dot_v = 0.0;
            for (size_t a = 0; a < rk; ++a) dot_v += ui[a] * V[a * rk + k];
            const double val = swi * dot_v / std::sqrt(sc.eig_vals[k]);
            up_i[k] = val;
            raw_h += val * val;
        }
        const double hi = bb_ql_clamp(raw_h, 0.0, 1.0 - 1e-12);
        const double inv_1mh = 1.0 / (1.0 - hi);
        const double a2w = (ag_i * ag_i) * wn[i];
        v_hc2_norm += a2w * d_obs_sub[i] * inv_1mh;
        v_bin_norm += a2w * fac_null_sub[i];

        g_w[i] = ag_i * swi * std::sqrt(inv_1mh);
        const double m_ii = 1.0 - raw_h;
        h_diag[i] = m_ii * m_ii;
    }

    // Exact cancellation-free tr(B B^T) and ||B B^T||_F^2 where B = diag(g_w) (I - U_proj U_proj^T)
    double* r_mat = sc.r_mat.data();
    for (size_t a = 0; a < rk; ++a) {
        for (size_t b = 0; b <= a; ++b) {
            double s = 0.0;
            for (size_t i = 0; i < m_sub; ++i) {
                s += u_proj[i * rk + a] * u_proj[i * rk + b];
            }
            const double eye_ab = (a == b) ? 1.0 : 0.0;
            r_mat[a * rk + b] = 2.0 * eye_ab - s;
            r_mat[b * rk + a] = 2.0 * eye_ab - s;
        }
    }

    double* u_r = sc.u_r.data();
    for (size_t i = 0; i < m_sub; ++i) {
        const double* up_i = u_proj + i * rk;
        double* ur_i = u_r + i * rk;
        for (size_t b = 0; b < rk; ++b) {
            double sr = 0.0;
            for (size_t a = 0; a < rk; ++a) sr += up_i[a] * r_mat[a * rk + b];
            ur_i[b] = sr;
        }
    }

    double tr_a = 0.0;
    double tr_a2 = 0.0;
    splicing_hc2_hom_trace_exact(
        u_proj, u_r, r_mat, g_w, nullptr, m_sub, rk, sc, h_diag, tr_a, tr_a2
    );

    if (std::isfinite(tr_a) && tr_a > 0.0 && std::isfinite(tr_a2) && tr_a2 > 0.0 && std::isfinite(v_hc2_norm)) {
        out_v_model = v_mod_norm * inv_wmax;
        out_r_hc2 = v_hc2_norm / v_mod_norm;
        out_df_hc2 = std::max((tr_a * tr_a) / tr_a2, 1.0);
        if (std::isfinite(v_bin_norm) && v_bin_norm > 0.0) {
            out_bin_floor = bb_ql_clamp(v_bin_norm / v_mod_norm, 1e-12, 1.0);
        }
    }
}

// Cluster-pooled null-weight HC2 + exact Cauchy-Schwarz-safe cluster-pooled Satterthwaite df
// (reduces identically to bb_ql_hc2_null_from_basis when sample_k_df[i] == 1 and var_scale[i] == 1).
// When var_scale_sub != nullptr, also evaluates the exact heteroscedastic quadratic-form df
// under Sigma = diag(var_scale_sub) via M Sigma M^T and returns min(df_hom, df_het).
inline void bb_ql_hc2_null_cluster_pooled(
    const double* u_mat,
    size_t m_sub,
    size_t rk,
    const double* c_sub,
    const double* w_null_sub,
    const double* fac_null_sub,
    const double* d_obs_sub,
    const double* sample_k_df,    // per-sample active cluster df a_i - 1 >= 1 (nullable => 1.0)
    const double* var_scale_sub,  // optional positive per-sample variance profile (nullable => homoscedastic)
    double df_cap,
    BbQlScratch& sc,
    double& out_r_hc2,
    double& out_df_hc2,
    double& out_v_model,
    double& out_bin_floor
) {
    double w_max = 0.0;
    for (size_t i = 0; i < m_sub; ++i) {
        const double wi = w_null_sub[i];
        if (!std::isfinite(wi)) return;
        if (wi > w_max) w_max = wi;
    }
    if (!(w_max > 0.0)) return;

    double* wn = sc.w_norm.data();
    const double inv_wmax = 1.0 / w_max;
    for (size_t i = 0; i < m_sub; ++i) {
        wn[i] = (w_null_sub[i] > 0.0) ? (w_null_sub[i] * inv_wmax) : 0.0;
    }

    double* H = sc.h_mat.data();
    for (size_t a = 0; a < rk; ++a) {
        for (size_t b = 0; b <= a; ++b) {
            double s = 0.0;
            for (size_t i = 0; i < m_sub; ++i) {
                s += wn[i] * u_mat[i * rk + a] * u_mat[i * rk + b];
            }
            if (!std::isfinite(s)) return;
            H[a * rk + b] = s;
            H[b * rk + a] = s;
        }
    }

    symmetric_eigh(H, rk, sc.eig_work, sc.eig_vals, sc.eig_vecs);
    double e_min = sc.eig_vals[0];
    double e_max = sc.eig_vals[0];
    for (size_t k = 0; k < rk; ++k) {
        const double ev = sc.eig_vals[k];
        if (!std::isfinite(ev)) return;
        if (ev < e_min) e_min = ev;
        if (ev > e_max) e_max = ev;
    }
    if (!(e_max > 0.0) || !(e_min > 1e-12 * e_max)) return;

    const double* V = sc.eig_vecs.data();
    double* H_inv = sc.h_inv.data();
    for (size_t a = 0; a < rk; ++a) {
        for (size_t b = 0; b <= a; ++b) {
            double s = 0.0;
            for (size_t k = 0; k < rk; ++k) {
                s += (V[a * rk + k] * V[b * rk + k]) / sc.eig_vals[k];
            }
            H_inv[a * rk + b] = s;
            H_inv[b * rk + a] = s;
        }
    }

    double* v_vec = sc.v_vec.data();
    double v_mod_norm = 0.0;
    for (size_t a = 0; a < rk; ++a) {
        double s = 0.0;
        for (size_t b = 0; b < rk; ++b) s += H_inv[a * rk + b] * c_sub[b];
        v_vec[a] = s;
        v_mod_norm += c_sub[a] * s;
    }
    if (!(std::isfinite(v_mod_norm) && v_mod_norm > 0.0)) return;

    double* g_w = sc.g_w.data();
    double* h_diag = sc.h_diag.data();
    double* u_proj = sc.u_proj.data();

    double v_hc2_norm = 0.0;
    double v_bin_norm = 0.0;
    for (size_t i = 0; i < m_sub; ++i) {
        const double swi = std::sqrt(wn[i]);
        const double* ui = u_mat + i * rk;
        double ag_i = 0.0;
        for (size_t a = 0; a < rk; ++a) ag_i += ui[a] * v_vec[a];

        double raw_h = 0.0;
        double* up_i = u_proj + i * rk;
        for (size_t k = 0; k < rk; ++k) {
            double dot_v = 0.0;
            for (size_t a = 0; a < rk; ++a) dot_v += ui[a] * V[a * rk + k];
            const double val = swi * dot_v / std::sqrt(sc.eig_vals[k]);
            up_i[k] = val;
            raw_h += val * val;
        }
        const double hi = bb_ql_clamp(raw_h, 0.0, 1.0 - 1e-12);
        const double inv_1mh = 1.0 / (1.0 - hi);
        const double a2w = (ag_i * ag_i) * wn[i];
        v_hc2_norm += a2w * d_obs_sub[i] * inv_1mh;
        v_bin_norm += a2w * fac_null_sub[i];

        g_w[i] = ag_i * swi * std::sqrt(inv_1mh);
        const double m_ii = 1.0 - raw_h;
        h_diag[i] = m_ii * m_ii;
    }

    double* r_mat = sc.r_mat.data();
    for (size_t a = 0; a < rk; ++a) {
        for (size_t b = 0; b <= a; ++b) {
            double s = 0.0;
            for (size_t i = 0; i < m_sub; ++i) {
                s += u_proj[i * rk + a] * u_proj[i * rk + b];
            }
            const double eye_ab = (a == b) ? 1.0 : 0.0;
            r_mat[a * rk + b] = 2.0 * eye_ab - s;
            r_mat[b * rk + a] = 2.0 * eye_ab - s;
        }
    }

    double* u_r = sc.u_r.data();
    for (size_t i = 0; i < m_sub; ++i) {
        const double* up_i = u_proj + i * rk;
        double* ur_i = u_r + i * rk;
        for (size_t b = 0; b < rk; ++b) {
            double sr = 0.0;
            for (size_t a = 0; a < rk; ++a) sr += up_i[a] * r_mat[a * rk + b];
            ur_i[b] = sr;
        }
    }

    double tr_a = 0.0;
    double tr_a2 = 0.0;
    splicing_hc2_hom_trace_exact(
        u_proj, u_r, r_mat, g_w, sample_k_df, m_sub, rk, sc, h_diag, tr_a, tr_a2
    );

    if (std::isfinite(tr_a) && tr_a > 0.0 && std::isfinite(tr_a2) && tr_a2 > 0.0 && std::isfinite(v_hc2_norm)) {
        out_v_model = v_mod_norm * inv_wmax;
        out_r_hc2 = v_hc2_norm / v_mod_norm;
        double df_raw = std::max((tr_a * tr_a) / tr_a2, 1.0);

        if (var_scale_sub != nullptr) {
            double s_min_v = std::numeric_limits<double>::infinity();
            double s_max_v = 0.0;
            bool s_ok = true;
            for (size_t i = 0; i < m_sub; ++i) {
                const double si = var_scale_sub[i];
                if (!std::isfinite(si) || !(si > 0.0)) {
                    s_ok = false;
                    break;
                }
                if (si < s_min_v) s_min_v = si;
                if (si > s_max_v) s_max_v = si;
            }
            if (s_ok && s_max_v > 1.05 * s_min_v) {
                // Exact M Sigma M^T Satterthwaite df:
                // (M Sigma M^T)_ij = delta_ij s_i - (s_i + s_j) (U_i . U_j) + (U G_sig)_i . U_j,
                // where G_sig = U^T Sigma U (rk x rk).
                // Diagonal is computed cancellation-free as (1 - h_ii)^2 s_i + sum_{j != i} h_ij^2 s_j.
                for (size_t a = 0; a < rk; ++a) {
                    for (size_t b = 0; b <= a; ++b) {
                        double s = 0.0;
                        for (size_t i = 0; i < m_sub; ++i) {
                            s += var_scale_sub[i] * u_proj[i * rk + a] * u_proj[i * rk + b];
                        }
                        r_mat[a * rk + b] = s;
                        r_mat[b * rk + a] = s;
                    }
                }
                for (size_t i = 0; i < m_sub; ++i) {
                    const double* up_i = u_proj + i * rk;
                    double* ur_i = u_r + i * rk;
                    for (size_t b = 0; b < rk; ++b) {
                        double sr = 0.0;
                        for (size_t a = 0; a < rk; ++a) sr += up_i[a] * r_mat[a * rk + b];
                        ur_i[b] = sr;
                    }
                }
                double tr_a_s = 0.0;
                double tr_a2_s = 0.0;
                splicing_hc2_het_trace_exact(
                    u_proj, u_r, var_scale_sub, g_w, sample_k_df, m_sub, rk,
                    s_min_v, s_max_v, sc, h_diag, tr_a_s, tr_a2_s
                );
                if (std::isfinite(tr_a_s) && tr_a_s > 0.0 && std::isfinite(tr_a2_s) && tr_a2_s > 0.0) {
                    const double df_het = std::max((tr_a_s * tr_a_s) / tr_a2_s, 1.0);
                    df_raw = std::min(df_raw, df_het);
                }
            }
        }

        if (df_cap > 0.0 && std::isfinite(df_cap)) {
            df_raw = std::min(df_raw, std::max(df_cap, 1.0));
        }
        out_df_hc2 = df_raw;
        if (std::isfinite(v_bin_norm) && v_bin_norm > 0.0) {
            out_bin_floor = bb_ql_clamp(v_bin_norm / v_mod_norm, 1e-12, 1.0);
        }
    }
}

// Compute exact null-weight design-space Bell-McCaffrey CR2 + Pustejovsky-Tipton df_cr2
// and cluster replication verification on orthonormal basis U_sub (m_sub x rk).
inline void bb_ql_cr2_null_from_basis(
    const double* u_mat,
    size_t m_sub,
    size_t rk,
    const double* c_sub,
    const double* w_null_sub,
    const double* fac_null_sub,
    const double* u_full_sub,   // nullable if only checking replication
    const double* w_full_sub,   // nullable if only checking replication
    const size_t* row_orig_idx,
    const int32_t* cluster_ptr,
    size_t p_clusters,
    BbQlScratch& sc,
    double& out_r_cr2,
    double& out_df_cr2,
    double& out_v_model,
    double& out_bin_floor,
    double* out_cl_scores,      // nullable (p_clusters)
    bool& out_replicated
) {
    out_replicated = false;
    if (out_cl_scores != nullptr) std::fill_n(out_cl_scores, p_clusters, 0.0);

    double w_max = 0.0;
    for (size_t i = 0; i < m_sub; ++i) {
        const double wi = w_null_sub[i];
        if (!std::isfinite(wi)) return;
        if (wi > w_max) w_max = wi;
    }
    if (!(w_max > 0.0)) return;

    double* wn = sc.w_norm.data();
    const double inv_wmax = 1.0 / w_max;
    const double inv_sqrt_wmax = 1.0 / std::sqrt(w_max);
    for (size_t i = 0; i < m_sub; ++i) {
        wn[i] = (w_null_sub[i] > 0.0) ? (w_null_sub[i] * inv_wmax) : 0.0;
    }

    double* H = sc.h_mat.data();
    for (size_t a = 0; a < rk; ++a) {
        for (size_t b = 0; b <= a; ++b) {
            double s = 0.0;
            for (size_t i = 0; i < m_sub; ++i) {
                s += wn[i] * u_mat[i * rk + a] * u_mat[i * rk + b];
            }
            if (!std::isfinite(s)) return;
            H[a * rk + b] = s;
            H[b * rk + a] = s;
        }
    }

    symmetric_eigh(H, rk, sc.eig_work, sc.eig_vals, sc.eig_vecs);
    double e_min = sc.eig_vals[0];
    double e_max = sc.eig_vals[0];
    for (size_t k = 0; k < rk; ++k) {
        const double ev = sc.eig_vals[k];
        if (!std::isfinite(ev)) return;
        if (ev < e_min) e_min = ev;
        if (ev > e_max) e_max = ev;
    }
    if (!(e_max > 0.0) || !(e_min > 1e-12 * e_max)) return;

    const double* V = sc.eig_vecs.data();
    double* b_half = sc.b_half.data();
    double* H_inv = sc.h_inv.data();
    for (size_t a = 0; a < rk; ++a) {
        for (size_t b = 0; b <= a; ++b) {
            double sb = 0.0;
            double si = 0.0;
            for (size_t k = 0; k < rk; ++k) {
                const double vab = V[a * rk + k] * V[b * rk + k];
                const double ev = sc.eig_vals[k];
                sb += vab / std::sqrt(ev);
                si += vab / ev;
            }
            b_half[a * rk + b] = sb;
            b_half[b * rk + a] = sb;
            H_inv[a * rk + b] = si;
            H_inv[b * rk + a] = si;
        }
    }

    double* v_w = sc.v_w.data();
    double* v_vec = sc.v_vec.data();
    double v_mod_norm = 0.0;
    for (size_t a = 0; a < rk; ++a) {
        double sw = 0.0;
        double sv = 0.0;
        for (size_t b = 0; b < rk; ++b) {
            sw += b_half[a * rk + b] * c_sub[b];
            sv += H_inv[a * rk + b] * c_sub[b];
        }
        v_w[a] = sw;
        v_vec[a] = sv;
        v_mod_norm += sw * sw;
    }
    if (!(std::isfinite(v_mod_norm) && v_mod_norm > 0.0)) return;

    if (fac_null_sub != nullptr) {
        double v_bin_norm = 0.0;
        for (size_t i = 0; i < m_sub; ++i) {
            const double* ui = u_mat + i * rk;
            double ag_i = 0.0;
            for (size_t a = 0; a < rk; ++a) ag_i += ui[a] * v_vec[a];
            v_bin_norm += (ag_i * ag_i) * wn[i] * fac_null_sub[i];
        }
        if (std::isfinite(v_bin_norm) && v_bin_norm > 0.0) {
            out_bin_floor = bb_ql_clamp(v_bin_norm / v_mod_norm, 1e-12, 1.0);
        }
    }

    // Bucket rows by cluster ID
    size_t* cl_cnt = sc.cl_counts.data();
    size_t* cl_off = sc.cl_offsets.data();
    size_t* cl_rows = sc.cl_rows.data();
    std::fill_n(cl_cnt, p_clusters, 0);
    for (size_t i = 0; i < m_sub; ++i) {
        const size_t p = static_cast<size_t>(cluster_ptr[row_orig_idx[i]]);
        ++cl_cnt[p];
    }
    cl_off[0] = 0;
    for (size_t p = 0; p < p_clusters; ++p) cl_off[p + 1] = cl_off[p] + cl_cnt[p];
    std::fill_n(cl_cnt, p_clusters, 0);
    for (size_t i = 0; i < m_sub; ++i) {
        const size_t p = static_cast<size_t>(cluster_ptr[row_orig_idx[i]]);
        cl_rows[cl_off[p] + cl_cnt[p]++] = i;
    }

    const bool compute_scores = (u_full_sub != nullptr && w_full_sub != nullptr);
    double* m_p = sc.m_p.data();
    double* tmp_f = sc.tmp_f.data();
    double* s_p_mat = sc.s_p_mat.data();
    double* g_p = sc.g_p.data();
    double* bg_p = sc.bg_p.data();
    double* vt = sc.vt.data();
    double* bg_t = sc.bg_t.data();
    double* b_t = sc.b_t.data();
    double* b_p = sc.b_p.data();
    double* g_sum = sc.g_sum.data();
    std::fill_n(g_sum, rk * rk, 0.0);

    bool replicated = true;
    size_t n_cov_cl = 0;
    size_t n_active_cl = 0;
    double sum_z2_norm = 0.0;
    double tr_k = 0.0;
    double sum_gpp2 = 0.0;
    double sum_b2_sq = 0.0;

    for (size_t p = 0; p < p_clusters; ++p) {
        const size_t r0 = cl_off[p];
        const size_t r1 = cl_off[p + 1];
        if (r0 == r1) continue;
        ++n_cov_cl;

        std::fill_n(m_p, rk * rk, 0.0);
        if (compute_scores) std::fill_n(g_p, rk, 0.0);

        for (size_t pos = r0; pos < r1; ++pos) {
            const size_t i = cl_rows[pos];
            const double wi = wn[i];
            const double* ui = u_mat + i * rk;
            for (size_t a = 0; a < rk; ++a) {
                const double wuia = wi * ui[a];
                for (size_t b = a; b < rk; ++b) {
                    m_p[a * rk + b] += wuia * ui[b];
                }
            }
            if (compute_scores) {
                const double wf = w_full_sub[i];
                const double s_i = (wi > 0.0 && wf > 0.0)
                    ? (std::sqrt(wi / wf) * u_full_sub[i])
                    : 0.0;
                for (size_t a = 0; a < rk; ++a) g_p[a] += ui[a] * s_i;
            }
        }
        for (size_t a = 0; a < rk; ++a) {
            for (size_t b = 0; b < a; ++b) m_p[a * rk + b] = m_p[b * rk + a];
        }

        // S_p = B_half * M_p * B_half
        for (size_t a = 0; a < rk; ++a) {
            const double* mr = m_p + a * rk;
            for (size_t c = 0; c < rk; ++c) {
                double s = 0.0;
                for (size_t q = 0; q < rk; ++q) s += mr[q] * b_half[q * rk + c];
                tmp_f[a * rk + c] = s;
            }
        }
        for (size_t a = 0; a < rk; ++a) {
            const double* bhr = b_half + a * rk;
            for (size_t c = a; c < rk; ++c) {
                double s = 0.0;
                for (size_t q = 0; q < rk; ++q) s += bhr[q] * tmp_f[q * rk + c];
                s_p_mat[a * rk + c] = s;
                s_p_mat[c * rk + a] = s;
            }
        }
        if (compute_scores) {
            for (size_t a = 0; a < rk; ++a) {
                double s = 0.0;
                for (size_t q = 0; q < rk; ++q) s += b_half[a * rk + q] * g_p[q];
                bg_p[a] = s;
            }
        }

        symmetric_eigh(s_p_mat, rk, sc.eig_work, sc.lam_p, sc.q_p);
        const double* qp = sc.q_p.data();
        double proj_unit_sq = 0.0;
        double cl_info = 0.0;
        for (size_t j = 0; j < rk; ++j) {
            double vtj = 0.0;
            double bgj = 0.0;
            for (size_t r = 0; r < rk; ++r) {
                const double qrj = qp[r * rk + j];
                vtj += qrj * v_w[r];
                if (compute_scores) bgj += qrj * bg_p[r];
            }
            vt[j] = vtj;
            bg_t[j] = bgj;
            if (sc.lam_p[j] >= 1.0 - 1e-6) proj_unit_sq += vtj * vtj;
            if (sc.lam_p[j] > 0.0) cl_info += sc.lam_p[j] * vtj * vtj;
        }
        if (proj_unit_sq > 1e-8 * v_mod_norm) {
            replicated = false;
            break;
        }
        if (cl_info > 1e-30 * v_mod_norm) ++n_active_cl;

        double z_p_norm = 0.0;
        double g_pp = 0.0;
        double b2 = 0.0;
        for (size_t j = 0; j < rk; ++j) {
            const bool is_unit = (sc.lam_p[j] >= 1.0 - 1e-6);
            const double lj = bb_ql_clamp(sc.lam_p[j], 0.0, 1.0 - 1e-12);
            const double inv_s = is_unit ? 0.0 : (1.0 / std::sqrt(1.0 - lj));
            if (compute_scores) z_p_norm += inv_s * vt[j] * bg_t[j];
            const double aj = inv_s * vt[j];
            const double bj = lj * aj;
            b_t[j] = bj;
            if (!is_unit) g_pp += lj * (vt[j] * vt[j]);
            b2 += bj * bj;
        }
        if (compute_scores) {
            sum_z2_norm += z_p_norm * z_p_norm;
            if (out_cl_scores != nullptr) {
                out_cl_scores[p] = z_p_norm * inv_sqrt_wmax;
            }
        }
        tr_k += g_pp;
        sum_gpp2 += g_pp * g_pp;
        sum_b2_sq += b2 * b2;

        for (size_t r = 0; r < rk; ++r) {
            double s = 0.0;
            const double* qr = qp + r * rk;
            for (size_t j = 0; j < rk; ++j) s += qr[j] * b_t[j];
            b_p[r] = s;
        }
        for (size_t r = 0; r < rk; ++r) {
            const double bpr = b_p[r];
            double* gs_row = g_sum + r * rk;
            for (size_t c = r; c < rk; ++c) gs_row[c] += bpr * b_p[c];
        }
    }

    if (!replicated) {
        if (out_cl_scores != nullptr) std::fill_n(out_cl_scores, p_clusters, 0.0);
        return;
    }

    double g_frob2 = 0.0;
    for (size_t r = 0; r < rk; ++r) {
        const double diag = g_sum[r * rk + r];
        g_frob2 += diag * diag;
        for (size_t c = r + 1; c < rk; ++c) {
            const double off = g_sum[r * rk + c];
            g_frob2 += 2.0 * off * off;
        }
    }
    const double off_frob2 = std::max(g_frob2 - sum_b2_sq, 0.0);
    const double tr_k2 = sum_gpp2 + off_frob2;
    const double df_raw = (tr_k > 1e-30 && tr_k2 > 1e-30) ? ((tr_k * tr_k) / tr_k2) : 0.0;
    replicated = (n_cov_cl >= 2) && (n_active_cl >= 2) && (df_raw >= 1.0 - 1e-5);
    out_replicated = replicated;

    if (!replicated) {
        if (out_cl_scores != nullptr) std::fill_n(out_cl_scores, p_clusters, 0.0);
        return;
    }

    if (compute_scores && std::isfinite(sum_z2_norm)) {
        out_v_model = v_mod_norm * inv_wmax;
        out_r_cr2 = sum_z2_norm / v_mod_norm;
        out_df_cr2 = std::max(df_raw, 1.0);
    }
}

}  // namespace

extern "C" {

int quickmaffs_bb_ql_profile_f64(
    const double* k_ptr,
    const double* n_ptr,
    const double* q_full_ptr,
    const double* q_null_ptr,
    const double* phi_ptr,
    const uint8_t* bmask_null_ptr,
    const uint8_t* bmask_full_ptr,
    const uint8_t* csep_ptr,
    const int32_t* cluster_ptr,
    size_t e_count,
    size_t m,
    size_t f,
    size_t p_clusters,
    int phi_2d,
    int max_iter,
    double tol,
    int compute_hc2,
    size_t n_threads,
    double* out_dev_null,
    double* out_dev_full,
    double* out_psi_null,
    double* out_psi_full,
    double* out_gamma_full,
    double* out_null_score,
    double* out_hat_full,
    double* out_pear_full,
    double* out_bin_floor,
    double* out_r_hc2_null,
    double* out_df_hc2_null,
    double* out_v_model_null,
    double* out_cluster_scores,
    uint8_t* out_cluster_rep,
    double* out_csep_s2_cl,
    double* out_csep_df_cl,
    uint8_t* out_conv_null,
    uint8_t* out_conv_full
) {
    if (!k_ptr || !n_ptr || !q_full_ptr || !phi_ptr || !out_dev_null || !out_dev_full) {
        return -1;
    }
    if (f > 1 && !q_null_ptr) return -1;
    if (m < 1 || f < 1 || f > m || max_iter < 1 || !std::isfinite(tol) || tol <= 0.0) {
        return -2;
    }
    if (phi_2d != 0 && phi_2d != 1) return -2;
    const bool has_clusters = (cluster_ptr != nullptr);
    if (has_clusters) {
        if (p_clusters < 2) return -2;
        for (size_t i = 0; i < m; ++i) {
            if (cluster_ptr[i] < 0 || static_cast<size_t>(cluster_ptr[i]) >= p_clusters) {
                return -2;
            }
        }
    } else if (p_clusters != 0) {
        return -2;
    }
    if (e_count == 0) return 0;

    // Overflow checks on buffer indexing and scratch allocations
    const size_t max_sz = std::numeric_limits<size_t>::max();
    if (e_count > max_sz / m || e_count > max_sz / f ||
        m > max_sz / f || f > max_sz / f ||
        (has_clusters && (e_count > max_sz / p_clusters || p_clusters > max_sz / f || p_clusters == max_sz))) {
        return -3;
    }

    [[maybe_unused]] int eff_threads = 1;
#ifdef _OPENMP
    const int max_t = std::max(omp_get_max_threads(), 1);
    eff_threads = (n_threads > 0) ? static_cast<int>(std::min<size_t>(n_threads, static_cast<size_t>(max_t))) : max_t;
    if (eff_threads < 1) eff_threads = 1;
#else
    (void)n_threads;
#endif

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const size_t p_alloc = has_clusters ? p_clusters : 1;
    int err_flag = 0;

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads) if (e_count >= 32 && eff_threads > 1)
#endif
    {
        bool sc_ok = false;
        std::unique_ptr<BbQlScratch> sc_ptr;
        try {
            sc_ptr = std::make_unique<BbQlScratch>(m, f, p_alloc);
            sc_ok = true;
        } catch (...) {
#ifdef _OPENMP
            #pragma omp atomic write
#endif
            err_flag = -4;
        }

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 32)
#endif
        for (size_t e = 0; e < e_count; ++e) {
            if (!sc_ok) continue;
            BbQlScratch& sc = *sc_ptr;
            const double* k_row = k_ptr + e * m;
            const double* n_row = n_ptr + e * m;
            const double* phi_row = phi_2d ? (phi_ptr + e * m) : nullptr;
            const double phi_scalar = phi_2d ? 0.0 : phi_ptr[e];
            const uint8_t* bn_row = bmask_null_ptr ? (bmask_null_ptr + e * m) : nullptr;
            const uint8_t* bf_row = bmask_full_ptr ? (bmask_full_ptr + e * m) : nullptr;
            const bool is_csep = (csep_ptr != nullptr) ? (csep_ptr[e] != 0) : false;

            // Default output initialization
            out_dev_null[e] = qnan;
            out_dev_full[e] = qnan;
            if (out_psi_null) std::fill_n(out_psi_null + e * m, m, qnan);
            if (out_psi_full) std::fill_n(out_psi_full + e * m, m, qnan);
            if (out_gamma_full) std::fill_n(out_gamma_full + e * f, f, qnan);
            if (out_null_score) out_null_score[e] = qnan;
            if (out_hat_full) std::fill_n(out_hat_full + e * m, m, qnan);
            if (out_pear_full) out_pear_full[e] = qnan;
            if (out_bin_floor) out_bin_floor[e] = qnan;
            if (out_r_hc2_null) out_r_hc2_null[e] = qnan;
            if (out_df_hc2_null) out_df_hc2_null[e] = qnan;
            if (out_v_model_null) out_v_model_null[e] = qnan;
            if (out_cluster_scores && has_clusters) {
                std::fill_n(out_cluster_scores + e * p_clusters, p_clusters, 0.0);
            }
            if (out_cluster_rep) out_cluster_rep[e] = 0;
            if (out_csep_s2_cl) out_csep_s2_cl[e] = qnan;
            if (out_csep_df_cl) out_csep_df_cl[e] = 0.0;
            if (out_conv_null) out_conv_null[e] = 0;
            if (out_conv_full) out_conv_full[e] = 0;

            bool row_ok = true;
            if (!phi_2d && (!std::isfinite(phi_scalar) || phi_scalar < 0.0)) {
                row_ok = false;
            }
            for (size_t i = 0; i < m && row_ok; ++i) {
                const double ki = k_row[i];
                const double ni = n_row[i];
                const double phii = phi_2d ? phi_row[i] : phi_scalar;
                if (!std::isfinite(ki) || !std::isfinite(ni) || !std::isfinite(phii) ||
                    !(ni > 0.0) || ki < 0.0 || ki > ni || phii < 0.0) {
                    row_ok = false;
                }
            }
            if (!row_ok) continue;

            // --- 1. Null model fit ---
            size_t m_null = 0;
            for (size_t i = 0; i < m; ++i) {
                if (bn_row == nullptr || bn_row[i] == 0) {
                    sc.idx_null[m_null++] = i;
                }
            }

            double dev_null = 0.0;
            bool conv_null = true;
            for (size_t i = 0; i < m; ++i) {
                sc.eta_null[i] = (k_row[i] <= 0.0) ? -500.0 : 500.0;
            }

            if (f == 1) {
                // Single-column design (H0: eta == 0)
                dev_null = 0.0;
                for (size_t i = 0; i < m; ++i) {
                    sc.eta_null[i] = 0.0;
                    const double phii = phi_2d ? phi_row[i] : phi_scalar;
                    dev_null += bb_ql_pair_nb_dev_elem(k_row[i], n_row[i], 0.0, phii);
                }
                conv_null = true;
            } else if (m_null > 0) {
                size_t rk_null = 0;
                bool dummy_ident = false;
                bb_ql_extract_sub_basis(
                    q_null_ptr, m, f - 1, sc.idx_null.data(), m_null, false,
                    sc, sc.u_null.data(), rk_null, nullptr, dummy_ident
                );
                for (size_t t = 0; t < m_null; ++t) {
                    const size_t i = sc.idx_null[t];
                    sc.k_sub[t] = k_row[i];
                    sc.n_sub[t] = n_row[i];
                    sc.phi_sub[t] = phi_2d ? phi_row[i] : phi_scalar;
                }
                bb_ql_fit_on_basis(
                    sc.k_sub.data(), sc.n_sub.data(), sc.phi_sub.data(),
                    sc.u_null.data(), m_null, rk_null, nullptr,
                    max_iter, tol, sc, sc.gamma_cur.data(), sc.eta_sub.data(),
                    dev_null, conv_null
                );
                for (size_t t = 0; t < m_null; ++t) {
                    sc.eta_null[sc.idx_null[t]] = sc.eta_sub[t];
                }
            }

            // Null psi, null weights, null fac, and exact Rao contrast score
            double null_score = 0.0;
            double sum_fac_null = 0.0;
            size_t cnt_fac_null = 0;
            for (size_t i = 0; i < m; ++i) {
                const bool is_bn = (bn_row != nullptr && bn_row[i] != 0) && (f > 1);
                if (is_bn) {
                    sc.w_null_all[i] = 0.0;
                    sc.fac_null_all[i] = 1.0;
                    if (out_psi_null) out_psi_null[e * m + i] = (k_row[i] <= 0.0) ? 0.0 : 1.0;
                } else {
                    const double phii = phi_2d ? phi_row[i] : phi_scalar;
                    double p0, q0;
                    bb_ql_expit_pair(sc.eta_null[i], p0, q0);
                    if (out_psi_null) out_psi_null[e * m + i] = p0;
                    double u0, w0, fac0, diff0;
                    bb_ql_score_weight(k_row[i], n_row[i], sc.eta_null[i], phii, u0, w0, fac0, diff0);
                    sc.w_null_all[i] = w0;
                    sc.fac_null_all[i] = fac0;
                    null_score += q_full_ptr[i * f + (f - 1)] * u0;
                    sum_fac_null += fac0;
                    ++cnt_fac_null;
                }
            }
            const double default_bin_floor = (cnt_fac_null > 0)
                ? bb_ql_clamp(sum_fac_null / static_cast<double>(cnt_fac_null), 1e-12, 1.0)
                : 1.0;

            out_dev_null[e] = dev_null;
            if (out_null_score) out_null_score[e] = null_score;
            if (out_conv_null) out_conv_null[e] = conv_null ? 1 : 0;
            if (out_bin_floor) out_bin_floor[e] = default_bin_floor;

            // --- 2. Full model fit ---
            size_t m_full = 0;
            for (size_t i = 0; i < m; ++i) {
                if (bf_row == nullptr || bf_row[i] == 0) {
                    sc.idx_full[m_full++] = i;
                }
            }

            double dev_full = 0.0;
            bool conv_full = true;
            size_t rk_full = 0;
            bool c_sub_ident = false;

            for (size_t i = 0; i < m; ++i) {
                sc.eta_full[i] = (k_row[i] <= 0.0) ? -500.0 : 500.0;
            }

            if (m_full > 0) {
                bb_ql_extract_sub_basis(
                    q_full_ptr, m, f, sc.idx_full.data(), m_full, (compute_hc2 != 0),
                    sc, sc.u_full.data(), rk_full, sc.c_sub.data(), c_sub_ident
                );
                for (size_t t = 0; t < m_full; ++t) {
                    const size_t i = sc.idx_full[t];
                    sc.k_sub[t] = k_row[i];
                    sc.n_sub[t] = n_row[i];
                    sc.phi_sub[t] = phi_2d ? phi_row[i] : phi_scalar;
                }

                // Warm-start full fit from exact null fit restricted to I_full
                for (size_t j = 0; j < rk_full; ++j) sc.gamma_alt[j] = 0.0;
                for (size_t t = 0; t < m_full; ++t) {
                    const double en = sc.eta_null[sc.idx_full[t]];
                    const double* ut = sc.u_full.data() + t * rk_full;
                    for (size_t j = 0; j < rk_full; ++j) sc.gamma_alt[j] += ut[j] * en;
                }
                bb_ql_fit_on_basis(
                    sc.k_sub.data(), sc.n_sub.data(), sc.phi_sub.data(),
                    sc.u_full.data(), m_full, rk_full, sc.gamma_alt.data(),
                    max_iter, tol, sc, sc.gamma_cur.data(), sc.eta_sub.data(),
                    dev_full, conv_full
                );
                for (size_t t = 0; t < m_full; ++t) {
                    sc.eta_full[sc.idx_full[t]] = sc.eta_sub[t];
                }
            }

            if (std::isfinite(dev_full) && std::isfinite(dev_null) && dev_full > dev_null) {
                dev_full = dev_null;
            }
            out_dev_full[e] = dev_full;
            if (out_conv_full) out_conv_full[e] = conv_full ? 1 : 0;

            // Full psi, Pearson sum, full scores/weights/deviance residuals on I_full
            if (out_psi_full) {
                for (size_t i = 0; i < m; ++i) {
                    if (bf_row != nullptr && bf_row[i] != 0) {
                        out_psi_full[e * m + i] = (k_row[i] <= 0.0) ? 0.0 : 1.0;
                    } else {
                        double pf, qf;
                        bb_ql_expit_pair(sc.eta_full[i], pf, qf);
                        out_psi_full[e * m + i] = pf;
                    }
                }
            }

            double pear_sum = 0.0;
            for (size_t t = 0; t < m_full; ++t) {
                const size_t i = sc.idx_full[t];
                const double phii = sc.phi_sub[t];
                double uf, wf, facf, difff;
                bb_ql_score_weight(sc.k_sub[t], sc.n_sub[t], sc.eta_full[i], phii, uf, wf, facf, difff);
                sc.u_full_sub[t] = uf;
                sc.w_full_sub[t] = wf;
                if (wf > 0.0) {
                    pear_sum += (uf * uf) / wf;
                }
                if (compute_hc2 != 0) {
                    sc.d_obs_sub[t] = bb_ql_pair_nb_dev_elem(sc.k_sub[t], sc.n_sub[t], sc.eta_full[i], phii);
                }
            }
            if (out_pear_full) out_pear_full[e] = pear_sum;

            // Full gamma in Q_full coordinates:
            // - Interior events: exact MLE sc.gamma_cur directly.
            // - Boundary events: preserve EXACT fitted logits eta_full on I_full via
            //   gamma_info = V_keep (gamma_sub / s_keep), and fit Jeffreys boundary logits
            //   STRICTLY within ker(Q_full[I_full]) = span(V_null) so nuisance-only
            //   separation can NEVER overwrite estimable treatment effects!
            if (out_gamma_full) {
                double* g_out = out_gamma_full + e * f;
                if (m_full == m && rk_full == f) {
                    std::copy_n(sc.gamma_cur.data(), f, g_out);
                } else if (m_full == 0 || rk_full == 0) {
                    std::fill_n(g_out, f, 0.0);
                    for (size_t i = 0; i < m; ++i) {
                        const double eta_j = (k_row[i] <= 0.0)
                            ? std::log(0.5 / (n_row[i] + 0.5))
                            : std::log((n_row[i] + 0.5) / 0.5);
                        const double* qi = q_full_ptr + i * f;
                        for (size_t j = 0; j < f; ++j) g_out[j] += qi[j] * eta_j;
                    }
                } else {
                    // Recover exact gamma_info in row(Q_full[I_full]) from sc.v_svd and sc.s_svd
                    double s_max_f = 0.0;
                    for (size_t k = 0; k < f; ++k) {
                        if (sc.s_svd[k] > s_max_f) s_max_f = sc.s_svd[k];
                    }
                    const double tol_rk_f = static_cast<double>(std::max(m_full, f)) *
                                            std::numeric_limits<double>::epsilon() * s_max_f;
                    std::fill_n(g_out, f, 0.0);
                    size_t dst_k = 0;
                    size_t d_sep = 0;
                    for (size_t k = 0; k < f; ++k) {
                        if (sc.s_svd[k] > tol_rk_f) {
                            const double coeff = sc.gamma_cur[dst_k++] / sc.s_svd[k];
                            for (size_t r = 0; r < f; ++r) {
                                g_out[r] += sc.v_svd[r * f + k] * coeff;
                            }
                        } else {
                            // Store null basis columns V_null in sc.b_half (f x d_sep, col-packed)
                            for (size_t r = 0; r < f; ++r) {
                                sc.b_half[r * f + d_sep] = sc.v_svd[r * f + k];
                            }
                            ++d_sep;
                        }
                    }
                    if (d_sep > 0 && m_full < m) {
                        // Fit residual Jeffreys boundary logits strictly inside ker(Q_full[I_full])
                        double* BtB = sc.h_mat.data();
                        double* Btr = sc.grad.data();
                        std::fill_n(BtB, d_sep * d_sep, 0.0);
                        std::fill_n(Btr, d_sep, 0.0);
                        for (size_t i = 0; i < m; ++i) {
                            if (bf_row == nullptr || bf_row[i] == 0) continue;
                            const double* qi = q_full_ptr + i * f;
                            double eta_info_i = 0.0;
                            for (size_t r = 0; r < f; ++r) eta_info_i += qi[r] * g_out[r];
                            const double eta_j = (k_row[i] <= 0.0)
                                ? std::log(0.5 / (n_row[i] + 0.5))
                                : std::log((n_row[i] + 0.5) / 0.5);
                            const double res_i = eta_j - eta_info_i;
                            for (size_t a = 0; a < d_sep; ++a) {
                                double ba = 0.0;
                                for (size_t r = 0; r < f; ++r) ba += qi[r] * sc.b_half[r * f + a];
                                sc.v_vec[a] = ba;
                                Btr[a] += ba * res_i;
                            }
                            for (size_t a = 0; a < d_sep; ++a) {
                                for (size_t b = a; b < d_sep; ++b) {
                                    BtB[a * d_sep + b] += sc.v_vec[a] * sc.v_vec[b];
                                }
                            }
                        }
                        for (size_t a = 0; a < d_sep; ++a) {
                            for (size_t b = 0; b < a; ++b) BtB[a * d_sep + b] = BtB[b * d_sep + a];
                        }
                        symmetric_eigh(BtB, d_sep, sc.eig_work, sc.eig_vals, sc.eig_vecs);
                        double emax_b = 0.0;
                        for (size_t k = 0; k < d_sep; ++k) {
                            if (std::isfinite(sc.eig_vals[k]) && sc.eig_vals[k] > emax_b) emax_b = sc.eig_vals[k];
                        }
                        if (emax_b > 0.0) {
                            const double cut_b = 1e-12 * emax_b;
                            double* alpha_s = sc.delta.data();
                            std::fill_n(alpha_s, d_sep, 0.0);
                            for (size_t k = 0; k < d_sep; ++k) {
                                if (!(sc.eig_vals[k] > cut_b)) continue;
                                double dot = 0.0;
                                for (size_t a = 0; a < d_sep; ++a) dot += sc.eig_vecs[a * d_sep + k] * Btr[a];
                                const double coeff = dot / sc.eig_vals[k];
                                for (size_t a = 0; a < d_sep; ++a) alpha_s[a] += sc.eig_vecs[a * d_sep + k] * coeff;
                            }
                            for (size_t r = 0; r < f; ++r) {
                                double add = 0.0;
                                for (size_t a = 0; a < d_sep; ++a) add += sc.b_half[r * f + a] * alpha_s[a];
                                g_out[r] += add;
                            }
                        }
                    }
                }
            }

            // Optional full-model hat diagonal (for Pass-1 dispersion estimation)
            if (out_hat_full) {
                double* h_out = out_hat_full + e * m;
                std::fill_n(h_out, m, 1.0);
                if (m_full > 0 && rk_full > 0) {
                    double w_max_f = 0.0;
                    for (size_t t = 0; t < m_full; ++t) {
                        if (sc.w_full_sub[t] > w_max_f) w_max_f = sc.w_full_sub[t];
                    }
                    if (w_max_f > 0.0) {
                        const double inv_wf = 1.0 / w_max_f;
                        double* H = sc.h_mat.data();
                        for (size_t a = 0; a < rk_full; ++a) {
                            for (size_t b = 0; b <= a; ++b) {
                                double s = 0.0;
                                for (size_t t = 0; t < m_full; ++t) {
                                    s += (sc.w_full_sub[t] * inv_wf) *
                                         sc.u_full[t * rk_full + a] * sc.u_full[t * rk_full + b];
                                }
                                H[a * rk_full + b] = s;
                                H[b * rk_full + a] = s;
                            }
                        }
                        symmetric_eigh(H, rk_full, sc.eig_work, sc.eig_vals, sc.eig_vecs);
                        double emax = 0.0;
                        for (size_t k = 0; k < rk_full; ++k) {
                            if (std::isfinite(sc.eig_vals[k]) && sc.eig_vals[k] > emax) emax = sc.eig_vals[k];
                        }
                        if (emax > 0.0) {
                            const double cut = 1e-12 * emax;
                            const double* V = sc.eig_vecs.data();
                            for (size_t t = 0; t < m_full; ++t) {
                                const double* ut = sc.u_full.data() + t * rk_full;
                                double qf = 0.0;
                                for (size_t k = 0; k < rk_full; ++k) {
                                    if (!(sc.eig_vals[k] > cut)) continue;
                                    double dv = 0.0;
                                    for (size_t a = 0; a < rk_full; ++a) dv += ut[a] * V[a * rk_full + k];
                                    qf += (dv * dv) / sc.eig_vals[k];
                                }
                                const double hi = (sc.w_full_sub[t] * inv_wf) * qf;
                                h_out[sc.idx_full[t]] = bb_ql_clamp(hi, 0.0, 1.0 - 1e-12);
                            }
                        }
                    }
                }
            }

            // --- 3. HC2 / CR2 guard (Pass 2) ---
            if (compute_hc2 == 0) continue;

            if (!has_clusters) {
                if (!is_csep && c_sub_ident && rk_full > 0 && m_full > rk_full) {
                    for (size_t t = 0; t < m_full; ++t) {
                        const size_t i = sc.idx_full[t];
                        sc.w_sub[t] = sc.w_null_all[i];
                        sc.fac_sub[t] = sc.fac_null_all[i];
                    }
                    double r_hc2 = qnan, df_hc2 = qnan, v_mod = qnan, bf_val = default_bin_floor;
                    bb_ql_hc2_null_from_basis(
                        sc.u_full.data(), m_full, rk_full, sc.c_sub.data(),
                        sc.w_sub.data(), sc.fac_sub.data(), sc.d_obs_sub.data(),
                        sc, r_hc2, df_hc2, v_mod, bf_val
                    );
                    if (out_r_hc2_null) out_r_hc2_null[e] = r_hc2;
                    if (out_df_hc2_null) out_df_hc2_null[e] = df_hc2;
                    if (out_v_model_null) out_v_model_null[e] = v_mod;
                    if (out_bin_floor) out_bin_floor[e] = bf_val;
                }
            } else {
                // Clustered design: CR2 for non-separated events; null-weight replication +
                // cluster-aggregated informative score variance for contrast-separated events.
                if (!is_csep && c_sub_ident && rk_full > 0 && m_full > rk_full) {
                    for (size_t t = 0; t < m_full; ++t) {
                        const size_t i = sc.idx_full[t];
                        sc.w_sub[t] = sc.w_null_all[i];
                        sc.fac_sub[t] = sc.fac_null_all[i];
                    }
                    double r_cr2 = qnan, df_cr2 = qnan, v_mod = qnan, bf_val = default_bin_floor;
                    bool rep = false;
                    bb_ql_cr2_null_from_basis(
                        sc.u_full.data(), m_full, rk_full, sc.c_sub.data(),
                        sc.w_sub.data(), sc.fac_sub.data(),
                        sc.u_full_sub.data(), sc.w_full_sub.data(),
                        sc.idx_full.data(), cluster_ptr, p_clusters,
                        sc, r_cr2, df_cr2, v_mod, bf_val,
                        out_cluster_scores ? (out_cluster_scores + e * p_clusters) : nullptr,
                        rep
                    );
                    if (out_cluster_rep) out_cluster_rep[e] = rep ? 1 : 0;
                    if (rep) {
                        if (out_r_hc2_null) out_r_hc2_null[e] = r_cr2;
                        if (out_df_hc2_null) out_df_hc2_null[e] = df_cr2;
                        if (out_v_model_null) out_v_model_null[e] = v_mod;
                        if (out_bin_floor) out_bin_floor[e] = bf_val;
                    }
                } else {
                    // Contrast-separated (or boundary-saturated) clustered event:
                    // Step A: verify cluster replication on all null-informative rows I_null
                    bool rep = false;
                    if (m_null > 0) {
                        size_t rk_nf = 0;
                        bool c_nf_ident = false;
                        bb_ql_extract_sub_basis(
                            q_full_ptr, m, f, sc.idx_null.data(), m_null, true,
                            sc, sc.u_nf.data(), rk_nf, sc.c_nf.data(), c_nf_ident
                        );
                        if (c_nf_ident && rk_nf > 0 && m_null > rk_nf) {
                            for (size_t t = 0; t < m_null; ++t) {
                                const size_t i = sc.idx_null[t];
                                sc.w_sub[t] = sc.w_null_all[i];
                                sc.fac_sub[t] = sc.fac_null_all[i];
                            }
                            double d1 = qnan, d2 = qnan, d3 = qnan, bf_val = default_bin_floor;
                            bb_ql_cr2_null_from_basis(
                                sc.u_nf.data(), m_null, rk_nf, sc.c_nf.data(),
                                sc.w_sub.data(), sc.fac_sub.data(),
                                nullptr, nullptr,
                                sc.idx_null.data(), cluster_ptr, p_clusters,
                                sc, d1, d2, d3, bf_val, nullptr, rep
                            );
                            if (rep && out_bin_floor) out_bin_floor[e] = bf_val;
                        }
                    }
                    if (out_cluster_rep) out_cluster_rep[e] = rep ? 1 : 0;

                    // Step B: design-space invariant cluster-aggregated informative score variance on I_full:
                    // For each cluster p, g_p = sum_{t in p} U_full[t] * u_full[t] and
                    // M_p = sum_{t in p} w_full[t] * U_full[t] U_full[t]^T are strictly invariant under
                    // simultaneous row-sign / complement flips (x_i -> -x_i, k_i -> n_i - k_i).
                    // Under Cov(g_p^raw) = tau^2 M_p, E[g_p^T M_p^+ g_p] = tau^2 * (rank(M_p) - tr(H^{-1} M_p)).
                    if (rep && m_full > 0 && rk_full > 0) {
                        double w_max_f = 0.0;
                        for (size_t t = 0; t < m_full; ++t) {
                            if (sc.w_full_sub[t] > w_max_f) w_max_f = sc.w_full_sub[t];
                        }
                        if (w_max_f > 0.0) {
                            const double inv_wf = 1.0 / w_max_f;
                            double* H = sc.h_mat.data();
                            for (size_t a = 0; a < rk_full; ++a) {
                                for (size_t b = 0; b <= a; ++b) {
                                    double s = 0.0;
                                    for (size_t t = 0; t < m_full; ++t) {
                                        s += (sc.w_full_sub[t] * inv_wf) *
                                             sc.u_full[t * rk_full + a] * sc.u_full[t * rk_full + b];
                                    }
                                    H[a * rk_full + b] = s;
                                    H[b * rk_full + a] = s;
                                }
                            }
                            symmetric_eigh(H, rk_full, sc.eig_work, sc.eig_vals, sc.eig_vecs);
                            double emax = 0.0;
                            for (size_t k = 0; k < rk_full; ++k) {
                                if (std::isfinite(sc.eig_vals[k]) && sc.eig_vals[k] > emax) emax = sc.eig_vals[k];
                            }
                            if (emax > 0.0) {
                                const double cut_h = 1e-12 * emax;
                                const double* Vh = sc.eig_vecs.data();
                                double* H_inv = sc.h_inv.data();
                                for (size_t a = 0; a < rk_full; ++a) {
                                    for (size_t b = 0; b <= a; ++b) {
                                        double s = 0.0;
                                        for (size_t k = 0; k < rk_full; ++k) {
                                            if (sc.eig_vals[k] > cut_h) {
                                                s += (Vh[a * rk_full + k] * Vh[b * rk_full + k]) / sc.eig_vals[k];
                                            }
                                        }
                                        H_inv[a * rk_full + b] = s;
                                        H_inv[b * rk_full + a] = s;
                                    }
                                }

                                // Bucket informative rows by cluster ID
                                size_t* cl_cnt = sc.cl_counts.data();
                                size_t* cl_off = sc.cl_offsets.data();
                                size_t* cl_rows = sc.cl_rows.data();
                                std::fill_n(cl_cnt, p_clusters, 0);
                                for (size_t t = 0; t < m_full; ++t) {
                                    ++cl_cnt[static_cast<size_t>(cluster_ptr[sc.idx_full[t]])];
                                }
                                cl_off[0] = 0;
                                for (size_t p = 0; p < p_clusters; ++p) cl_off[p + 1] = cl_off[p] + cl_cnt[p];
                                std::fill_n(cl_cnt, p_clusters, 0);
                                for (size_t t = 0; t < m_full; ++t) {
                                    const size_t p = static_cast<size_t>(cluster_ptr[sc.idx_full[t]]);
                                    cl_rows[cl_off[p] + cl_cnt[p]++] = t;
                                }

                                double* m_p = sc.m_p.data();
                                double* g_p = sc.g_p.data();
                                double num_cl = 0.0;
                                double df_cl = 0.0;
                                for (size_t p = 0; p < p_clusters; ++p) {
                                    const size_t r0 = cl_off[p];
                                    const size_t r1 = cl_off[p + 1];
                                    if (r0 == r1) continue;
                                    std::fill_n(m_p, rk_full * rk_full, 0.0);
                                    std::fill_n(g_p, rk_full, 0.0);
                                    for (size_t pos = r0; pos < r1; ++pos) {
                                        const size_t t = cl_rows[pos];
                                        const double wn_t = sc.w_full_sub[t] * inv_wf;
                                        const double u_t = sc.u_full_sub[t];
                                        const double* ut = sc.u_full.data() + t * rk_full;
                                        for (size_t a = 0; a < rk_full; ++a) {
                                            g_p[a] += ut[a] * u_t;
                                            const double wua = wn_t * ut[a];
                                            for (size_t b = a; b < rk_full; ++b) {
                                                m_p[a * rk_full + b] += wua * ut[b];
                                            }
                                        }
                                    }
                                    for (size_t a = 0; a < rk_full; ++a) {
                                        for (size_t b = 0; b < a; ++b) m_p[a * rk_full + b] = m_p[b * rk_full + a];
                                    }
                                    symmetric_eigh(m_p, rk_full, sc.eig_work, sc.lam_p, sc.q_p);
                                    double emax_p = 0.0;
                                    for (size_t k = 0; k < rk_full; ++k) {
                                        if (std::isfinite(sc.lam_p[k]) && sc.lam_p[k] > emax_p) emax_p = sc.lam_p[k];
                                    }
                                    if (!(emax_p > cut_h)) continue;
                                    const double cut_p = 1e-12 * emax_p;
                                    size_t r_p = 0;
                                    double q_p_val = 0.0;
                                    const double* qp = sc.q_p.data();
                                    for (size_t k = 0; k < rk_full; ++k) {
                                        if (!(sc.lam_p[k] > cut_p)) continue;
                                        ++r_p;
                                        double dg = 0.0;
                                        for (size_t a = 0; a < rk_full; ++a) dg += qp[a * rk_full + k] * g_p[a];
                                        q_p_val += (dg * dg) / (sc.lam_p[k] * w_max_f);
                                    }
                                    double tr_hm = 0.0;
                                    for (size_t a = 0; a < rk_full; ++a) {
                                        for (size_t b = 0; b < rk_full; ++b) {
                                            tr_hm += H_inv[a * rk_full + b] * m_p[a * rk_full + b];
                                        }
                                    }
                                    const double df_p = std::max(static_cast<double>(r_p) - bb_ql_clamp(tr_hm, 0.0, static_cast<double>(r_p)), 0.0);
                                    df_cl += df_p;
                                    num_cl += q_p_val;
                                }
                                if (df_cl > 1e-6 && std::isfinite(num_cl)) {
                                    if (out_csep_df_cl) out_csep_df_cl[e] = df_cl;
                                    if (out_csep_s2_cl) out_csep_s2_cl[e] = num_cl / df_cl;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return err_flag;
}

}  // extern "C"

namespace {

struct BbBdScratch {
    std::vector<double> g_mat;
    std::vector<double> eig_work;
    std::vector<double> eig_vals;
    std::vector<double> eig_vecs;
    std::vector<double> w_svd;
    std::vector<double> v_svd;
    std::vector<double> s_svd;
    std::vector<double> n_pos;
    std::vector<double> r_act;
    std::vector<double> witnesses;
    std::vector<double> a_nnls;
    std::vector<double> b_nnls;
    std::vector<double> u_nnls;
    std::vector<double> s_nnls;
    std::vector<double> resid_nnls;
    std::vector<double> grad_nnls;
    std::vector<double> v_vec;
    std::vector<double> lstsq_w;
    std::vector<double> lstsq_v;
    std::vector<double> lstsq_s;
    std::vector<double> s_pass;
    std::vector<size_t> b_act;
    std::vector<size_t> pass_idx;
    std::vector<uint8_t> certified;
    std::vector<uint8_t> passive;

    BbBdScratch(size_t m, size_t f)
        : g_mat(f * f),
          eig_work(f * f),
          eig_vals(f),
          eig_vecs(f * f),
          w_svd(m * f),
          v_svd(f * f),
          s_svd(f),
          n_pos(f * f),
          r_act(m * f),
          witnesses(m * f),
          a_nnls(f * m),
          b_nnls(f),
          u_nnls(m),
          s_nnls(m),
          resid_nnls(f),
          grad_nnls(m),
          v_vec(f),
          lstsq_w(m * f),
          lstsq_v(f * f),
          lstsq_s(f),
          s_pass(m),
          b_act(m),
          pass_idx(m),
          certified(m),
          passive(m) {}
};

// One-sided Jacobi thin SVD on W (nrows x ncols, row-major, ncols <= nrows or general).
// Overwrites W with U * diag(s), writes orthogonal V (ncols x ncols) and s (ncols).
inline void bb_bd_jacobi_svd(
    double* W,
    size_t nrows,
    size_t ncols,
    double* V,
    double* s_vals
) {
    std::fill_n(V, ncols * ncols, 0.0);
    for (size_t j = 0; j < ncols; ++j) V[j * ncols + j] = 1.0;
    if (nrows == 0 || ncols == 0) {
        std::fill_n(s_vals, ncols, 0.0);
        return;
    }
    for (int sweep = 0; sweep < 60; ++sweep) {
        bool rotated = false;
        for (size_t p = 0; p < ncols; ++p) {
            for (size_t q = p + 1; q < ncols; ++q) {
                double alpha = 0.0, beta = 0.0, gamma = 0.0;
                for (size_t i = 0; i < nrows; ++i) {
                    const double wp = W[i * ncols + p];
                    const double wq = W[i * ncols + q];
                    alpha += wp * wp;
                    beta += wq * wq;
                    gamma += wp * wq;
                }
                if (!(alpha > 0.0) || !(beta > 0.0)) continue;
                if (std::abs(gamma) <= 1e-15 * std::sqrt(alpha) * std::sqrt(beta)) continue;
                rotated = true;
                const double zeta = (beta - alpha) / (2.0 * gamma);
                const double t = (zeta >= 0.0)
                    ? (1.0 / (zeta + std::hypot(1.0, zeta)))
                    : (-1.0 / (-zeta + std::hypot(1.0, zeta)));
                const double c = 1.0 / std::hypot(1.0, t);
                const double s = t * c;
                for (size_t i = 0; i < nrows; ++i) {
                    const double wp = W[i * ncols + p];
                    const double wq = W[i * ncols + q];
                    W[i * ncols + p] = c * wp - s * wq;
                    W[i * ncols + q] = s * wp + c * wq;
                }
                for (size_t r = 0; r < ncols; ++r) {
                    const double vp = V[r * ncols + p];
                    const double vq = V[r * ncols + q];
                    V[r * ncols + p] = c * vp - s * vq;
                    V[r * ncols + q] = s * vp + c * vq;
                }
            }
        }
        if (!rotated) break;
    }
    for (size_t k = 0; k < ncols; ++k) {
        double ss = 0.0;
        for (size_t i = 0; i < nrows; ++i) {
            const double wk = W[i * ncols + k];
            ss += wk * wk;
        }
        s_vals[k] = std::sqrt(ss);
    }
}

// Minimum-norm least squares min ||A_p s - b||_2 via exact Jacobi SVD (mirrors np.linalg.lstsq).
inline void bb_bd_lstsq_passive(
    const double* a_full,
    size_t m_rows,
    size_t n_cols_full,
    const size_t* pass_idx,
    size_t n_pass,
    const double* b,
    BbBdScratch& sc,
    double* s_pass_out
) {
    std::fill_n(s_pass_out, n_pass, 0.0);
    if (n_pass == 0 || m_rows == 0) return;

    double* W = sc.lstsq_w.data();
    double* V = sc.lstsq_v.data();
    double* sv = sc.lstsq_s.data();

    if (n_pass <= m_rows) {
        for (size_t r = 0; r < m_rows; ++r) {
            for (size_t c = 0; c < n_pass; ++c) {
                W[r * n_pass + c] = a_full[r * n_cols_full + pass_idx[c]];
            }
        }
        bb_bd_jacobi_svd(W, m_rows, n_pass, V, sv);
        double smax = 0.0;
        for (size_t k = 0; k < n_pass; ++k) {
            if (sv[k] > smax) smax = sv[k];
        }
        if (!(smax > 0.0)) return;
        const double tol = static_cast<double>(std::max(m_rows, n_pass)) *
                           std::numeric_limits<double>::epsilon() * smax;
        for (size_t k = 0; k < n_pass; ++k) {
            if (sv[k] <= tol) continue;
            double dot = 0.0;
            for (size_t r = 0; r < m_rows; ++r) dot += W[r * n_pass + k] * b[r];
            const double coeff = dot / (sv[k] * sv[k]);
            for (size_t c = 0; c < n_pass; ++c) s_pass_out[c] += V[c * n_pass + k] * coeff;
        }
    } else {
        // W = A_p^T (n_pass x m_rows)
        for (size_t c = 0; c < n_pass; ++c) {
            const size_t col = pass_idx[c];
            for (size_t r = 0; r < m_rows; ++r) {
                W[c * m_rows + r] = a_full[r * n_cols_full + col];
            }
        }
        bb_bd_jacobi_svd(W, n_pass, m_rows, V, sv);
        double smax = 0.0;
        for (size_t k = 0; k < m_rows; ++k) {
            if (sv[k] > smax) smax = sv[k];
        }
        if (!(smax > 0.0)) return;
        const double tol = static_cast<double>(std::max(m_rows, n_pass)) *
                           std::numeric_limits<double>::epsilon() * smax;
        for (size_t k = 0; k < m_rows; ++k) {
            if (sv[k] <= tol) continue;
            double dot = 0.0;
            for (size_t r = 0; r < m_rows; ++r) dot += V[r * m_rows + k] * b[r];
            const double coeff = dot / (sv[k] * sv[k]);
            for (size_t c = 0; c < n_pass; ++c) s_pass_out[c] += W[c * m_rows + k] * coeff;
        }
    }
}

// Active-set Lawson-Hanson NNLS solving min_{u >= 0} ||A u - b||_2 (mirrors ql_deviance.py::_nnls_small).
inline void bb_bd_nnls_small(
    const double* A,
    size_t m_rows,
    size_t n_cols,
    const double* b,
    BbBdScratch& sc,
    double* u_out
) {
    std::fill_n(u_out, n_cols, 0.0);
    if (n_cols == 0 || m_rows == 0) return;

    uint8_t* passive = sc.passive.data();
    std::fill_n(passive, n_cols, 0);

    double norm1 = 0.0;
    for (size_t c = 0; c < n_cols; ++c) {
        double cs = 0.0;
        for (size_t r = 0; r < m_rows; ++r) cs += std::abs(A[r * n_cols + c]);
        if (cs > norm1) norm1 = cs;
    }
    const double tol = std::numeric_limits<double>::epsilon() *
                       static_cast<double>(std::max(m_rows, n_cols)) *
                       std::max(norm1, 1.0);

    double* resid = sc.resid_nnls.data();
    double* grad = sc.grad_nnls.data();
    double* s_full = sc.s_nnls.data();
    size_t* pass_idx = sc.pass_idx.data();
    double* s_pass = sc.s_pass.data();

    const size_t max_outer = std::max<size_t>(3 * n_cols, 10);
    for (size_t outer = 0; outer < max_outer; ++outer) {
        for (size_t r = 0; r < m_rows; ++r) {
            double au = 0.0;
            const double* ar = A + r * n_cols;
            for (size_t c = 0; c < n_cols; ++c) au += ar[c] * u_out[c];
            resid[r] = b[r] - au;
        }
        double best_g = -std::numeric_limits<double>::infinity();
        size_t best_j = 0;
        bool has_free = false;
        for (size_t c = 0; c < n_cols; ++c) {
            if (passive[c]) continue;
            double gc = 0.0;
            for (size_t r = 0; r < m_rows; ++r) gc += A[r * n_cols + c] * resid[r];
            grad[c] = gc;
            if (!has_free || gc > best_g) {
                best_g = gc;
                best_j = c;
                has_free = true;
            }
        }
        if (!has_free || best_g <= tol) break;
        passive[best_j] = 1;

        for (size_t inner = 0; inner < max_outer * 2; ++inner) {
            size_t n_pass = 0;
            for (size_t c = 0; c < n_cols; ++c) {
                if (passive[c]) pass_idx[n_pass++] = c;
            }
            if (n_pass == 0) break;

            bb_bd_lstsq_passive(A, m_rows, n_cols, pass_idx, n_pass, b, sc, s_pass);
            std::fill_n(s_full, n_cols, 0.0);
            bool all_pos = true;
            for (size_t k = 0; k < n_pass; ++k) {
                const size_t col = pass_idx[k];
                s_full[col] = s_pass[k];
                if (!(s_pass[k] > tol)) all_pos = false;
            }
            if (all_pos) {
                std::copy_n(s_full, n_cols, u_out);
                break;
            }
            double alpha = std::numeric_limits<double>::infinity();
            bool any_valid_d = false;
            for (size_t k = 0; k < n_pass; ++k) {
                const size_t col = pass_idx[k];
                if (s_full[col] <= tol) {
                    const double d = u_out[col] - s_full[col];
                    if (d > 0.0) {
                        const double ratio = u_out[col] / d;
                        if (ratio < alpha) alpha = ratio;
                        any_valid_d = true;
                    }
                }
            }
            if (!any_valid_d) {
                for (size_t k = 0; k < n_pass; ++k) {
                    const size_t col = pass_idx[k];
                    if (s_full[col] <= tol) {
                        u_out[col] = 0.0;
                        passive[col] = 0;
                    }
                }
                break;
            }
            for (size_t c = 0; c < n_cols; ++c) {
                u_out[c] = u_out[c] + alpha * (s_full[c] - u_out[c]);
                if (passive[c] && !(u_out[c] > tol)) {
                    passive[c] = 0;
                }
                if (!passive[c]) u_out[c] = 0.0;
            }
        }
    }
}

// Exact two-sided KKT recession-cone analyzer on Q_in (m x rk) and sign_pat in {-1, 0, +1}^m.
inline void bb_bd_analyze_one(
    const double* q_in,
    size_t m,
    size_t rk,
    const int8_t* sign_pat,
    bool check_contrast,
    BbBdScratch& sc,
    uint8_t* out_bmask,
    double& out_df,
    bool& out_csep
) {
    std::fill_n(out_bmask, m, 0);
    out_csep = false;
    if (rk == 0) {
        out_df = static_cast<double>(m);
        return;
    }
    const double full_df = (m > rk) ? static_cast<double>(m - rk) : 0.0;
    out_df = full_df;

    size_t n_int = 0;
    for (size_t i = 0; i < m; ++i) {
        if (sign_pat[i] == 0) ++n_int;
    }
    if (n_int == m) return;

    // Fast Gram full-rank skip when interior rows clearly span all rk dimensions
    if (n_int >= rk) {
        double* G = sc.g_mat.data();
        for (size_t a = 0; a < rk; ++a) {
            for (size_t b = 0; b <= a; ++b) {
                double s = 0.0;
                for (size_t i = 0; i < m; ++i) {
                    if (sign_pat[i] == 0) s += q_in[i * rk + a] * q_in[i * rk + b];
                }
                G[a * rk + b] = s;
                G[b * rk + a] = s;
            }
        }
        symmetric_eigh(G, rk, sc.eig_work, sc.eig_vals, sc.eig_vecs);
        double emin = sc.eig_vals[0], emax = sc.eig_vals[0];
        for (size_t k = 0; k < rk; ++k) {
            if (sc.eig_vals[k] < emin) emin = sc.eig_vals[k];
            if (sc.eig_vals[k] > emax) emax = sc.eig_vals[k];
        }
        if (emax > 0.0 && emin > 1e-8 * emax) {
            return;
        }
    }

    // Exact null-space basis N_pos (rk x d_null) of Q_in[interior] via one-sided Jacobi SVD
    size_t d_null = 0;
    double* N_pos = sc.n_pos.data();
    if (n_int == 0) {
        d_null = rk;
        std::fill_n(N_pos, rk * rk, 0.0);
        for (size_t j = 0; j < rk; ++j) N_pos[j * rk + j] = 1.0;
    } else {
        double* W = sc.w_svd.data();
        size_t r_dst = 0;
        for (size_t i = 0; i < m; ++i) {
            if (sign_pat[i] == 0) {
                std::copy_n(q_in + i * rk, rk, W + r_dst * rk);
                ++r_dst;
            }
        }
        bb_bd_jacobi_svd(W, n_int, rk, sc.v_svd.data(), sc.s_svd.data());
        double s_max = 0.0;
        for (size_t k = 0; k < rk; ++k) {
            if (sc.s_svd[k] > s_max) s_max = sc.s_svd[k];
        }
        const double tol_p = static_cast<double>(std::max(m, rk)) *
                             std::numeric_limits<double>::epsilon() *
                             (s_max > 0.0 ? s_max : 1.0);
        size_t rank_int = 0;
        for (size_t k = 0; k < rk; ++k) {
            if (sc.s_svd[k] > tol_p) ++rank_int;
        }
        if (rank_int >= rk) return;
        d_null = rk - rank_int;
        size_t c_dst = 0;
        for (size_t k = 0; k < rk; ++k) {
            if (sc.s_svd[k] <= tol_p) {
                for (size_t r = 0; r < rk; ++r) {
                    N_pos[r * d_null + c_dst] = sc.v_svd[r * rk + k];
                }
                ++c_dst;
            }
        }
    }

    // Build unit-normalized signed boundary rows R_act (k_act x d_null) using relative
    // row-norm tolerance so genuinely small-scale constraints (e.g. X=[1,1,1e-13]) are never discarded.
    double* R_act = sc.r_act.data();
    size_t* b_act = sc.b_act.data();
    size_t k_act = 0;
    const double rel_row_tol = static_cast<double>(std::max(m, rk)) * std::numeric_limits<double>::epsilon();
    for (size_t i = 0; i < m; ++i) {
        if (sign_pat[i] == 0) continue;
        const double sgn = (sign_pat[i] < 0) ? -1.0 : 1.0;
        const double* qi = q_in + i * rk;
        double qn2 = 0.0;
        for (size_t r = 0; r < rk; ++r) qn2 += qi[r] * qi[r];
        const double qn = std::sqrt(qn2);
        if (!(qn > 0.0)) continue;
        double rn2 = 0.0;
        for (size_t c = 0; c < d_null; ++c) {
            double dot = 0.0;
            for (size_t r = 0; r < rk; ++r) dot += qi[r] * N_pos[r * d_null + c];
            const double val = sgn * dot;
            R_act[k_act * d_null + c] = val;
            rn2 += val * val;
        }
        const double rn = std::sqrt(rn2);
        if (rn > rel_row_tol * qn) {
            const double inv_rn = 1.0 / rn;
            for (size_t c = 0; c < d_null; ++c) R_act[k_act * d_null + c] *= inv_rn;
            b_act[k_act++] = i;
        }
    }
    if (k_act == 0) return;

    uint8_t* certified = sc.certified.data();
    std::fill_n(certified, k_act, 0);
    double* witnesses = sc.witnesses.data();
    size_t n_wit = 0;

    double* A_nnls = sc.a_nnls.data();
    double* b_nnls = sc.b_nnls.data();
    double* u_nnls = sc.u_nnls.data();
    double* v_vec = sc.v_vec.data();

    for (size_t i = 0; i < k_act; ++i) {
        if (certified[i]) continue;
        const double* ri = R_act + i * d_null;
        if (k_act == 1) {
            std::copy_n(ri, d_null, v_vec);
        } else {
            const size_t n_other = k_act - 1;
            for (size_t r = 0; r < d_null; ++r) b_nnls[r] = -ri[r];
            size_t col = 0;
            for (size_t j = 0; j < k_act; ++j) {
                if (j == i) continue;
                const double* rj = R_act + j * d_null;
                for (size_t r = 0; r < d_null; ++r) {
                    A_nnls[r * n_other + col] = rj[r];
                }
                ++col;
            }
            bb_bd_nnls_small(A_nnls, d_null, n_other, b_nnls, sc, u_nnls);
            for (size_t r = 0; r < d_null; ++r) {
                double s = ri[r];
                const double* ar = A_nnls + r * n_other;
                for (size_t c = 0; c < n_other; ++c) s += ar[c] * u_nnls[c];
                v_vec[r] = s;
            }
        }
        double vn2 = 0.0;
        for (size_t r = 0; r < d_null; ++r) vn2 += v_vec[r] * v_vec[r];
        const double vn = std::sqrt(vn2);
        if (vn > 1e-8) {
            const double inv_vn = 1.0 / vn;
            for (size_t r = 0; r < d_null; ++r) v_vec[r] *= inv_vn;
            double proj_i = 0.0;
            double min_proj = std::numeric_limits<double>::infinity();
            for (size_t j = 0; j < k_act; ++j) {
                const double* rj = R_act + j * d_null;
                double pj = 0.0;
                for (size_t r = 0; r < d_null; ++r) pj += rj[r] * v_vec[r];
                if (j == i) proj_i = pj;
                if (pj < min_proj) min_proj = pj;
            }
            if (proj_i > 1e-7 && min_proj >= -1e-7) {
                for (size_t j = 0; j < k_act; ++j) {
                    const double* rj = R_act + j * d_null;
                    double pj = 0.0;
                    for (size_t r = 0; r < d_null; ++r) pj += rj[r] * v_vec[r];
                    if (pj > 1e-7) certified[j] = 1;
                }
                std::copy_n(v_vec, d_null, witnesses + n_wit * d_null);
                ++n_wit;
            }
        }
    }

    if (n_wit == 0) return;

    for (size_t j = 0; j < k_act; ++j) {
        if (certified[j]) out_bmask[b_act[j]] = 1;
    }

    if (check_contrast) {
        const double* v_dir = N_pos + (rk - 1) * d_null;
        double vd_norm2 = 0.0;
        for (size_t c = 0; c < d_null; ++c) vd_norm2 += v_dir[c] * v_dir[c];
        const double vd_norm = std::sqrt(vd_norm2);
        if (vd_norm > 1e-12) {
            for (size_t w = 0; w < n_wit; ++w) {
                const double* ww = witnesses + w * d_null;
                double dot = 0.0;
                for (size_t c = 0; c < d_null; ++c) dot += v_dir[c] * ww[c];
                if (std::abs(dot) > 1e-7 * vd_norm) {
                    out_csep = true;
                    break;
                }
            }
            // Exact order-independent Farkas check: exists v with R_act v >= 0 and (+-v_dir).v > 0
            // iff +-v_dir does not lie in cone(-R_act^T u, u >= 0).
            if (!out_csep) {
                for (size_t j = 0; j < k_act; ++j) {
                    const double* rj = R_act + j * d_null;
                    for (size_t r = 0; r < d_null; ++r) A_nnls[r * k_act + j] = rj[r];
                }
                const double inv_vd = 1.0 / vd_norm;
                for (int sgn_i = 0; sgn_i < 2 && !out_csep; ++sgn_i) {
                    const double dir_sgn = (sgn_i == 0) ? 1.0 : -1.0;
                    for (size_t r = 0; r < d_null; ++r) b_nnls[r] = -(dir_sgn * v_dir[r] * inv_vd);
                    bb_bd_nnls_small(A_nnls, d_null, k_act, b_nnls, sc, u_nnls);
                    double wn2 = 0.0;
                    for (size_t r = 0; r < d_null; ++r) {
                        double sv = dir_sgn * v_dir[r] * inv_vd;
                        const double* ar = A_nnls + r * k_act;
                        for (size_t c = 0; c < k_act; ++c) sv += ar[c] * u_nnls[c];
                        v_vec[r] = sv;
                        wn2 += sv * sv;
                    }
                    const double wn = std::sqrt(wn2);
                    if (wn > 1e-8) {
                        const double inv_wn = 1.0 / wn;
                        double min_proj = std::numeric_limits<double>::infinity();
                        double dot_dir = 0.0;
                        for (size_t r = 0; r < d_null; ++r) {
                            v_vec[r] *= inv_wn;
                            dot_dir += (dir_sgn * v_dir[r] * inv_vd) * v_vec[r];
                        }
                        for (size_t j = 0; j < k_act; ++j) {
                            const double* rj = R_act + j * d_null;
                            double pj = 0.0;
                            for (size_t r = 0; r < d_null; ++r) pj += rj[r] * v_vec[r];
                            if (pj < min_proj) min_proj = pj;
                        }
                        if (dot_dir > 1e-7 && min_proj >= -1e-7) {
                            out_csep = true;
                        }
                    }
                }
            }
        }
    }

    size_t n_info = 0;
    double* W = sc.w_svd.data();
    for (size_t i = 0; i < m; ++i) {
        if (!out_bmask[i]) {
            std::copy_n(q_in + i * rk, rk, W + n_info * rk);
            ++n_info;
        }
    }
    if (n_info == 0) {
        out_df = 0.0;
        if (check_contrast) out_csep = true;
        return;
    }
    bb_bd_jacobi_svd(W, n_info, rk, sc.v_svd.data(), sc.s_svd.data());
    double s_max = 0.0;
    for (size_t k = 0; k < rk; ++k) {
        if (sc.s_svd[k] > s_max) s_max = sc.s_svd[k];
    }
    const double tol_i = static_cast<double>(std::max(n_info, rk)) *
                         std::numeric_limits<double>::epsilon() *
                         (s_max > 0.0 ? s_max : 1.0);
    size_t rank_info = 0;
    for (size_t k = 0; k < rk; ++k) {
        if (sc.s_svd[k] > tol_i) ++rank_info;
    }
    out_df = (n_info > rank_info) ? static_cast<double>(n_info - rank_info) : 0.0;
}

}  // namespace

extern "C" {

int quickmaffs_bb_ql_boundaries_f64(
    const int8_t* sign_pats_ptr,
    const double* q_full_ptr,
    const double* q_null_ptr,
    size_t n_pats,
    size_t m,
    size_t f,
    size_t n_threads,
    uint8_t* out_bmask_null,
    uint8_t* out_bmask_full,
    double* out_df_resid,
    uint8_t* out_csep
) {
    if (!sign_pats_ptr || !q_full_ptr || !out_bmask_null || !out_bmask_full || !out_df_resid || !out_csep) {
        return -1;
    }
    if (f > 1 && !q_null_ptr) return -1;
    if (m < 1 || f < 1 || f > m) return -2;
    if (n_pats == 0) return 0;

    const size_t max_sz = std::numeric_limits<size_t>::max();
    if (n_pats > max_sz / m || m > max_sz / f || f > max_sz / f) return -3;

    [[maybe_unused]] int eff_threads = 1;
#ifdef _OPENMP
    const int max_t = std::max(omp_get_max_threads(), 1);
    eff_threads = (n_threads > 0) ? static_cast<int>(std::min<size_t>(n_threads, static_cast<size_t>(max_t))) : max_t;
    if (eff_threads < 1) eff_threads = 1;
#else
    (void)n_threads;
#endif

    int err_flag = 0;
#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads) if (n_pats >= 32 && eff_threads > 1)
#endif
    {
        bool sc_ok = false;
        std::unique_ptr<BbBdScratch> sc_ptr;
        try {
            sc_ptr = std::make_unique<BbBdScratch>(m, f);
            sc_ok = true;
        } catch (...) {
#ifdef _OPENMP
            #pragma omp atomic write
#endif
            err_flag = -4;
        }
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 32)
#endif
        for (size_t p = 0; p < n_pats; ++p) {
            if (!sc_ok) continue;
            BbBdScratch& sc = *sc_ptr;
            const int8_t* spat = sign_pats_ptr + p * m;
            uint8_t* bn = out_bmask_null + p * m;
            uint8_t* bf = out_bmask_full + p * m;
            std::fill_n(bn, m, 0);
            std::fill_n(bf, m, 0);

            double df_g = 0.0;
            bool csep_flag = false;
            bb_bd_analyze_one(q_full_ptr, m, f, spat, true, sc, bf, df_g, csep_flag);

            bool any_bf = false;
            for (size_t i = 0; i < m; ++i) {
                if (bf[i]) { any_bf = true; break; }
            }
            if (any_bf && f > 1) {
                double dummy_df = 0.0;
                bool dummy_csep = false;
                bb_bd_analyze_one(q_null_ptr, m, f - 1, spat, false, sc, bn, dummy_df, dummy_csep);
                bool changed = false;
                for (size_t i = 0; i < m; ++i) {
                    if (bn[i] && !bf[i]) {
                        bf[i] = 1;
                        changed = true;
                    }
                }
                if (changed) {
                    size_t n_info = 0;
                    double* W = sc.w_svd.data();
                    for (size_t i = 0; i < m; ++i) {
                        if (!bf[i]) {
                            std::copy_n(q_full_ptr + i * f, f, W + n_info * f);
                            ++n_info;
                        }
                    }
                    if (n_info == 0) {
                        df_g = 0.0;
                        csep_flag = true;
                    } else {
                        bb_bd_jacobi_svd(W, n_info, f, sc.v_svd.data(), sc.s_svd.data());
                        double s_max = 0.0;
                        for (size_t k = 0; k < f; ++k) {
                            if (sc.s_svd[k] > s_max) s_max = sc.s_svd[k];
                        }
                        const double tol_i = static_cast<double>(std::max(n_info, f)) *
                                             std::numeric_limits<double>::epsilon() *
                                             (s_max > 0.0 ? s_max : 1.0);
                        size_t rk_i = 0;
                        for (size_t k = 0; k < f; ++k) {
                            if (sc.s_svd[k] > tol_i) ++rk_i;
                        }
                        df_g = (n_info > rk_i) ? static_cast<double>(n_info - rk_i) : 0.0;
                    }
                }
            }

            out_df_resid[p] = df_g;
            out_csep[p] = csep_flag ? 1 : 0;
        }
    }
    return err_flag;
}

}  // extern "C"

// ============================================================================
// QuickMAFFS v2.0 Wave A3 (Move 5): Cluster-Intrinsic Quasi-Multinomial CR2
// Splicing Engine (QL-CM-CR2)
// ============================================================================

namespace {

// Exact cancellation-free NB / Poisson deviance d_NB(y, mu; phi_eff) >= 0 for y >= 0, mu >= 0, phi_eff >= 0.
inline double cm_nb_dev_elem(double y, double mu, double phi_eff) {
    if (std::isnan(y) || std::isnan(mu) || std::isnan(phi_eff)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (y == mu) return 0.0;
    if (y <= 0.0) {
        if (mu <= 0.0) return 0.0;
        if (phi_eff <= 0.0) return 2.0 * mu;
        const double log_pm = std::log(phi_eff) + std::log(mu);
        if (log_pm < -9.210340371976182) {
            const double pm = phi_eff * mu;
            const double res = 2.0 * mu * (1.0 + pm * (-0.5 + pm * ((1.0 / 3.0) + pm * (-0.25 + 0.2 * pm))));
            return (std::isnan(res) || res > 0.0) ? res : 0.0;
        }
        if (log_pm > 500.0) {
            const double res = 2.0 * log_pm / phi_eff;
            return (std::isnan(res) || res > 0.0) ? res : 0.0;
        }
        const double pm = phi_eff * mu;
        const double res = 2.0 * std::log1p(pm) / phi_eff;
        return (std::isnan(res) || res > 0.0) ? res : 0.0;
    }
    if (!(mu > 0.0)) return 1e300;

    const double diff = y - mu;
    const double abs_d = std::abs(diff);
    const double min_ym = (y < mu) ? y : mu;
    if (abs_d <= 0.1 * min_ym) {
        static constexpr double GL6_X[6] = {
            0.033765242898423986,
            0.16939530676686774,
            0.38069040695840155,
            0.6193095930415985,
            0.8306046932331323,
            0.966234757101576,
        };
        static constexpr double GL6_W1MX[6] = {
            0.08566224618958517 * (1.0 - 0.033765242898423986),
            0.1803807865240693  * (1.0 - 0.16939530676686774),
            0.23395696728634552 * (1.0 - 0.38069040695840155),
            0.23395696728634552 * (1.0 - 0.6193095930415985),
            0.1803807865240693  * (1.0 - 0.8306046932331323),
            0.08566224618958517 * (1.0 - 0.966234757101576),
        };
        if (abs_d > 1e-100 && abs_d < 1e100 && mu < 1e100 && y < 1e100 && phi_eff < 1e50) {
            const double d2 = diff * diff;
            double acc = 0.0;
            for (int q_i = 0; q_i < 6; ++q_i) {
                const double ms = mu + GL6_X[q_i] * diff;
                acc += GL6_W1MX[q_i] / (ms * (1.0 + phi_eff * ms));
            }
            const double res = 2.0 * d2 * acc;
            return (std::isnan(res) || res > 0.0) ? res : 0.0;
        }
        const double two_log_d = 2.0 * std::log(abs_d);
        const double log_phi = (phi_eff > 0.0) ? std::log(phi_eff) : 0.0;
        double acc = 0.0;
        for (int q_i = 0; q_i < 6; ++q_i) {
            const double ms = mu + GL6_X[q_i] * diff;
            const double log_ms = std::log(ms);
            const double log_1p = (phi_eff > 0.0) ? bb_ql_softplus(log_phi + log_ms) : 0.0;
            const double lt = bb_ql_clamp(two_log_d - log_ms - log_1p, -745.0, 709.0);
            acc += GL6_W1MX[q_i] * std::exp(lt);
        }
        const double res = 2.0 * acc;
        return (std::isnan(res) || res > 0.0) ? res : 0.0;
    }

    if (phi_eff <= 0.0) {
        const double res = 2.0 * (y * (std::log(y) - std::log(mu)) - diff);
        return (std::isnan(res) || res > 0.0) ? res : 0.0;
    }

    const double log_phi = std::log(phi_eff);
    const double log_y = std::log(y);
    const double log_m = std::log(mu);
    const double lpy = log_phi + log_y;
    const double lpm = log_phi + log_m;
    const double l1py = (lpy < 500.0) ? ((lpy > -36.0) ? std::log1p(std::exp(lpy)) : std::exp(lpy)) : lpy;
    const double l1pm = (lpm < 500.0) ? ((lpm > -36.0) ? std::log1p(std::exp(lpm)) : std::exp(lpm)) : lpm;
    double log_ratio_1p = 0.0;
    double term_b = 0.0;
    const double pm = (lpm < 500.0) ? (phi_eff * mu) : std::numeric_limits<double>::infinity();
    const double den_m = 1.0 + pm;
    if (std::isfinite(den_m) && den_m > 0.0 && std::abs(phi_eff * diff) < 1e-4 * den_m) {
        const double u = (phi_eff * diff) / den_m;
        const double poly = 1.0 + u * (-0.5 + u * ((1.0 / 3.0) + u * (-0.25 + 0.2 * u)));
        log_ratio_1p = u * poly;
        term_b = (diff / den_m) * poly;
    } else {
        log_ratio_1p = l1py - l1pm;
        term_b = log_ratio_1p / phi_eff;
    }
    // Cancellation-free log((y/mu) * (1 + phi*mu)/(1 + phi*y)) = log1p(1/(phi*mu)) - log1p(1/(phi*y)) at large phi*mu
    double log_adj = 0.0;
    if (lpy > 9.210340371976182 && lpm > 9.210340371976182) {
        const double inv_pm = (lpm < 700.0) ? std::exp(-lpm) : 0.0;
        const double inv_py = (lpy < 700.0) ? std::exp(-lpy) : 0.0;
        log_adj = std::log1p(inv_pm) - std::log1p(inv_py);
    } else {
        log_adj = (log_y - log_m) - log_ratio_1p;
    }
    const double term_a = y * log_adj;
    const double res = 2.0 * (term_a - term_b);
    return (std::isnan(res) || res > 0.0) ? res : 0.0;
}

struct CmQlScratch {
    size_t cap_j = 0;
    size_t m = 0;
    size_t f = 0;
    size_t p_cl = 1;
    BbQlScratch bb_sc;

    std::vector<double> phi_eff;
    std::vector<size_t> non_ref;
    std::vector<double> g_null;
    std::vector<double> g_full;
    std::vector<double> g_cur;
    std::vector<double> g_alt;
    std::vector<double> g_try;
    std::vector<double> eta_null;
    std::vector<double> eta_full;
    std::vector<double> eta_cur;
    std::vector<double> eta_try;
    std::vector<double> d_eta;
    std::vector<double> pi_null;
    std::vector<double> mu_null;
    std::vector<double> dev_null_jm;
    std::vector<double> pi_full;
    std::vector<double> mu_full;
    std::vector<double> dev_full_jm;
    std::vector<double> pi_try;
    std::vector<double> mu_try;
    std::vector<double> dev_try_jm;
    std::vector<double> r_mat;
    std::vector<double> v_mat;
    std::vector<double> sum_r;
    std::vector<double> sum_v;
    std::vector<double> r0_mat;
    std::vector<double> v0_mat;
    std::vector<double> sum_v0;
    std::vector<double> r1_mat;
    std::vector<double> v1_mat;
    std::vector<double> sum_r1;
    std::vector<double> sum_v1;
    std::vector<double> u_mat;
    std::vector<double> grad;
    std::vector<double> delta;
    std::vector<double> h_mat;
    std::vector<double> h_inv;
    std::vector<double> w_blk;
    std::vector<double> chol_l;
    std::vector<double> chol_y;
    std::vector<double> eig_work;
    std::vector<double> eig_vals;
    std::vector<double> eig_vecs;
    std::vector<double> w_null_j;
    std::vector<double> q_row_buf;
    std::vector<double> cl_a_df;
    std::vector<double> cl_d_bar;
    std::vector<uint8_t> bz_full;
    std::vector<uint8_t> bz_null;

    CmQlScratch(size_t m_in, size_t f_in, size_t p_in)
        : m(m_in), f(f_in), p_cl(p_in), bb_sc(m_in, f_in, p_in),
          phi_eff(m_in), sum_r(m_in), sum_v(m_in), sum_v0(m_in), sum_r1(m_in), sum_v1(m_in),
          cl_a_df(m_in), cl_d_bar(m_in) {
        ensure(8);
    }

    void ensure(size_t j_req) {
        if (j_req <= cap_j) return;
        const size_t J = j_req;
        const size_t Jm1 = (J > 1) ? (J - 1) : 1;
        const size_t dim = Jm1 * f;
        non_ref.resize(Jm1);
        g_null.resize(dim);
        g_full.resize(dim);
        g_cur.resize(dim);
        g_alt.resize(dim);
        g_try.resize(dim);
        eta_null.resize(J * m);
        eta_full.resize(J * m);
        eta_cur.resize(J * m);
        eta_try.resize(J * m);
        d_eta.resize(J * m);
        pi_null.resize(J * m);
        mu_null.resize(J * m);
        dev_null_jm.resize(J * m);
        pi_full.resize(J * m);
        mu_full.resize(J * m);
        dev_full_jm.resize(J * m);
        pi_try.resize(J * m);
        mu_try.resize(J * m);
        dev_try_jm.resize(J * m);
        r_mat.resize(J * m);
        v_mat.resize(J * m);
        r0_mat.resize(J * m);
        v0_mat.resize(J * m);
        r1_mat.resize(J * m);
        v1_mat.resize(J * m);
        u_mat.resize(Jm1 * m);
        grad.resize(dim);
        delta.resize(dim);
        h_mat.resize(dim * dim);
        h_inv.resize(dim * dim);
        w_blk.resize(Jm1 * Jm1);
        chol_l.resize(dim * dim);
        chol_y.resize(dim);
        eig_work.resize(dim * dim);
        eig_vals.resize(dim);
        eig_vecs.resize(dim * dim);
        w_null_j.resize(J);
        q_row_buf.resize(std::max(dim, J));
        bz_full.resize(J * m);
        bz_null.resize(J * m);
        cap_j = J;
    }
};

inline void cm_solve_spd(
    const double* h_mat,
    const double* rhs,
    size_t dim,
    CmQlScratch& sc,
    double* x_out
) {
    if (dim == 0) return;
    if (dim == 1) {
        const double h00 = h_mat[0];
        x_out[0] = (std::isfinite(h00) && h00 > 0.0) ? (rhs[0] / h00) : 0.0;
        return;
    }
    double* L = sc.chol_l.data();
    double* cy = sc.chol_y.data();
    bool chol_ok = true;
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double s = h_mat[i * dim + j];
            for (size_t r = 0; r < j; ++r) s -= L[i * dim + r] * L[j * dim + r];
            if (i == j) {
                if (!(s > 0.0) || !std::isfinite(s)) {
                    chol_ok = false;
                    break;
                }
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
            for (size_t r = 0; r < i; ++r) s -= L[i * dim + r] * cy[r];
            cy[i] = s / L[i * dim + i];
        }
        for (size_t ii = dim; ii-- > 0;) {
            double s = cy[ii];
            for (size_t r = ii + 1; r < dim; ++r) s -= L[r * dim + ii] * x_out[r];
            x_out[ii] = s / L[ii * dim + ii];
        }
        bool fin = true;
        for (size_t i = 0; i < dim; ++i) {
            if (!std::isfinite(x_out[i])) { fin = false; break; }
        }
        if (fin) return;
    }

    symmetric_eigh(h_mat, dim, sc.eig_work, sc.eig_vals, sc.eig_vecs);
    double emax = 0.0;
    for (size_t j = 0; j < dim; ++j) {
        if (std::isfinite(sc.eig_vals[j]) && sc.eig_vals[j] > emax) emax = sc.eig_vals[j];
    }
    if (!(emax > 0.0)) {
        std::fill_n(x_out, dim, 0.0);
        return;
    }
    const double cut = 1e-12 * emax;
    const double* V = sc.eig_vecs.data();
    std::fill_n(x_out, dim, 0.0);
    for (size_t j = 0; j < dim; ++j) {
        const double ev = sc.eig_vals[j];
        if (!(ev > cut)) continue;
        double dot = 0.0;
        for (size_t i = 0; i < dim; ++i) dot += V[i * dim + j] * rhs[i];
        const double coeff = dot / ev;
        for (size_t i = 0; i < dim; ++i) x_out[i] += V[i * dim + j] * coeff;
    }
}

inline void cm_eval_softmax_dev(
    const double* y_cl,
    const double* n_cl,
    const double* phi_eff,
    const double* q_mat,
    const double* g_mat,
    size_t J,
    size_t m,
    size_t k,
    size_t ref,
    const size_t* non_ref,
    double* out_eta,
    double* out_pi,
    double* out_mu,
    double* out_dev_jm,
    double& out_dev
) {
    const size_t Jm1 = J - 1;
    // Reference category has eta = 0
    std::fill_n(out_eta + ref * m, m, 0.0);
    for (size_t a = 0; a < Jm1; ++a) {
        const size_t j = non_ref[a];
        double* ej = out_eta + j * m;
        if (k == 0) {
            std::fill_n(ej, m, 0.0);
        } else {
            const double* ga = g_mat + a * k;
            for (size_t i = 0; i < m; ++i) {
                const double* qi = q_mat + i * k;
                double s = 0.0;
                for (size_t p = 0; p < k; ++p) s += ga[p] * qi[p];
                ej[i] = s;
            }
        }
    }

    double tot_dev = 0.0;
    for (size_t i = 0; i < m; ++i) {
        double max_e = out_eta[0 * m + i];
        for (size_t j = 1; j < J; ++j) {
            const double eji = out_eta[j * m + i];
            if (eji > max_e) max_e = eji;
        }
        double sum_ex = 0.0;
        for (size_t j = 0; j < J; ++j) {
            const double rel = bb_ql_clamp(out_eta[j * m + i] - max_e, -50.0, 0.0);
            const double ex = std::exp(rel);
            out_pi[j * m + i] = ex;
            sum_ex += ex;
        }
        const double inv_s = (sum_ex > 0.0) ? (1.0 / sum_ex) : (1.0 / static_cast<double>(J));
        const double ni = n_cl[i];
        const double pe = phi_eff[i];
        for (size_t j = 0; j < J; ++j) {
            const double pij = out_pi[j * m + i] * inv_s;
            const double muj = ni * pij;
            out_pi[j * m + i] = pij;
            out_mu[j * m + i] = muj;
            const double dij = cm_nb_dev_elem(y_cl[j * m + i], muj, pe);
            out_dev_jm[j * m + i] = dij;
            tot_dev += dij;
        }
    }
    out_dev = tot_dev;
}

inline void cm_fit_cluster_on_basis(
    const double* y_cl,
    const double* n_cl,
    const double* phi_eff,
    const double* q_mat,
    size_t J,
    size_t m,
    size_t k,
    size_t ref,
    const size_t* non_ref,
    const double* gamma_warm,  // nullable (Jm1 x k)
    int max_iter,
    double tol,
    CmQlScratch& sc,
    double* out_g,             // (Jm1 x k)
    double* out_eta,           // (J x m)
    double* out_pi,            // (J x m)
    double* out_mu,            // (J x m)
    double* out_dev_jm,        // (J x m)
    double& out_dev,
    bool& out_conv
) {
    const size_t Jm1 = J - 1;
    const size_t dim = Jm1 * k;

    if (k == 0) {
        cm_eval_softmax_dev(
            y_cl, n_cl, phi_eff, q_mat, nullptr, J, m, 0, ref, non_ref,
            out_eta, out_pi, out_mu, out_dev_jm, out_dev
        );
        out_conv = true;
        return;
    }

    // Empirical log-ratio init (reference-shift invariant!)
    double* g_alt = sc.g_alt.data();
    std::fill_n(g_alt, dim, 0.0);
    const double* y_ref = y_cl + ref * m;
    for (size_t a = 0; a < Jm1; ++a) {
        const double* ya = y_cl + non_ref[a] * m;
        double* ga = g_alt + a * k;
        for (size_t i = 0; i < m; ++i) {
            const double lr = std::log((ya[i] + 0.5) / (y_ref[i] + 0.5));
            const double* qi = q_mat + i * k;
            for (size_t p = 0; p < k; ++p) ga[p] += lr * qi[p];
        }
    }
    // Cap initial centered eta range to <= 20.0
    double max_ea = 0.0;
    for (size_t i = 0; i < m; ++i) {
        double lo = 0.0, hi = 0.0;
        const double* qi = q_mat + i * k;
        for (size_t a = 0; a < Jm1; ++a) {
            const double* ga = g_alt + a * k;
            double s = 0.0;
            for (size_t p = 0; p < k; ++p) s += ga[p] * qi[p];
            if (s < lo) lo = s;
            if (s > hi) hi = s;
        }
        const double half_span = 0.5 * (hi - lo);
        if (half_span > max_ea) max_ea = half_span;
    }
    if (max_ea > 20.0) {
        const double s_cap = 20.0 / max_ea;
        for (size_t idx = 0; idx < dim; ++idx) g_alt[idx] *= s_cap;
    }

    double* g_cur = sc.g_cur.data();
    double dev = std::numeric_limits<double>::infinity();
    if (gamma_warm != nullptr) {
        std::copy_n(gamma_warm, dim, g_cur);
        cm_eval_softmax_dev(
            y_cl, n_cl, phi_eff, q_mat, g_cur, J, m, k, ref, non_ref,
            out_eta, out_pi, out_mu, out_dev_jm, dev
        );
        double dev_alt = 0.0;
        cm_eval_softmax_dev(
            y_cl, n_cl, phi_eff, q_mat, g_alt, J, m, k, ref, non_ref,
            sc.eta_try.data(), sc.pi_try.data(), sc.mu_try.data(), sc.dev_try_jm.data(), dev_alt
        );
        if (std::isfinite(dev_alt) && (!std::isfinite(dev) || dev_alt < dev)) {
            std::copy_n(g_alt, dim, g_cur);
            std::copy_n(sc.eta_try.data(), J * m, out_eta);
            std::copy_n(sc.pi_try.data(), J * m, out_pi);
            std::copy_n(sc.mu_try.data(), J * m, out_mu);
            std::copy_n(sc.dev_try_jm.data(), J * m, out_dev_jm);
            dev = dev_alt;
        }
    } else {
        std::copy_n(g_alt, dim, g_cur);
        cm_eval_softmax_dev(
            y_cl, n_cl, phi_eff, q_mat, g_cur, J, m, k, ref, non_ref,
            out_eta, out_pi, out_mu, out_dev_jm, dev
        );
    }

    double* r_mat = sc.r_mat.data();
    double* v_mat = sc.v_mat.data();
    double* sum_r = sc.sum_r.data();
    double* sum_v = sc.sum_v.data();
    double* u_mat = sc.u_mat.data();
    double* grad = sc.grad.data();
    double* delta = sc.delta.data();
    double* H = sc.h_mat.data();
    double* w_blk = sc.w_blk.data();
    double* d_eta = sc.d_eta.data();
    double* g_try = sc.g_try.data();

    bool converged = false;
    for (int it = 0; it < max_iter; ++it) {
        double max_v = 0.0;
        for (size_t i = 0; i < m; ++i) {
            const double pe = phi_eff[i];
            double sr = 0.0;
            double sv = 0.0;
            for (size_t j = 0; j < J; ++j) {
                const double muj = out_mu[j * m + i];
                const double inv_den = 1.0 / (1.0 + pe * muj);
                const double rji = (y_cl[j * m + i] - muj) * inv_den;
                const double vji = muj * inv_den;
                r_mat[j * m + i] = rji;
                v_mat[j * m + i] = vji;
                sr += rji;
                sv += vji;
                if (vji > max_v) max_v = vji;
            }
            sum_r[i] = sr;
            sum_v[i] = sv;
        }
        if (!(max_v > 0.0) || !std::isfinite(max_v)) {
            converged = true;
            break;
        }

        double max_g = 0.0;
        for (size_t a = 0; a < Jm1; ++a) {
            const size_t ja = non_ref[a];
            double* ua = u_mat + a * m;
            const double mg_a = splicing_cm_score_grad_dispatch(
                r_mat + ja * m,
                out_pi + ja * m,
                sum_r,
                q_mat,
                m,
                k,
                ua,
                grad + a * k
            );
            if (mg_a > max_g) max_g = mg_a;
        }
        const double scale_g = std::max(1.0, max_v);
        if (max_g <= 1e-11 * scale_g) {
            converged = true;
            break;
        }

        // Exact expected Fisher Hessian H (dim x dim)
        std::fill_n(H, dim * dim, 0.0);
        for (size_t i = 0; i < m; ++i) {
            const double svi = sum_v[i];
            const double* qi = q_mat + i * k;
            for (size_t a = 0; a < Jm1; ++a) {
                const size_t ja = non_ref[a];
                const double pia = out_pi[ja * m + i];
                const double va = v_mat[ja * m + i];
                for (size_t b = a; b < Jm1; ++b) {
                    const size_t jb = non_ref[b];
                    const double pib = out_pi[jb * m + i];
                    const double vb = v_mat[jb * m + i];
                    double wab = -pia * vb - va * pib + svi * pia * pib;
                    if (a == b) wab += va;
                    w_blk[a * Jm1 + b] = wab;
                }
            }
            for (size_t a = 0; a < Jm1; ++a) {
                for (size_t b = a; b < Jm1; ++b) {
                    const double wab = w_blk[a * Jm1 + b];
                    for (size_t p = 0; p < k; ++p) {
                        const double wqp = wab * qi[p];
                        const size_t row = a * k + p;
                        const size_t q_start = (a == b) ? p : 0;
                        for (size_t q = q_start; q < k; ++q) {
                            H[row * dim + (b * k + q)] += wqp * qi[q];
                        }
                    }
                }
            }
        }
        double max_diag = 0.0;
        for (size_t r = 0; r < dim; ++r) {
            if (H[r * dim + r] > max_diag) max_diag = H[r * dim + r];
            for (size_t c = 0; c < r; ++c) {
                H[r * dim + c] = H[c * dim + r];
            }
        }
        if (!(max_diag > 0.0) || !std::isfinite(max_diag)) {
            converged = true;
            break;
        }
        const double ridge = 1e-11 * max_diag;
        for (size_t r = 0; r < dim; ++r) H[r * dim + r] += ridge;

        cm_solve_spd(H, grad, dim, sc, delta);
        double dir_deriv = 0.0;
        for (size_t r = 0; r < dim; ++r) dir_deriv += grad[r] * delta[r];
        if (!(dir_deriv > 0.0) || !std::isfinite(dir_deriv)) {
            const double inv_d = 1.0 / std::max(max_diag, 1e-30);
            for (size_t r = 0; r < dim; ++r) delta[r] = grad[r] * inv_d;
        }

        // Reference-invariant centered step norm in linear predictor space
        std::fill_n(d_eta + ref * m, m, 0.0);
        double max_de = 0.0;
        for (size_t i = 0; i < m; ++i) {
            const double* qi = q_mat + i * k;
            double lo = 0.0, hi = 0.0;
            for (size_t a = 0; a < Jm1; ++a) {
                const double* da = delta + a * k;
                double s = 0.0;
                for (size_t p = 0; p < k; ++p) s += da[p] * qi[p];
                d_eta[non_ref[a] * m + i] = s;
                if (s < lo) lo = s;
                if (s > hi) hi = s;
            }
            const double half_span = 0.5 * (hi - lo);
            if (half_span > max_de) max_de = half_span;
        }
        if (max_de > 6.0) {
            const double sc_d = 6.0 / max_de;
            for (size_t r = 0; r < dim; ++r) delta[r] *= sc_d;
            max_de = 6.0;
        }
        if (max_de <= 1e-12) {
            converged = true;
            break;
        }

        double alpha = 1.0;
        bool accepted = false;
        double dev_try = dev;
        for (int ls = 0; ls < 20; ++ls) {
            for (size_t r = 0; r < dim; ++r) g_try[r] = g_cur[r] + alpha * delta[r];
            cm_eval_softmax_dev(
                y_cl, n_cl, phi_eff, q_mat, g_try, J, m, k, ref, non_ref,
                sc.eta_try.data(), sc.pi_try.data(), sc.mu_try.data(), sc.dev_try_jm.data(), dev_try
            );
            if (std::isfinite(dev_try) && dev_try <= dev + 1e-13 * std::max(dev, 1.0)) {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            converged = (max_g <= 1e-6 * scale_g) || (alpha * max_de <= 1e-8);
            break;
        }
        const double drop = dev - dev_try;
        const double step_de = alpha * max_de;
        std::copy_n(g_try, dim, g_cur);
        std::copy_n(sc.eta_try.data(), J * m, out_eta);
        std::copy_n(sc.pi_try.data(), J * m, out_pi);
        std::copy_n(sc.mu_try.data(), J * m, out_mu);
        std::copy_n(sc.dev_try_jm.data(), J * m, out_dev_jm);
        dev = (dev_try < dev) ? dev_try : dev;

        if ((std::abs(drop) <= tol * std::max(1.0, dev) && step_de <= 1e-7) || step_de <= 1e-11) {
            converged = true;
            break;
        }
    }

    std::copy_n(g_cur, dim, out_g);
    out_dev = dev;
    out_conv = converged;
}

inline double bb_log1p_minus_t(double t) {
    if (std::abs(t) < 1e-2) {
        return -(t * t) * (0.5 - t * ((1.0 / 3.0) - t * (0.25 - t * (0.2 - t * ((1.0 / 6.0) - t * (1.0 / 7.0))))));
    }
    return std::log1p(t) - t;
}

inline double bb_lgamma_diff_rem(double x, double y) {
    // Exact lgamma(x + y) - lgamma(x) - y * log(x) for x >= 1e4, y >= 0 (cancellation-free)
    if (y <= 0.0) return 0.0;
    const double t = y / x;
    const double xy = x + y;
    const double inv_x = 1.0 / x;
    const double inv_xy = 1.0 / xy;
    const double d_binet = -(1.0 / 12.0) * (y * inv_x * inv_xy)
        + (1.0 / 360.0) * (inv_xy * inv_xy * inv_xy - inv_x * inv_x * inv_x);
    return (y - 0.5) * std::log1p(t) + x * bb_log1p_minus_t(t) + d_binet;
}

inline double bb_digamma_diff_cf(double x, double y) {
    if (y <= 0.0) return 0.0;
    if (x >= 1e4) {
        const double xy = x + y;
        const double r = y / (x * xy);
        const double r2 = (y * (2.0 * x + y)) / (x * x * xy * xy);
        return std::log1p(y / x) + 0.5 * r + (1.0 / 12.0) * r2;
    }
    return digamma_exact(x + y) - digamma_exact(x);
}

inline double bb_trigamma_diff_cf(double x, double y) {
    if (y <= 0.0) return 0.0;
    if (x >= 1e4) {
        const double xy = x + y;
        const double inv_x = 1.0 / x;
        const double inv_xy = 1.0 / xy;
        const double d1 = y * inv_x * inv_xy;
        const double d2 = (y * (2.0 * x + y)) * (inv_x * inv_x) * (inv_xy * inv_xy);
        const double d3 = (y * (3.0 * x * x + 3.0 * x * y + y * y)) * (inv_x * inv_x * inv_x) * (inv_xy * inv_xy * inv_xy);
        return std::max(d1 + 0.5 * d2 + (1.0 / 6.0) * d3, 0.0);
    }
    return std::max(trigamma_exact(x) - trigamma_exact(x + y), 0.0);
}

inline double bb_closed_simplex_loglik_elem(double k, double n, double eta, double rho, bool is_boundary) {
    if (is_boundary) {
        if ((k <= 0.0 && eta <= 0.0) || (k >= n && eta >= 0.0)) return 0.0;
        return -std::numeric_limits<double>::infinity();
    }
    if (!(n > 0.0) || k < 0.0 || k > n || !std::isfinite(eta) || !std::isfinite(rho) || rho < 0.0 || rho >= 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const long double nl = static_cast<long double>(n);
    const long double kl = static_cast<long double>(k);
    const long double lcomb = std::lgammal(nl + 1.0L) - std::lgammal(kl + 1.0L) - std::lgammal(nl - kl + 1.0L);

    // Branch explicitly on rho == 0 before forming M = (1 - rho) / rho
    if (rho <= 1e-15) {
        const double log_p = -bb_ql_softplus(-eta);
        const double log_q = -bb_ql_softplus(eta);
        const double t1 = (k > 0.0) ? (k * log_p) : 0.0;
        const double t2 = (n - k > 0.0) ? ((n - k) * log_q) : 0.0;
        return static_cast<double>(lcomb) + t1 + t2;
    }

    double pi = 0.5, om_pi = 0.5;
    bb_ql_expit_pair(eta, pi, om_pi);
    const double M = (1.0 - rho) / rho;
    const double al_d = pi * M;
    const double be_d = om_pi * M;
    if ((k > 0.0 && !(al_d > 0.0)) || ((n - k) > 0.0 && !(be_d > 0.0))) {
        return -std::numeric_limits<double>::infinity();
    }
    // Per-term cancellation-free evaluation: k*log(M) + (n-k)*log(M) - n*log(M) == 0 cancels analytically
    const double log_p = -bb_ql_softplus(-eta);
    const double log_q = -bb_ql_softplus(eta);
    const double log_M = std::log(M);
    const long double Ml = static_cast<long double>(M);
    double term_a = 0.0;
    if (k > 0.0) {
        if (al_d >= 1e4) {
            term_a = k * log_p + bb_lgamma_diff_rem(al_d, k);
        } else {
            const long double al = static_cast<long double>(pi) * Ml;
            term_a = static_cast<double>(std::lgammal(kl + al) - std::lgammal(al)) - k * log_M;
        }
    }
    double term_b = 0.0;
    if (n - k > 0.0) {
        if (be_d >= 1e4) {
            term_b = (n - k) * log_q + bb_lgamma_diff_rem(be_d, n - k);
        } else {
            const long double be = static_cast<long double>(om_pi) * Ml;
            term_b = static_cast<double>(std::lgammal((nl - kl) + be) - std::lgammal(be)) - (n - k) * log_M;
        }
    }
    const double term_m = (M >= 1e4)
        ? bb_lgamma_diff_rem(M, n)
        : (static_cast<double>(std::lgammal(nl + Ml) - std::lgammal(Ml)) - n * log_M);
    return static_cast<double>(lcomb) + term_a + term_b - term_m;
}

inline void bb_closed_simplex_score_weight(
    double k, double n, double eta, double rho,
    double& out_u, double& out_w
) {
    double pi = 0.5, om_pi = 0.5;
    bb_ql_expit_pair(eta, pi, om_pi);
    const double pq = pi * om_pi;
    if (rho <= 1e-15) {
        out_u = k - n * pi;
        out_w = std::max(n * pq, 1e-30);
        return;
    }
    const double M = (1.0 - rho) / rho;
    const double al = std::max(pi * M, 1e-300);
    const double be = std::max(om_pi * M, 1e-300);
    const double A = bb_digamma_diff_cf(al, k);
    const double B = bb_digamma_diff_cf(be, n - k);
    const double g = M * pq * (A - B);
    const double t_a = bb_trigamma_diff_cf(al, k);
    const double t_b = bb_trigamma_diff_cf(be, n - k);
    const double w_obs = (M * M) * (pq * pq) * (t_a + t_b) - (1.0 - 2.0 * pi) * g;
    const double w_exp = (n * pq) / (1.0 + (n - 1.0) * rho);
    out_u = g;
    out_w = std::max(w_obs, 0.25 * std::max(w_exp, 1e-30));
}

inline void bb_profile_fit_on_basis(
    const double* k_sub,
    const double* n_sub,
    const double* rho_sub,
    const double* u_mat,
    size_t m_sub,
    size_t rk,
    const double* gamma_warm,
    int max_iter,
    double tol,
    BbQlScratch& sc,
    double* out_gamma,
    double* out_eta,
    double& out_ll,
    bool& out_conv
) {
    if (m_sub == 0 || rk == 0) {
        for (size_t i = 0; i < m_sub; ++i) out_eta[i] = 0.0;
        double ll0 = 0.0;
        for (size_t i = 0; i < m_sub; ++i) {
            ll0 += bb_closed_simplex_loglik_elem(k_sub[i], n_sub[i], 0.0, rho_sub[i], false);
        }
        out_ll = ll0;
        out_conv = true;
        return;
    }

    auto eval_ll = [&](const double* g_vec, double* eta_buf) -> double {
        double ll = 0.0;
        for (size_t i = 0; i < m_sub; ++i) {
            const double* ui = u_mat + i * rk;
            double e_i = 0.0;
            for (size_t j = 0; j < rk; ++j) e_i += ui[j] * g_vec[j];
            if (!std::isfinite(e_i)) return -std::numeric_limits<double>::infinity();
            eta_buf[i] = e_i;
            ll += bb_closed_simplex_loglik_elem(k_sub[i], n_sub[i], e_i, rho_sub[i], false);
        }
        return ll;
    };

    // GL(F)-invariant empirical logit init on orthonormal basis U
    double* g_alt = sc.gamma_alt.data();
    std::fill_n(g_alt, rk, 0.0);
    for (size_t i = 0; i < m_sub; ++i) {
        const double l_emp = std::log((k_sub[i] + 0.5) / (n_sub[i] - k_sub[i] + 0.5));
        const double* ui = u_mat + i * rk;
        for (size_t j = 0; j < rk; ++j) g_alt[j] += ui[j] * l_emp;
    }

    double* g_cur = out_gamma;
    double ll_cur = -std::numeric_limits<double>::infinity();
    if (gamma_warm != nullptr) {
        std::copy_n(gamma_warm, rk, g_cur);
        ll_cur = eval_ll(g_cur, out_eta);
        const double ll_alt = eval_ll(g_alt, sc.eta_try.data());
        if (std::isfinite(ll_alt) && (!std::isfinite(ll_cur) || ll_alt > ll_cur)) {
            std::copy_n(g_alt, rk, g_cur);
            std::copy_n(sc.eta_try.data(), m_sub, out_eta);
            ll_cur = ll_alt;
        }
    } else {
        std::copy_n(g_alt, rk, g_cur);
        ll_cur = eval_ll(g_cur, out_eta);
    }

    double* grad = sc.grad.data();
    double* H = sc.h_mat.data();
    double* delta = sc.delta.data();
    double* g_try = sc.gamma_try.data();
    bool converged = false;

    for (int it = 0; it < max_iter; ++it) {
        double max_w = 0.0;
        for (size_t i = 0; i < m_sub; ++i) {
            double ui_s = 0.0, wi_s = 0.0;
            bb_closed_simplex_score_weight(k_sub[i], n_sub[i], out_eta[i], rho_sub[i], ui_s, wi_s);
            if (wi_s > max_w) max_w = wi_s;
            sc.u_full_sub[i] = ui_s;
            sc.w_full_sub[i] = wi_s;
        }
        splicing_bb_prof_grad_hess_dispatch(
            u_mat, sc.u_full_sub.data(), sc.w_full_sub.data(), m_sub, rk, grad, H
        );
        for (size_t a = 0; a < rk; ++a) {
            for (size_t b = 0; b < a; ++b) H[a * rk + b] = H[b * rk + a];
        }
        double max_g = 0.0;
        for (size_t a = 0; a < rk; ++a) max_g = std::max(max_g, std::abs(grad[a]));
        const double scale_g = std::max(1.0, max_w);
        if (max_g <= 1e-12 * scale_g) {
            converged = true;
            break;
        }
        double max_diag = 0.0;
        for (size_t a = 0; a < rk; ++a) max_diag = std::max(max_diag, H[a * rk + a]);
        if (!(max_diag > 0.0) || !std::isfinite(max_diag)) {
            converged = true;
            break;
        }
        const double ridge = 1e-11 * max_diag;
        for (size_t a = 0; a < rk; ++a) H[a * rk + a] += ridge;

        symmetric_eigh(H, rk, sc.eig_work, sc.eig_vals, sc.eig_vecs);
        double emax = 0.0;
        for (size_t k_i = 0; k_i < rk; ++k_i) {
            if (std::isfinite(sc.eig_vals[k_i]) && sc.eig_vals[k_i] > emax) emax = sc.eig_vals[k_i];
        }
        std::fill_n(delta, rk, 0.0);
        if (emax > 0.0) {
            const double cut = 1e-12 * emax;
            const double* V = sc.eig_vecs.data();
            for (size_t k_i = 0; k_i < rk; ++k_i) {
                if (!(sc.eig_vals[k_i] > cut)) continue;
                double dot = 0.0;
                for (size_t a = 0; a < rk; ++a) dot += V[a * rk + k_i] * grad[a];
                const double coeff = dot / sc.eig_vals[k_i];
                for (size_t a = 0; a < rk; ++a) delta[a] += V[a * rk + k_i] * coeff;
            }
        }
        double dir_d = 0.0;
        for (size_t a = 0; a < rk; ++a) dir_d += grad[a] * delta[a];
        if (!(dir_d > 0.0) || !std::isfinite(dir_d)) {
            const double inv_d = 1.0 / std::max(max_diag, 1e-30);
            for (size_t a = 0; a < rk; ++a) delta[a] = grad[a] * inv_d;
        }

        double max_de = 0.0;
        for (size_t i = 0; i < m_sub; ++i) {
            const double* ui = u_mat + i * rk;
            double de = 0.0;
            for (size_t a = 0; a < rk; ++a) de += ui[a] * delta[a];
            max_de = std::max(max_de, std::abs(de));
        }
        if (max_de > 6.0) {
            const double s_c = 6.0 / max_de;
            for (size_t a = 0; a < rk; ++a) delta[a] *= s_c;
            max_de = 6.0;
        }
        if (max_de <= 1e-13) {
            converged = true;
            break;
        }

        double alpha = 1.0;
        bool accepted = false;
        double ll_try = ll_cur;
        for (int ls = 0; ls < 24; ++ls) {
            for (size_t a = 0; a < rk; ++a) g_try[a] = g_cur[a] + alpha * delta[a];
            ll_try = eval_ll(g_try, sc.eta_try.data());
            if (std::isfinite(ll_try) && ll_try >= ll_cur - 1e-13 * std::max(1.0, std::abs(ll_cur))) {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            converged = (max_g <= 1e-6 * scale_g) || (alpha * max_de <= 1e-8);
            break;
        }
        const double gain = ll_try - ll_cur;
        const double step_de = alpha * max_de;
        std::copy_n(g_try, rk, g_cur);
        std::copy_n(sc.eta_try.data(), m_sub, out_eta);
        ll_cur = (ll_try > ll_cur) ? ll_try : ll_cur;
        if ((std::abs(gain) <= tol * std::max(1.0, std::abs(ll_cur)) && step_de <= 1e-8) || step_de <= 1e-12) {
            converged = true;
            break;
        }
    }
    out_ll = ll_cur;
    out_conv = converged;
}

inline double bb_cond_tail_hypergeom_only(
    int64_t s1_in,
    int64_t s_tot,
    int64_t n1_in,
    int64_t n0_in,
    double q0
) {
    if (n1_in <= 0 || n0_in <= 0 || s_tot < 0 || (s_tot - n1_in) > n0_in ||
        !std::isfinite(q0) || !(q0 > 0.0 && q0 < 1.0)) {
        return 0.0;
    }
    const int64_t k_min = std::max<int64_t>(0, s_tot - n0_in);
    const int64_t k_max = std::min<int64_t>(s_tot, n1_in);
    if (k_min >= k_max) return 1.0;
    const int64_t k_obs = std::clamp<int64_t>(s1_in, k_min, k_max);
    const size_t span = static_cast<size_t>(k_max - k_min + 1);

    double lpmf_stack[513];
    std::vector<double> lpmf_heap;
    double* lpmf = lpmf_stack;
    if (span > 513) {
        lpmf_heap.resize(span);
        lpmf = lpmf_heap.data();
    }

    const double n1f = static_cast<double>(n1_in);
    const double n0f = static_cast<double>(n0_in);
    const double sf = static_cast<double>(s_tot);
    const double raw_delta = std::log(q0 / (1.0 - q0)) - std::log(n1f / n0f);
    const double delta_lo = (std::abs(raw_delta) <= 1e-11) ? 0.0 : raw_delta;

    // Exact cancellation-free multiplicative recurrence avoids large-lgamma subtraction ties
    lpmf[0] = 0.0;
    double lmax = 0.0;
    for (size_t idx = 1; idx < span; ++idx) {
        const double kf = static_cast<double>(k_min + static_cast<int64_t>(idx));
        const double a1 = n1f - kf + 1.0;
        const double a2 = sf - kf + 1.0;
        const double b1 = kf;
        const double b2 = n0f - sf + kf;
        double step = 0.0;
        if (a1 < 1e150 && a2 < 1e150 && b1 < 1e150 && b2 < 1e150) {
            const double num = a1 * a2;
            const double den = b1 * b2;
            step = (num == den) ? 0.0 : std::log(num / den);
        } else {
            step = std::log(a1) + std::log(a2) - std::log(b1) - std::log(b2);
        }
        const double lv = lpmf[idx - 1] + step + delta_lo;
        lpmf[idx] = lv;
        if (lv > lmax) lmax = lv;
    }

    double sum_p = 0.0;
    for (size_t idx = 0; idx < span; ++idx) {
        const double d = lpmf[idx] - lmax;
        lpmf[idx] = (d < -745.0) ? 0.0 : std::exp(d);
        sum_p += lpmf[idx];
    }
    if (!(sum_p > 0.0) || !std::isfinite(sum_p)) return 1.0;
    const double p_obs = lpmf[static_cast<size_t>(k_obs - k_min)];
    const double thresh = p_obs * (1.0 + 1e-12);
    double tail = 0.0;
    for (size_t idx = 0; idx < span; ++idx) {
        if (lpmf[idx] <= thresh) tail += lpmf[idx];
    }
    return bb_ql_clamp(tail / sum_p, 0.0, 1.0);
}

inline double bb_cond_tail_scalar(
    int64_t s1_in,
    int64_t s_tot,
    double q0,
    double tau_cond,
    int64_t n1_in = -1,
    int64_t n0_in = -1
) {
    const bool has_fixed_denoms = (n1_in > 0 && n0_in > 0);
    if (!std::isfinite(q0) || !(q0 > 0.0 && q0 < 1.0) || !std::isfinite(tau_cond)) {
        return 0.0;
    }

    double p_hyp = 0.0;
    if (has_fixed_denoms) {
        if (s_tot < 0 || (s_tot - n1_in) > n0_in) return 0.0;
        p_hyp = bb_cond_tail_hypergeom_only(s1_in, s_tot, n1_in, n0_in, q0);
        if (tau_cond <= 1.0 + 1e-8 || s_tot <= 1) {
            return p_hyp;
        }
    } else if (s_tot <= 0 || s_tot > 512) {
        return 0.0;
    }

    const int64_t s1 = std::clamp<int64_t>(s1_in, 0, s_tot);
    const size_t n = static_cast<size_t>(s_tot);

    double lpmf_stack[513];
    std::vector<double> lpmf_heap;
    double* lpmf = lpmf_stack;
    if (n > 512) {
        lpmf_heap.resize(n + 1);
        lpmf = lpmf_heap.data();
    }
    lpmf[0] = 0.0;
    double lmax = 0.0;

    if (tau_cond <= 1.0 + 1e-8 || s_tot == 1) {
        const double log_odds = std::log(q0 / (1.0 - q0));
        for (size_t k = 1; k <= n; ++k) {
            const double kf = static_cast<double>(k);
            const double nf = static_cast<double>(n);
            lpmf[k] = lpmf[k - 1] + std::log((nf - kf + 1.0) / kf) + log_odds;
            if (lpmf[k] > lmax) lmax = lpmf[k];
        }
    } else {
        const double nf = static_cast<double>(n);
        const double rho = std::min((tau_cond - 1.0) / (nf - 1.0), 1.0 - 1e-6);
        const double M = (1.0 - rho) / rho;
        const double al = q0 * M;
        const double be = (1.0 - q0) * M;
        if (!(al > 0.0)) {
            lpmf[0] = 0.0;
            for (size_t k = 1; k <= n; ++k) lpmf[k] = -std::numeric_limits<double>::infinity();
            lmax = 0.0;
        } else if (!(be > 0.0)) {
            for (size_t k = 0; k < n; ++k) lpmf[k] = -std::numeric_limits<double>::infinity();
            lpmf[n] = 0.0;
            lmax = 0.0;
        } else {
            for (size_t k = 1; k <= n; ++k) {
                const double kf = static_cast<double>(k);
                const double num = (nf - kf + 1.0) * (kf - 1.0 + al);
                const double den = kf * (nf - kf + be);
                lpmf[k] = (num > 0.0 && den > 0.0)
                    ? (lpmf[k - 1] + std::log(num / den))
                    : -std::numeric_limits<double>::infinity();
                if (lpmf[k] > lmax) lmax = lpmf[k];
            }
        }
    }

    double sum_p = 0.0;
    for (size_t k = 0; k <= n; ++k) {
        const double d = lpmf[k] - lmax;
        lpmf[k] = (d < -745.0) ? 0.0 : std::exp(d);
        sum_p += lpmf[k];
    }
    if (!(sum_p > 0.0) || !std::isfinite(sum_p)) return 1.0;
    const double p_obs = lpmf[static_cast<size_t>(s1)];
    const double thresh = p_obs * (1.0 + 1e-12);
    double tail = 0.0;
    for (size_t k = 0; k <= n; ++k) {
        if (lpmf[k] <= thresh) tail += lpmf[k];
    }
    const double p_bb = bb_ql_clamp(tail / sum_p, 0.0, 1.0);
    return has_fixed_denoms ? std::max(p_hyp, p_bb) : p_bb;
}

int splicing_ql_cm_impl(
    const double* y_ptr,
    const double* n_cl_ptr,
    const int64_t* cl_offsets_ptr,
    const double* q_full_ptr,
    const double* q_null_ptr,
    const double* phi_ptr,
    const int32_t* sample_cl_ptr,
    const int8_t* arm_flag_ptr,
    const double* sample_var_scale_ptr,
    size_t n_cl,
    size_t e_rows,
    size_t m,
    size_t f,
    size_t p_sample_cl,
    int phi_2d,
    int max_iter,
    double tol,
    int compute_hc2,
    int use_cluster_pooled_hc2,
    size_t n_threads,
    double* out_cl_dev_null,
    double* out_cl_dev_full,
    double* out_cl_df_resid,
    double* out_cl_v0_mean,
    double* out_cl_phi_num,
    double* out_cl_phi_den,
    uint8_t* out_cl_has_bd,
    uint8_t* out_cl_conv,
    double* out_j_dd_add,
    double* out_j_delta_canon,
    double* out_j_w_null,
    double* out_j_bin_floor,
    double* out_j_r_hc2,
    double* out_j_df_hc2,
    double* out_j_v_model,
    double* out_j_cl_scores,
    uint8_t* out_j_cl_rep,
    double* out_j_csep_s2_cl,
    double* out_j_csep_df_cl,
    uint8_t* out_j_is_csep,
    uint8_t* out_j_has_bd,
    double* out_j_pi_full,
    double* out_j_gamma_full,
    double* out_j_s2_act,
    double* out_j_df_act,
    double* out_j_e0_null,
    double* out_j_e1_null,
    double* out_j_e_eff_bart,
    double* out_j_sample_scores
) {
    if (!y_ptr || !n_cl_ptr || !cl_offsets_ptr || !q_full_ptr || !phi_ptr ||
        !out_cl_dev_null || !out_cl_dev_full || !out_cl_df_resid || !out_cl_v0_mean ||
        !out_cl_has_bd || !out_cl_conv || !out_j_dd_add || !out_j_delta_canon ||
        !out_j_w_null || !out_j_bin_floor || !out_j_is_csep || !out_j_has_bd) {
        return -1;
    }
    if (f > 1 && !q_null_ptr) return -1;
    if (m < 1 || f < 1 || f > m || max_iter < 1 || !std::isfinite(tol) || tol <= 0.0) {
        return -2;
    }
    if (phi_2d != 0 && phi_2d != 1) return -2;
    const bool has_sample_cl = (sample_cl_ptr != nullptr);
    if (has_sample_cl) {
        if (p_sample_cl < 2) return -2;
        for (size_t i = 0; i < m; ++i) {
            if (sample_cl_ptr[i] < 0 || static_cast<size_t>(sample_cl_ptr[i]) >= p_sample_cl) {
                return -2;
            }
        }
    } else if (p_sample_cl != 0) {
        return -2;
    }
    if (n_cl == 0) return (e_rows == 0 && cl_offsets_ptr[0] == 0) ? 0 : -2;

    if (cl_offsets_ptr[0] != 0) return -2;
    for (size_t c = 0; c < n_cl; ++c) {
        if (cl_offsets_ptr[c + 1] < cl_offsets_ptr[c] ||
            (cl_offsets_ptr[c + 1] - cl_offsets_ptr[c]) < 2) {
            return -2;
        }
    }
    if (static_cast<size_t>(cl_offsets_ptr[n_cl]) != e_rows) return -2;

    [[maybe_unused]] int eff_threads = 1;
#ifdef _OPENMP
    const int max_t = std::max(omp_get_max_threads(), 1);
    eff_threads = (n_threads > 0) ? static_cast<int>(std::min<size_t>(n_threads, static_cast<size_t>(max_t))) : max_t;
    if (eff_threads < 1) eff_threads = 1;
#else
    (void)n_threads;
#endif

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const size_t p_alloc = has_sample_cl ? p_sample_cl : 1;
    int err_flag = 0;

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads) if (n_cl >= 16 && eff_threads > 1)
#endif
    {
        bool sc_ok = false;
        std::unique_ptr<CmQlScratch> sc_ptr;
        std::vector<double> d_cl_sub_buf;
        std::vector<double> k_df_sub_buf;
        std::vector<double> vscale_sub_buf;
        try {
            sc_ptr = std::make_unique<CmQlScratch>(m, f, p_alloc);
            d_cl_sub_buf.resize(m);
            k_df_sub_buf.resize(m);
            vscale_sub_buf.resize(m);
            sc_ok = true;
        } catch (...) {
#ifdef _OPENMP
            #pragma omp atomic write
#endif
            err_flag = -4;
        }

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 16)
#endif
        for (size_t c = 0; c < n_cl; ++c) {
            if (!sc_ok) continue;
            CmQlScratch& sc = *sc_ptr;
            const size_t row0 = static_cast<size_t>(cl_offsets_ptr[c]);
            const size_t row1 = static_cast<size_t>(cl_offsets_ptr[c + 1]);
            const size_t J = row1 - row0;
            const size_t Jm1 = J - 1;
            const size_t dim = Jm1 * f;
            try {
                sc.ensure(J);
            } catch (...) {
                sc.cap_j = 0;
#ifdef _OPENMP
                #pragma omp atomic write
#endif
                err_flag = -4;
                continue;
            }

            out_cl_dev_null[c] = qnan;
            out_cl_dev_full[c] = qnan;
            out_cl_df_resid[c] = 0.0;
            out_cl_v0_mean[c] = qnan;
            out_cl_has_bd[c] = 0;
            out_cl_conv[c] = 0;
            if (out_cl_phi_num) std::fill_n(out_cl_phi_num + c * m, m, 0.0);
            if (out_cl_phi_den) std::fill_n(out_cl_phi_den + c * m, m, 0.0);

            for (size_t j = 0; j < J; ++j) {
                const size_t gj = row0 + j;
                out_j_dd_add[gj] = qnan;
                out_j_delta_canon[gj] = qnan;
                out_j_w_null[gj] = qnan;
                out_j_bin_floor[gj] = 1.0;
                out_j_is_csep[gj] = 0;
                out_j_has_bd[gj] = 0;
                if (out_j_r_hc2) out_j_r_hc2[gj] = qnan;
                if (out_j_df_hc2) out_j_df_hc2[gj] = qnan;
                if (out_j_v_model) out_j_v_model[gj] = qnan;
                if (out_j_cl_scores && has_sample_cl) {
                    std::fill_n(out_j_cl_scores + gj * p_sample_cl, p_sample_cl, 0.0);
                }
                if (out_j_cl_rep) out_j_cl_rep[gj] = 0;
                if (out_j_csep_s2_cl) out_j_csep_s2_cl[gj] = qnan;
                if (out_j_csep_df_cl) out_j_csep_df_cl[gj] = 0.0;
                if (out_j_pi_full) std::fill_n(out_j_pi_full + gj * m, m, qnan);
                if (out_j_gamma_full) std::fill_n(out_j_gamma_full + gj * f, f, qnan);
                if (out_j_s2_act) out_j_s2_act[gj] = qnan;
                if (out_j_df_act) out_j_df_act[gj] = 0.0;
                if (out_j_e0_null) out_j_e0_null[gj] = 0.0;
                if (out_j_e1_null) out_j_e1_null[gj] = 0.0;
                if (out_j_e_eff_bart) out_j_e_eff_bart[gj] = qnan;
                if (out_j_sample_scores) std::fill_n(out_j_sample_scores + gj * m, m, 0.0);
            }

            const double* y_cl = y_ptr + row0 * m;
            const double* n_cl = n_cl_ptr + c * m;
            const double* phi_row = phi_2d ? (phi_ptr + c * m) : nullptr;
            const double phi_sc = phi_2d ? 0.0 : phi_ptr[c];

            bool ok_in = true;
            if (!phi_2d && (!std::isfinite(phi_sc) || phi_sc < 0.0)) ok_in = false;
            for (size_t i = 0; i < m && ok_in; ++i) {
                const double ni = n_cl[i];
                const double phii = phi_2d ? phi_row[i] : phi_sc;
                if (!std::isfinite(ni) || !(ni > 0.0) || !std::isfinite(phii) || phii < 0.0) {
                    ok_in = false;
                    break;
                }
                sc.phi_eff[i] = bb_ql_eff_phi(ni, phii);
                for (size_t j = 0; j < J; ++j) {
                    const double yji = y_cl[j * m + i];
                    if (!std::isfinite(yji) || yji < 0.0) {
                        ok_in = false;
                        break;
                    }
                }
            }
            if (!ok_in) continue;

            size_t ref = 0;
            double best_sum = -1.0;
            for (size_t j = 0; j < J; ++j) {
                double sj = 0.0;
                for (size_t i = 0; i < m; ++i) sj += y_cl[j * m + i];
                if (sj > best_sum) {
                    best_sum = sj;
                    ref = j;
                }
            }
            size_t nr_pos = 0;
            for (size_t j = 0; j < J; ++j) {
                if (j != ref) sc.non_ref[nr_pos++] = j;
            }
            const size_t* non_ref = sc.non_ref.data();

            double dev_null = 0.0;
            bool conv_null = true;
            cm_fit_cluster_on_basis(
                y_cl, n_cl, sc.phi_eff.data(), (f > 1) ? q_null_ptr : nullptr,
                J, m, f - 1, ref, non_ref, nullptr, max_iter, tol, sc,
                sc.g_null.data(), sc.eta_null.data(), sc.pi_null.data(), sc.mu_null.data(),
                sc.dev_null_jm.data(), dev_null, conv_null
            );

            double sum_y_tot = 0.0;
            for (size_t j = 0; j < J; ++j) {
                double syj = 0.0;
                for (size_t i = 0; i < m; ++i) syj += y_cl[j * m + i];
                sc.w_null_j[j] = syj;
                sum_y_tot += syj;
            }
            if (sum_y_tot > 0.0 && std::isfinite(sum_y_tot)) {
                for (size_t j = 0; j < J; ++j) sc.w_null_j[j] /= sum_y_tot;
            } else {
                const double unif = 1.0 / static_cast<double>(J);
                for (size_t j = 0; j < J; ++j) sc.w_null_j[j] = unif;
            }
            double v0_acc = 0.0;
            for (size_t i = 0; i < m; ++i) {
                const double pe = sc.phi_eff[i];
                double sum_pi2 = 0.0;
                double sv0 = 0.0;
                double sr0 = 0.0;
                for (size_t j = 0; j < J; ++j) {
                    const double pij = sc.pi_null[j * m + i];
                    const double muj = sc.mu_null[j * m + i];
                    const double inv_d = 1.0 / (1.0 + pe * muj);
                    const double vj = muj * inv_d;
                    const double rj = (y_cl[j * m + i] - muj) * inv_d;
                    sc.v0_mat[j * m + i] = vj;
                    sc.r0_mat[j * m + i] = rj;
                    sv0 += vj;
                    sr0 += rj;
                    sum_pi2 += pij * pij;
                }
                sc.sum_v0[i] = sv0;
                sc.sum_r[i] = sr0;
                v0_acc += n_cl[i] * std::max(1.0 - sum_pi2, 0.0) / static_cast<double>(Jm1);
            }
            out_cl_v0_mean[c] = v0_acc / static_cast<double>(m);
            for (size_t j = 0; j < J; ++j) out_j_w_null[row0 + j] = sc.w_null_j[j];

            std::fill_n(sc.g_full.data(), dim, 0.0);
            if (f > 1) {
                for (size_t a = 0; a < Jm1; ++a) {
                    for (size_t p = 0; p < f - 1; ++p) {
                        sc.g_full[a * f + p] = sc.g_null[a * (f - 1) + p];
                    }
                }
            }
            double dev_full = 0.0;
            bool conv_full = true;
            cm_fit_cluster_on_basis(
                y_cl, n_cl, sc.phi_eff.data(), q_full_ptr,
                J, m, f, ref, non_ref, sc.g_full.data(), max_iter, tol, sc,
                sc.g_full.data(), sc.eta_full.data(), sc.pi_full.data(), sc.mu_full.data(),
                sc.dev_full_jm.data(), dev_full, conv_full
            );
            if (std::isfinite(dev_full) && std::isfinite(dev_null) && dev_full > dev_null) {
                dev_full = dev_null;
            }
            out_cl_dev_null[c] = dev_null;
            out_cl_dev_full[c] = dev_full;
            out_cl_conv[c] = (conv_null && conv_full) ? 1 : 0;

            if (out_j_pi_full) {
                for (size_t j = 0; j < J; ++j) {
                    std::copy_n(sc.pi_full.data() + j * m, m, out_j_pi_full + (row0 + j) * m);
                }
            }

            uint8_t* bz_f = sc.bz_full.data();
            uint8_t* bz_n = sc.bz_null.data();
            bool any_cl_bd = false;
            size_t tot_obs_df = 0;
            for (size_t i = 0; i < m; ++i) {
                double max_ef = sc.eta_full[0 * m + i];
                double max_en = sc.eta_null[0 * m + i];
                for (size_t j = 1; j < J; ++j) {
                    if (sc.eta_full[j * m + i] > max_ef) max_ef = sc.eta_full[j * m + i];
                    if (sc.eta_null[j * m + i] > max_en) max_en = sc.eta_null[j * m + i];
                }
                size_t a_i = 0;
                const double pe = sc.phi_eff[i];
                double sr1 = 0.0;
                double sv1 = 0.0;
                for (size_t j = 0; j < J; ++j) {
                    const double yji = y_cl[j * m + i];
                    const double muf = sc.mu_full[j * m + i];
                    const double mun = sc.mu_null[j * m + i];
                    const bool is_bf = (yji <= 0.0) && ((muf < 1e-5) || (sc.eta_full[j * m + i] - max_ef <= -16.0));
                    const bool is_bn = (f > 1) && (yji <= 0.0) && ((mun < 1e-5) || (sc.eta_null[j * m + i] - max_en <= -16.0));
                    bz_f[j * m + i] = is_bf ? 1 : 0;
                    bz_n[j * m + i] = is_bn ? 1 : 0;
                    if (is_bf) {
                        any_cl_bd = true;
                        sc.v1_mat[j * m + i] = 0.0;
                        sc.r1_mat[j * m + i] = 0.0;
                    } else {
                        ++a_i;
                        const double inv_d = 1.0 / (1.0 + pe * muf);
                        const double vj = muf * inv_d;
                        sc.v1_mat[j * m + i] = vj;
                        sc.r1_mat[j * m + i] = (yji - muf) * inv_d;
                        sv1 += vj;
                        sr1 += sc.r1_mat[j * m + i];
                    }
                }
                sc.sum_v1[i] = sv1;
                sc.sum_r1[i] = sr1;
                const size_t a_df_i = (a_i > 1) ? (a_i - 1) : 1;
                sc.cl_a_df[i] = static_cast<double>(a_df_i);
                double sum_dev_i = 0.0;
                for (size_t j = 0; j < J; ++j) sum_dev_i += sc.dev_full_jm[j * m + i];
                sc.cl_d_bar[i] = sum_dev_i / static_cast<double>(a_df_i);
                if (a_i > 1) tot_obs_df += (a_i - 1);
            }
            out_cl_has_bd[c] = any_cl_bd ? 1 : 0;

            double* H = sc.h_mat.data();
            double* w_blk = sc.w_blk.data();
            std::fill_n(H, dim * dim, 0.0);
            for (size_t i = 0; i < m; ++i) {
                const double svi = sc.sum_v1[i];
                if (!(svi > 0.0)) continue;
                const double* qi = q_full_ptr + i * f;
                for (size_t a = 0; a < Jm1; ++a) {
                    const size_t ja = non_ref[a];
                    const double pia = bz_f[ja * m + i] ? 0.0 : sc.pi_full[ja * m + i];
                    const double va = sc.v1_mat[ja * m + i];
                    for (size_t b = a; b < Jm1; ++b) {
                        const size_t jb = non_ref[b];
                        const double pib = bz_f[jb * m + i] ? 0.0 : sc.pi_full[jb * m + i];
                        const double vb = sc.v1_mat[jb * m + i];
                        double wab = -pia * vb - va * pib + svi * pia * pib;
                        if (a == b) wab += va;
                        w_blk[a * Jm1 + b] = wab;
                    }
                }
                for (size_t a = 0; a < Jm1; ++a) {
                    for (size_t b = a; b < Jm1; ++b) {
                        const double wab = w_blk[a * Jm1 + b];
                        for (size_t p = 0; p < f; ++p) {
                            const double wqp = wab * qi[p];
                            const size_t row = a * f + p;
                            const size_t q_start = (a == b) ? p : 0;
                            for (size_t q = q_start; q < f; ++q) {
                                H[row * dim + (b * f + q)] += wqp * qi[q];
                            }
                        }
                    }
                }
            }
            double max_diag_h = 0.0;
            for (size_t r = 0; r < dim; ++r) {
                if (std::isfinite(H[r * dim + r]) && H[r * dim + r] > max_diag_h) {
                    max_diag_h = H[r * dim + r];
                }
                for (size_t col = 0; col < r; ++col) H[r * dim + col] = H[col * dim + r];
            }

            const bool want_h_inv = (out_cl_phi_num && out_cl_phi_den);
            bool chol_fast_ok = (max_diag_h > 0.0);
            const double chol_pivot_cut = 1e-6 * max_diag_h;
            double* L = sc.chol_l.data();
            if (chol_fast_ok) {
                for (size_t r = 0; r < dim; ++r) {
                    for (size_t col = 0; col <= r; ++col) {
                        double s = H[r * dim + col];
                        for (size_t k_i = 0; k_i < col; ++k_i) s -= L[r * dim + k_i] * L[col * dim + k_i];
                        if (r == col) {
                            if (!std::isfinite(s) || !(s > chol_pivot_cut)) {
                                chol_fast_ok = false;
                                break;
                            }
                            L[r * dim + col] = std::sqrt(s);
                        } else {
                            L[r * dim + col] = s / L[col * dim + col];
                        }
                    }
                    if (!chol_fast_ok) break;
                }
            }

            size_t p_eff = 0;
            bool has_h_inv = false;
            if (chol_fast_ok) {
                p_eff = dim;
                if (want_h_inv) {
                    double* Linv = sc.eig_work.data();
                    double* H_inv = sc.h_inv.data();
                    for (size_t r = 0; r < dim; ++r) {
                        Linv[r * dim + r] = 1.0 / L[r * dim + r];
                        for (size_t col = r + 1; col < dim; ++col) Linv[r * dim + col] = 0.0;
                        for (size_t col = 0; col < r; ++col) {
                            double s = 0.0;
                            for (size_t k_i = col; k_i < r; ++k_i) s -= L[r * dim + k_i] * Linv[k_i * dim + col];
                            Linv[r * dim + col] = s / L[r * dim + r];
                        }
                    }
                    for (size_t r = 0; r < dim; ++r) {
                        for (size_t col = 0; col <= r; ++col) {
                            double s = 0.0;
                            for (size_t k_i = r; k_i < dim; ++k_i) s += Linv[k_i * dim + r] * Linv[k_i * dim + col];
                            H_inv[r * dim + col] = s;
                            H_inv[col * dim + r] = s;
                        }
                    }
                    has_h_inv = true;
                }
            } else {
                symmetric_eigh(H, dim, sc.eig_work, sc.eig_vals, sc.eig_vecs);
                double emax_h = 0.0;
                for (size_t k_i = 0; k_i < dim; ++k_i) {
                    if (std::isfinite(sc.eig_vals[k_i]) && sc.eig_vals[k_i] > emax_h) emax_h = sc.eig_vals[k_i];
                }
                const double cut_h = 1e-10 * emax_h;
                if (emax_h > 0.0) {
                    for (size_t k_i = 0; k_i < dim; ++k_i) {
                        if (sc.eig_vals[k_i] > cut_h) ++p_eff;
                    }
                    if (want_h_inv) {
                        double* H_inv = sc.h_inv.data();
                        const double* Vh = sc.eig_vecs.data();
                        for (size_t r = 0; r < dim; ++r) {
                            for (size_t col = 0; col <= r; ++col) {
                                double s = 0.0;
                                for (size_t k_i = 0; k_i < dim; ++k_i) {
                                    if (sc.eig_vals[k_i] > cut_h) {
                                        s += (Vh[r * dim + k_i] * Vh[col * dim + k_i]) / sc.eig_vals[k_i];
                                    }
                                }
                                H_inv[r * dim + col] = s;
                                H_inv[col * dim + r] = s;
                            }
                        }
                        has_h_inv = true;
                    }
                }
            }
            const double cl_df_res_val = (tot_obs_df > p_eff) ? static_cast<double>(tot_obs_df - p_eff) : 0.0;
            out_cl_df_resid[c] = cl_df_res_val;

            if (has_h_inv) {
                double* H_inv = sc.h_inv.data();
                for (size_t i = 0; i < m; ++i) {
                    if (!(n_cl[i] > 1.0)) continue;
                    bool all_int = true;
                    for (size_t j = 0; j < J; ++j) {
                        if (bz_f[j * m + i] || !(sc.mu_full[j * m + i] > 1e-6)) {
                            all_int = false;
                            break;
                        }
                    }
                    if (!all_int) continue;
                    const double svi = sc.sum_v1[i];
                    const double* qi = q_full_ptr + i * f;
                    double tr_hw = 0.0;
                    for (size_t a = 0; a < Jm1; ++a) {
                        const size_t ja = non_ref[a];
                        const double pia = sc.pi_full[ja * m + i];
                        const double va = sc.v1_mat[ja * m + i];
                        for (size_t b = a; b < Jm1; ++b) {
                            const size_t jb = non_ref[b];
                            const double pib = sc.pi_full[jb * m + i];
                            const double vb = sc.v1_mat[jb * m + i];
                            double wab = -pia * vb - va * pib + svi * pia * pib;
                            if (a == b) wab += va;
                            double qhq = 0.0;
                            for (size_t p = 0; p < f; ++p) {
                                const double qp = qi[p];
                                const double* hrow = H_inv + (a * f + p) * dim + b * f;
                                for (size_t q = 0; q < f; ++q) qhq += qp * hrow[q] * qi[q];
                            }
                            tr_hw += ((a == b) ? 1.0 : 2.0) * wab * qhq;
                        }
                    }
                    const double h_ci = bb_ql_clamp(tr_hw / static_cast<double>(Jm1), 0.0, 0.999);
                    if (h_ci >= 0.99) continue;
                    const double omh = 1.0 - h_ci;
                    double chi2_i = 0.0;
                    double sum_pi2 = 0.0;
                    for (size_t j = 0; j < J; ++j) {
                        const double diff = y_cl[j * m + i] - sc.mu_full[j * m + i];
                        chi2_i += (diff * diff) / sc.mu_full[j * m + i];
                        const double pij = sc.pi_full[j * m + i];
                        sum_pi2 += pij * pij;
                    }
                    out_cl_phi_num[c * m + i] = chi2_i - omh * static_cast<double>(Jm1);
                    out_cl_phi_den[c * m + i] = omh * (n_cl[i] - 1.0) * std::max(1.0 - sum_pi2, 0.0);
                }
            }

            for (size_t j = 0; j < J; ++j) {
                double d0_j = 0.0;
                double d1_j = 0.0;
                bool has_bd_j = false;
                for (size_t i = 0; i < m; ++i) {
                    d0_j += sc.dev_null_jm[j * m + i];
                    d1_j += sc.dev_full_jm[j * m + i];
                    if (bz_f[j * m + i]) has_bd_j = true;
                }
                out_j_dd_add[row0 + j] = (d0_j > d1_j) ? (d0_j - d1_j) : 0.0;
                out_j_has_bd[row0 + j] = has_bd_j ? 1 : 0;
            }

            for (size_t p = 0; p < f; ++p) {
                double w_mean_p = 0.0;
                for (size_t j = 0; j < J; ++j) {
                    double gj_p = 0.0;
                    if (!any_cl_bd) {
                        if (j != ref) {
                            const size_t a = (j < ref) ? j : (j - 1);
                            gj_p = sc.g_full[a * f + p];
                        }
                    } else {
                        for (size_t i = 0; i < m; ++i) {
                            const double lp = std::log((sc.mu_full[j * m + i] + 0.5) / (n_cl[i] + 0.5 * static_cast<double>(J)));
                            gj_p += lp * q_full_ptr[i * f + p];
                        }
                    }
                    sc.q_row_buf[j] = gj_p;
                    w_mean_p += sc.w_null_j[j] * gj_p;
                }
                for (size_t j = 0; j < J; ++j) {
                    const double centered = sc.q_row_buf[j] - w_mean_p;
                    if (out_j_gamma_full) out_j_gamma_full[(row0 + j) * f + p] = centered;
                    if (p == f - 1) out_j_delta_canon[row0 + j] = centered;
                }
            }

            // Recompute sum_r0 (clobbered by cm_fit_cluster_on_basis full fit!) if sample scores requested
            if (out_j_sample_scores) {
                for (size_t i = 0; i < m; ++i) {
                    double sr0 = 0.0;
                    for (size_t j = 0; j < J; ++j) sr0 += sc.r0_mat[j * m + i];
                    sc.sum_r[i] = sr0;
                }
            }

            BbQlScratch& bsc = sc.bb_sc;
            for (size_t j = 0; j < J; ++j) {
                const size_t gj = row0 + j;
                double sum_fac = 0.0;
                size_t cnt_fac = 0;
                size_t m_full_j = 0;
                size_t m_null_j = 0;
                double e0_acc = 0.0;
                double e1_acc = 0.0;
                double sum_wu2 = 0.0;
                for (size_t i = 0; i < m; ++i) {
                    const double pij0 = sc.pi_null[j * m + i];
                    const double muj0 = sc.mu_null[j * m + i];
                    const double v0j = sc.v0_mat[j * m + i];
                    const double sv0 = sc.sum_v0[i];
                    const double om_p0 = std::max(1.0 - pij0, 0.0);
                    const double w0_ji = v0j * om_p0 * om_p0 + pij0 * pij0 * std::max(sv0 - v0j, 0.0);
                    const double base_v = n_cl[i] * pij0 * om_p0;
                    const double fac_ji = (base_v > 1e-300)
                        ? bb_ql_clamp(w0_ji / base_v, 1e-12, 1.0)
                        : (1.0 / (1.0 + sc.phi_eff[i] * muj0));
                    bsc.w_null_all[i] = w0_ji;
                    bsc.fac_null_all[i] = fac_ji;
                    if (arm_flag_ptr) {
                        if (arm_flag_ptr[i] == 0) e0_acc += muj0;
                        else if (arm_flag_ptr[i] == 1) e1_acc += muj0;
                    }
                    if (!bz_n[j * m + i]) {
                        bsc.idx_null[m_null_j++] = i;
                        sum_fac += fac_ji;
                        ++cnt_fac;
                        const double u_dir_i = q_full_ptr[i * f + (f - 1)];
                        sum_wu2 += w0_ji * u_dir_i * u_dir_i;
                    }
                    if (out_j_sample_scores) {
                        if (!bz_n[j * m + i] && w0_ji > 1e-30) {
                            const double u0_ji = sc.r0_mat[j * m + i] - pij0 * sc.sum_r[i];
                            out_j_sample_scores[gj * m + i] = u0_ji / std::sqrt(w0_ji);
                        } else {
                            out_j_sample_scores[gj * m + i] = 0.0;
                        }
                    }
                    const bool upper_bd = (y_cl[j * m + i] >= n_cl[i]) && (sc.mu_full[j * m + i] > n_cl[i] - 1e-5);
                    if (!bz_f[j * m + i] && !upper_bd) {
                        bsc.idx_full[m_full_j++] = i;
                    }
                }
                if (out_j_e0_null) out_j_e0_null[gj] = e0_acc;
                if (out_j_e1_null) out_j_e1_null[gj] = e1_acc;
                if (out_j_e_eff_bart) {
                    if (sum_wu2 > 1e-30) {
                        double inv_e_eff = 0.0;
                        for (size_t t = 0; t < m_null_j; ++t) {
                            const size_t i = bsc.idx_null[t];
                            const double u_dir_i = q_full_ptr[i * f + (f - 1)];
                            const double p_i = (bsc.w_null_all[i] * u_dir_i * u_dir_i) / sum_wu2;
                            const double mu_min = std::min(sc.mu_null[j * m + i], std::max(n_cl[i] - sc.mu_null[j * m + i], 0.0));
                            inv_e_eff += (p_i * p_i) / std::max(mu_min, 1e-8);
                        }
                        out_j_e_eff_bart[gj] = (inv_e_eff > 0.0 && std::isfinite(inv_e_eff)) ? (1.0 / inv_e_eff) : 0.0;
                    } else {
                        out_j_e_eff_bart[gj] = 0.0;
                    }
                }
                const double default_bf = (cnt_fac > 0)
                    ? bb_ql_clamp(sum_fac / static_cast<double>(cnt_fac), 1e-12, 1.0)
                    : 1.0;
                out_j_bin_floor[gj] = default_bf;

                size_t rk_j = 0;
                bool c_ident_j = false;
                if (m_full_j > 0) {
                    bb_ql_extract_sub_basis(
                        q_full_ptr, m, f, bsc.idx_full.data(), m_full_j, true,
                        bsc, bsc.u_full.data(), rk_j, bsc.c_sub.data(), c_ident_j
                    );
                }
                const bool is_csep_j = (!c_ident_j) || (m_full_j == 0);
                out_j_is_csep[gj] = is_csep_j ? 1 : 0;

                const bool need_act = (out_j_s2_act != nullptr || out_j_df_act != nullptr);
                if (compute_hc2 == 0 && !need_act) continue;

                double sum_d_pair = 0.0;
                for (size_t t = 0; t < m_full_j; ++t) {
                    const size_t i = bsc.idx_full[t];
                    bsc.w_sub[t] = bsc.w_null_all[i];
                    bsc.fac_sub[t] = bsc.fac_null_all[i];
                    const double pij1 = sc.pi_full[j * m + i];
                    const double om_p1 = std::max(1.0 - pij1, 0.0);
                    const double v1j = sc.v1_mat[j * m + i];
                    bsc.u_full_sub[t] = sc.r1_mat[j * m + i] - pij1 * sc.sum_r1[i];
                    bsc.w_full_sub[t] = v1j * om_p1 * om_p1 + pij1 * pij1 * std::max(sc.sum_v1[i] - v1j, 0.0);
                    const double y_rest = std::max(n_cl[i] - y_cl[j * m + i], 0.0);
                    const double mu_rest = std::max(n_cl[i] - sc.mu_full[j * m + i], 0.0);
                    const double dp_t = sc.dev_full_jm[j * m + i] + cm_nb_dev_elem(y_rest, mu_rest, sc.phi_eff[i]);
                    bsc.d_obs_sub[t] = dp_t;
                    sum_d_pair += dp_t;
                    d_cl_sub_buf[t] = sc.cl_d_bar[i];
                    k_df_sub_buf[t] = sc.cl_a_df[i];
                    if (sample_var_scale_ptr != nullptr) {
                        vscale_sub_buf[t] = sample_var_scale_ptr[i];
                    }
                }

                // Pillar A: Active-support replicate quasi-dispersion across ALL junctions (incl. csep!)
                if (need_act && rk_j > 0 && m_full_j > rk_j) {
                    const double df_act = static_cast<double>(m_full_j - rk_j);
                    if (out_j_df_act) out_j_df_act[gj] = df_act;
                    if (out_j_s2_act) out_j_s2_act[gj] = std::max(sum_d_pair / df_act, 0.0);
                }

                if (compute_hc2 == 0) continue;

                if (!has_sample_cl) {
                    if (!is_csep_j && rk_j > 0 && m_full_j > rk_j) {
                        double r_h = qnan, df_h = qnan, v_m = qnan, bf_v = default_bf;
                        if (use_cluster_pooled_hc2 != 0 && J > 2) {
                            bb_ql_hc2_null_cluster_pooled(
                                bsc.u_full.data(), m_full_j, rk_j, bsc.c_sub.data(),
                                bsc.w_sub.data(), bsc.fac_sub.data(),
                                d_cl_sub_buf.data(), k_df_sub_buf.data(),
                                sample_var_scale_ptr ? vscale_sub_buf.data() : nullptr,
                                cl_df_res_val,
                                bsc, r_h, df_h, v_m, bf_v
                            );
                        } else {
                            bb_ql_hc2_null_from_basis(
                                bsc.u_full.data(), m_full_j, rk_j, bsc.c_sub.data(),
                                bsc.w_sub.data(), bsc.fac_sub.data(), bsc.d_obs_sub.data(),
                                bsc, r_h, df_h, v_m, bf_v
                            );
                        }
                        if (out_j_r_hc2) out_j_r_hc2[gj] = r_h;
                        if (out_j_df_hc2) out_j_df_hc2[gj] = df_h;
                        if (out_j_v_model) out_j_v_model[gj] = v_m;
                        out_j_bin_floor[gj] = bf_v;
                    }
                } else {
                    if (!is_csep_j && rk_j > 0 && m_full_j > rk_j) {
                        double r_c = qnan, df_c = qnan, v_m = qnan, bf_v = default_bf;
                        bool rep = false;
                        bb_ql_cr2_null_from_basis(
                            bsc.u_full.data(), m_full_j, rk_j, bsc.c_sub.data(),
                            bsc.w_sub.data(), bsc.fac_sub.data(),
                            bsc.u_full_sub.data(), bsc.w_full_sub.data(),
                            bsc.idx_full.data(), sample_cl_ptr, p_sample_cl,
                            bsc, r_c, df_c, v_m, bf_v,
                            out_j_cl_scores ? (out_j_cl_scores + gj * p_sample_cl) : nullptr,
                            rep
                        );
                        if (out_j_cl_rep) out_j_cl_rep[gj] = rep ? 1 : 0;
                        if (rep) {
                            if (out_j_r_hc2) out_j_r_hc2[gj] = r_c;
                            if (out_j_df_hc2) out_j_df_hc2[gj] = df_c;
                            if (out_j_v_model) out_j_v_model[gj] = v_m;
                            out_j_bin_floor[gj] = bf_v;
                        }
                    } else {
                        bool rep = false;
                        if (m_null_j > 0) {
                            size_t rk_nf = 0;
                            bool c_nf_ident = false;
                            bb_ql_extract_sub_basis(
                                q_full_ptr, m, f, bsc.idx_null.data(), m_null_j, true,
                                bsc, bsc.u_nf.data(), rk_nf, bsc.c_nf.data(), c_nf_ident
                            );
                            if (c_nf_ident && rk_nf > 0 && m_null_j > rk_nf) {
                                for (size_t t = 0; t < m_null_j; ++t) {
                                    const size_t i = bsc.idx_null[t];
                                    bsc.w_sub[t] = bsc.w_null_all[i];
                                    bsc.fac_sub[t] = bsc.fac_null_all[i];
                                }
                                double d1 = qnan, d2 = qnan, d3 = qnan, bf_v = default_bf;
                                bb_ql_cr2_null_from_basis(
                                    bsc.u_nf.data(), m_null_j, rk_nf, bsc.c_nf.data(),
                                    bsc.w_sub.data(), bsc.fac_sub.data(),
                                    nullptr, nullptr,
                                    bsc.idx_null.data(), sample_cl_ptr, p_sample_cl,
                                    bsc, d1, d2, d3, bf_v, nullptr, rep
                                );
                                if (rep) out_j_bin_floor[gj] = bf_v;
                            }
                        }
                        if (out_j_cl_rep) out_j_cl_rep[gj] = rep ? 1 : 0;

                        if (rep && m_full_j > 0 && rk_j > 0) {
                            double w_max_f = 0.0;
                            for (size_t t = 0; t < m_full_j; ++t) {
                                if (bsc.w_full_sub[t] > w_max_f) w_max_f = bsc.w_full_sub[t];
                            }
                            if (w_max_f > 0.0) {
                                const double inv_wf = 1.0 / w_max_f;
                                double* Hf = bsc.h_mat.data();
                                for (size_t a = 0; a < rk_j; ++a) {
                                    for (size_t b = 0; b <= a; ++b) {
                                        double s = 0.0;
                                        for (size_t t = 0; t < m_full_j; ++t) {
                                            s += (bsc.w_full_sub[t] * inv_wf) *
                                                 bsc.u_full[t * rk_j + a] * bsc.u_full[t * rk_j + b];
                                        }
                                        Hf[a * rk_j + b] = s;
                                        Hf[b * rk_j + a] = s;
                                    }
                                }
                                symmetric_eigh(Hf, rk_j, bsc.eig_work, bsc.eig_vals, bsc.eig_vecs);
                                double emax_f = 0.0;
                                for (size_t k_i = 0; k_i < rk_j; ++k_i) {
                                    if (std::isfinite(bsc.eig_vals[k_i]) && bsc.eig_vals[k_i] > emax_f) emax_f = bsc.eig_vals[k_i];
                                }
                                if (emax_f > 0.0) {
                                    const double cut_f = 1e-12 * emax_f;
                                    const double* Vf = bsc.eig_vecs.data();
                                    double* Hf_inv = bsc.h_inv.data();
                                    for (size_t a = 0; a < rk_j; ++a) {
                                        for (size_t b = 0; b <= a; ++b) {
                                            double s = 0.0;
                                            for (size_t k_i = 0; k_i < rk_j; ++k_i) {
                                                if (bsc.eig_vals[k_i] > cut_f) {
                                                    s += (Vf[a * rk_j + k_i] * Vf[b * rk_j + k_i]) / bsc.eig_vals[k_i];
                                                }
                                            }
                                            Hf_inv[a * rk_j + b] = s;
                                            Hf_inv[b * rk_j + a] = s;
                                        }
                                    }
                                    size_t* cl_cnt = bsc.cl_counts.data();
                                    size_t* cl_off = bsc.cl_offsets.data();
                                    size_t* cl_rows = bsc.cl_rows.data();
                                    std::fill_n(cl_cnt, p_sample_cl, 0);
                                    for (size_t t = 0; t < m_full_j; ++t) {
                                        ++cl_cnt[static_cast<size_t>(sample_cl_ptr[bsc.idx_full[t]])];
                                    }
                                    cl_off[0] = 0;
                                    for (size_t p = 0; p < p_sample_cl; ++p) cl_off[p + 1] = cl_off[p] + cl_cnt[p];
                                    std::fill_n(cl_cnt, p_sample_cl, 0);
                                    for (size_t t = 0; t < m_full_j; ++t) {
                                        const size_t p = static_cast<size_t>(sample_cl_ptr[bsc.idx_full[t]]);
                                        cl_rows[cl_off[p] + cl_cnt[p]++] = t;
                                    }
                                    double* m_p = bsc.m_p.data();
                                    double* g_p = bsc.g_p.data();
                                    double num_cl = 0.0;
                                    double df_cl = 0.0;
                                    for (size_t p = 0; p < p_sample_cl; ++p) {
                                        const size_t r0 = cl_off[p];
                                        const size_t r1 = cl_off[p + 1];
                                        if (r0 == r1) continue;
                                        std::fill_n(m_p, rk_j * rk_j, 0.0);
                                        std::fill_n(g_p, rk_j, 0.0);
                                        for (size_t pos = r0; pos < r1; ++pos) {
                                            const size_t t = cl_rows[pos];
                                            const double wn_t = bsc.w_full_sub[t] * inv_wf;
                                            const double u_t = bsc.u_full_sub[t];
                                            const double* ut = bsc.u_full.data() + t * rk_j;
                                            for (size_t a = 0; a < rk_j; ++a) {
                                                g_p[a] += ut[a] * u_t;
                                                const double wua = wn_t * ut[a];
                                                for (size_t b = a; b < rk_j; ++b) m_p[a * rk_j + b] += wua * ut[b];
                                            }
                                        }
                                        for (size_t a = 0; a < rk_j; ++a) {
                                            for (size_t b = 0; b < a; ++b) m_p[a * rk_j + b] = m_p[b * rk_j + a];
                                        }
                                        symmetric_eigh(m_p, rk_j, bsc.eig_work, bsc.lam_p, bsc.q_p);
                                        double emax_p = 0.0;
                                        for (size_t k_i = 0; k_i < rk_j; ++k_i) {
                                            if (std::isfinite(bsc.lam_p[k_i]) && bsc.lam_p[k_i] > emax_p) emax_p = bsc.lam_p[k_i];
                                        }
                                        if (!(emax_p > cut_f)) continue;
                                        const double cut_p = 1e-12 * emax_p;
                                        size_t r_p = 0;
                                        double q_p_val = 0.0;
                                        const double* qp = bsc.q_p.data();
                                        for (size_t k_i = 0; k_i < rk_j; ++k_i) {
                                            if (!(bsc.lam_p[k_i] > cut_p)) continue;
                                            ++r_p;
                                            double dg = 0.0;
                                            for (size_t a = 0; a < rk_j; ++a) dg += qp[a * rk_j + k_i] * g_p[a];
                                            q_p_val += (dg * dg) / (bsc.lam_p[k_i] * w_max_f);
                                        }
                                        double tr_hm = 0.0;
                                        for (size_t a = 0; a < rk_j; ++a) {
                                            for (size_t b = 0; b < rk_j; ++b) tr_hm += Hf_inv[a * rk_j + b] * m_p[a * rk_j + b];
                                        }
                                        df_cl += std::max(static_cast<double>(r_p) - bb_ql_clamp(tr_hm, 0.0, static_cast<double>(r_p)), 0.0);
                                        num_cl += q_p_val;
                                    }
                                    if (df_cl > 1e-6 && std::isfinite(num_cl)) {
                                        if (out_j_csep_df_cl) out_j_csep_df_cl[gj] = df_cl;
                                        if (out_j_csep_s2_cl) out_j_csep_s2_cl[gj] = num_cl / df_cl;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return err_flag;
}

int splicing_ql_cm_null_moments_impl(
    const double* y_ptr,
    const double* n_cl_ptr,
    const int64_t* cl_offsets_ptr,
    const double* q_null_ptr,
    const double* phi_ptr,
    size_t n_cl,
    size_t e_rows,
    size_t m,
    size_t f0,
    int phi_2d,
    int max_iter,
    double tol,
    size_t n_threads,
    double* out_cl_v0_mean,
    double* out_cl_phi_num,
    double* out_cl_phi_den,
    uint8_t* out_cl_has_bd,
    uint8_t* out_cl_conv,
    double* out_cl_bin_floor,
    double* out_j_pi_null,
    double* out_j_sample_scores
) {
    if (!y_ptr || !n_cl_ptr || !cl_offsets_ptr) return -1;
    if (f0 > 0 && !q_null_ptr) return -1;
    if (m < 1 || f0 > m || max_iter < 1 || !std::isfinite(tol) || tol <= 0.0) return -2;
    if (phi_2d != 0 && phi_2d != 1) return -2;
    if (n_cl == 0) return (e_rows == 0 && cl_offsets_ptr[0] == 0) ? 0 : -2;
    if (cl_offsets_ptr[0] != 0) return -2;
    for (size_t c = 0; c < n_cl; ++c) {
        if (cl_offsets_ptr[c + 1] < cl_offsets_ptr[c] ||
            (cl_offsets_ptr[c + 1] - cl_offsets_ptr[c]) < 2) {
            return -2;
        }
    }
    if (static_cast<size_t>(cl_offsets_ptr[n_cl]) != e_rows) return -2;

    [[maybe_unused]] int eff_threads = 1;
#ifdef _OPENMP
    const int max_t = std::max(omp_get_max_threads(), 1);
    eff_threads = (n_threads > 0) ? static_cast<int>(std::min<size_t>(n_threads, static_cast<size_t>(max_t))) : max_t;
    if (eff_threads < 1) eff_threads = 1;
#else
    (void)n_threads;
#endif

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const size_t f_alloc = std::max<size_t>(f0, 1);
    const bool want_moments = (out_cl_phi_num != nullptr && out_cl_phi_den != nullptr);
    int err_flag = 0;

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads) if (n_cl >= 16 && eff_threads > 1)
#endif
    {
        bool sc_ok = false;
        std::unique_ptr<CmQlScratch> sc_ptr;
        try {
            sc_ptr = std::make_unique<CmQlScratch>(m, f_alloc, 1);
            sc_ok = true;
        } catch (...) {
#ifdef _OPENMP
            #pragma omp atomic write
#endif
            err_flag = -4;
        }

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 16)
#endif
        for (size_t c = 0; c < n_cl; ++c) {
            if (!sc_ok) continue;
            CmQlScratch& sc = *sc_ptr;
            const size_t row0 = static_cast<size_t>(cl_offsets_ptr[c]);
            const size_t row1 = static_cast<size_t>(cl_offsets_ptr[c + 1]);
            const size_t J = row1 - row0;
            const size_t Jm1 = J - 1;
            const size_t dim0 = Jm1 * f0;
            try {
                sc.ensure(J);
            } catch (...) {
                sc.cap_j = 0;
#ifdef _OPENMP
                #pragma omp atomic write
#endif
                err_flag = -4;
                continue;
            }

            if (out_cl_v0_mean) out_cl_v0_mean[c] = qnan;
            if (out_cl_has_bd) out_cl_has_bd[c] = 0;
            if (out_cl_conv) out_cl_conv[c] = 0;
            if (out_cl_bin_floor) out_cl_bin_floor[c] = 1.0;
            if (out_cl_phi_num) std::fill_n(out_cl_phi_num + c * m, m, 0.0);
            if (out_cl_phi_den) std::fill_n(out_cl_phi_den + c * m, m, 0.0);
            for (size_t j = 0; j < J; ++j) {
                const size_t gj = row0 + j;
                if (out_j_pi_null) std::fill_n(out_j_pi_null + gj * m, m, qnan);
                if (out_j_sample_scores) std::fill_n(out_j_sample_scores + gj * m, m, 0.0);
            }

            const double* y_cl = y_ptr + row0 * m;
            const double* n_cl = n_cl_ptr + c * m;
            const double* phi_row = (phi_ptr && phi_2d) ? (phi_ptr + c * m) : nullptr;
            const double phi_sc = (phi_ptr && !phi_2d) ? phi_ptr[c] : 0.0;

            bool ok_in = std::isfinite(phi_sc) && phi_sc >= 0.0;
            for (size_t i = 0; i < m && ok_in; ++i) {
                const double ni = n_cl[i];
                const double phii = phi_row ? phi_row[i] : phi_sc;
                if (!std::isfinite(ni) || !(ni > 0.0) || !std::isfinite(phii) || phii < 0.0) {
                    ok_in = false;
                    break;
                }
                sc.phi_eff[i] = bb_ql_eff_phi(ni, phii);
                for (size_t j = 0; j < J; ++j) {
                    const double yji = y_cl[j * m + i];
                    if (!std::isfinite(yji) || yji < 0.0) {
                        ok_in = false;
                        break;
                    }
                }
            }
            if (!ok_in) continue;

            size_t ref = 0;
            double best_sum = -1.0;
            for (size_t j = 0; j < J; ++j) {
                double sj = 0.0;
                for (size_t i = 0; i < m; ++i) sj += y_cl[j * m + i];
                if (sj > best_sum) {
                    best_sum = sj;
                    ref = j;
                }
            }
            size_t nr_pos = 0;
            for (size_t j = 0; j < J; ++j) {
                if (j != ref) sc.non_ref[nr_pos++] = j;
            }
            const size_t* non_ref = sc.non_ref.data();

            double dev_null = 0.0;
            bool conv_null = true;
            cm_fit_cluster_on_basis(
                y_cl, n_cl, sc.phi_eff.data(), (f0 > 0) ? q_null_ptr : nullptr,
                J, m, f0, ref, non_ref, nullptr, max_iter, tol, sc,
                sc.g_null.data(), sc.eta_null.data(), sc.pi_null.data(), sc.mu_null.data(),
                sc.dev_null_jm.data(), dev_null, conv_null
            );
            if (out_cl_conv) out_cl_conv[c] = conv_null ? 1 : 0;
            if (out_j_pi_null) {
                for (size_t j = 0; j < J; ++j) {
                    std::copy_n(sc.pi_null.data() + j * m, m, out_j_pi_null + (row0 + j) * m);
                }
            }

            uint8_t* bz_n = sc.bz_null.data();
            bool any_bd_null = false;
            double v0_acc = 0.0;
            for (size_t i = 0; i < m; ++i) {
                double max_en = sc.eta_null[0 * m + i];
                for (size_t j = 1; j < J; ++j) {
                    if (sc.eta_null[j * m + i] > max_en) max_en = sc.eta_null[j * m + i];
                }
                const double pe = sc.phi_eff[i];
                double sum_pi2 = 0.0;
                double sv0_all = 0.0;
                double sr0_all = 0.0;
                double sv0_act = 0.0;
                for (size_t j = 0; j < J; ++j) {
                    const double yji = y_cl[j * m + i];
                    const double pij = sc.pi_null[j * m + i];
                    const double muj = sc.mu_null[j * m + i];
                    const bool is_bn = (f0 > 0) && (yji <= 0.0) &&
                        ((muj < 1e-5) || (sc.eta_null[j * m + i] - max_en <= -16.0));
                    bz_n[j * m + i] = is_bn ? 1 : 0;
                    if (is_bn) any_bd_null = true;
                    const double inv_d = 1.0 / (1.0 + pe * muj);
                    const double vj = muj * inv_d;
                    const double rj = (yji - muj) * inv_d;
                    sc.v0_mat[j * m + i] = vj;
                    sc.r0_mat[j * m + i] = rj;
                    sc.v1_mat[j * m + i] = is_bn ? 0.0 : vj;
                    sv0_all += vj;
                    sr0_all += rj;
                    if (!is_bn) sv0_act += vj;
                    sum_pi2 += pij * pij;
                }
                sc.sum_v0[i] = sv0_all;
                sc.sum_r[i] = sr0_all;
                sc.sum_v1[i] = sv0_act;
                v0_acc += n_cl[i] * std::max(1.0 - sum_pi2, 0.0) / static_cast<double>(Jm1);
            }
            if (out_cl_v0_mean) out_cl_v0_mean[c] = v0_acc / static_cast<double>(m);
            if (out_cl_has_bd) out_cl_has_bd[c] = any_bd_null ? 1 : 0;

            if (out_cl_bin_floor) {
                // Exact sample-averaged multinomial-to-NB Pearson expectation per category df:
                // mean_i [ (1 / (act_i - 1)) * sum_{j active} (1 - pi_{0,ji}) / (1 + phi_eff_i * mu_{0,ji}) ]
                double bf_acc = 0.0;
                size_t bf_cnt = 0;
                for (size_t i = 0; i < m; ++i) {
                    const double pe = sc.phi_eff[i];
                    double num_i = 0.0;
                    size_t act_j = 0;
                    for (size_t j = 0; j < J; ++j) {
                        if (!bz_n[j * m + i]) {
                            const double pij = sc.pi_null[j * m + i];
                            const double muj = sc.mu_null[j * m + i];
                            num_i += std::max(1.0 - pij, 0.0) / (1.0 + pe * muj);
                            ++act_j;
                        }
                    }
                    if (act_j >= 2) {
                        bf_acc += num_i / static_cast<double>(act_j - 1);
                        ++bf_cnt;
                    }
                }
                out_cl_bin_floor[c] = (bf_cnt > 0)
                    ? bb_ql_clamp(bf_acc / static_cast<double>(bf_cnt), 1e-12, 1.0)
                    : 1.0;
            }

            if (out_j_sample_scores) {
                for (size_t j = 0; j < J; ++j) {
                    const size_t gj = row0 + j;
                    for (size_t i = 0; i < m; ++i) {
                        const double pij0 = sc.pi_null[j * m + i];
                        const double v0j = sc.v0_mat[j * m + i];
                        const double sv0 = sc.sum_v0[i];
                        const double om_p0 = std::max(1.0 - pij0, 0.0);
                        const double w0_ji = v0j * om_p0 * om_p0 + pij0 * pij0 * std::max(sv0 - v0j, 0.0);
                        if (!bz_n[j * m + i] && w0_ji > 1e-30) {
                            const double u0_ji = sc.r0_mat[j * m + i] - pij0 * sc.sum_r[i];
                            out_j_sample_scores[gj * m + i] = u0_ji / std::sqrt(w0_ji);
                        } else {
                            out_j_sample_scores[gj * m + i] = 0.0;
                        }
                    }
                }
            }

            if (want_moments) {
                if (f0 == 0) {
                    for (size_t i = 0; i < m; ++i) {
                        if (!(n_cl[i] > 1.0)) continue;
                        bool all_int = true;
                        for (size_t j = 0; j < J; ++j) {
                            if (!(sc.mu_null[j * m + i] > 1e-6)) {
                                all_int = false;
                                break;
                            }
                        }
                        if (!all_int) continue;
                        double chi2_i = 0.0;
                        double sum_pi2 = 0.0;
                        for (size_t j = 0; j < J; ++j) {
                            const double diff = y_cl[j * m + i] - sc.mu_null[j * m + i];
                            chi2_i += (diff * diff) / sc.mu_null[j * m + i];
                            const double pij = sc.pi_null[j * m + i];
                            sum_pi2 += pij * pij;
                        }
                        out_cl_phi_num[c * m + i] = chi2_i - static_cast<double>(Jm1);
                        out_cl_phi_den[c * m + i] = (n_cl[i] - 1.0) * std::max(1.0 - sum_pi2, 0.0);
                    }
                } else {
                    double* H = sc.h_mat.data();
                    double* w_blk = sc.w_blk.data();
                    std::fill_n(H, dim0 * dim0, 0.0);
                    for (size_t i = 0; i < m; ++i) {
                        const double svi = sc.sum_v1[i];
                        if (!(svi > 0.0)) continue;
                        const double* qi = q_null_ptr + i * f0;
                        for (size_t a = 0; a < Jm1; ++a) {
                            const size_t ja = non_ref[a];
                            const double pia = bz_n[ja * m + i] ? 0.0 : sc.pi_null[ja * m + i];
                            const double va = sc.v1_mat[ja * m + i];
                            for (size_t b = a; b < Jm1; ++b) {
                                const size_t jb = non_ref[b];
                                const double pib = bz_n[jb * m + i] ? 0.0 : sc.pi_null[jb * m + i];
                                const double vb = sc.v1_mat[jb * m + i];
                                double wab = -pia * vb - va * pib + svi * pia * pib;
                                if (a == b) wab += va;
                                w_blk[a * Jm1 + b] = wab;
                            }
                        }
                        for (size_t a = 0; a < Jm1; ++a) {
                            for (size_t b = a; b < Jm1; ++b) {
                                const double wab = w_blk[a * Jm1 + b];
                                for (size_t p = 0; p < f0; ++p) {
                                    const double wqp = wab * qi[p];
                                    const size_t row = a * f0 + p;
                                    const size_t q_start = (a == b) ? p : 0;
                                    for (size_t q = q_start; q < f0; ++q) {
                                        H[row * dim0 + (b * f0 + q)] += wqp * qi[q];
                                    }
                                }
                            }
                        }
                    }
                    double max_diag_h = 0.0;
                    for (size_t r = 0; r < dim0; ++r) {
                        if (std::isfinite(H[r * dim0 + r]) && H[r * dim0 + r] > max_diag_h) {
                            max_diag_h = H[r * dim0 + r];
                        }
                        for (size_t col = 0; col < r; ++col) H[r * dim0 + col] = H[col * dim0 + r];
                    }

                    bool chol_fast_ok = (max_diag_h > 0.0);
                    const double chol_pivot_cut = 1e-6 * max_diag_h;
                    double* L = sc.chol_l.data();
                    if (chol_fast_ok) {
                        for (size_t r = 0; r < dim0; ++r) {
                            for (size_t col = 0; col <= r; ++col) {
                                double s = H[r * dim0 + col];
                                for (size_t k_i = 0; k_i < col; ++k_i) s -= L[r * dim0 + k_i] * L[col * dim0 + k_i];
                                if (r == col) {
                                    if (!std::isfinite(s) || !(s > chol_pivot_cut)) {
                                        chol_fast_ok = false;
                                        break;
                                    }
                                    L[r * dim0 + col] = std::sqrt(s);
                                } else {
                                    L[r * dim0 + col] = s / L[col * dim0 + col];
                                }
                            }
                            if (!chol_fast_ok) break;
                        }
                    }

                    bool has_h_inv = false;
                    if (chol_fast_ok) {
                        double* Linv = sc.eig_work.data();
                        double* H_inv = sc.h_inv.data();
                        for (size_t r = 0; r < dim0; ++r) {
                            Linv[r * dim0 + r] = 1.0 / L[r * dim0 + r];
                            for (size_t col = r + 1; col < dim0; ++col) Linv[r * dim0 + col] = 0.0;
                            for (size_t col = 0; col < r; ++col) {
                                double s = 0.0;
                                for (size_t k_i = col; k_i < r; ++k_i) s -= L[r * dim0 + k_i] * Linv[k_i * dim0 + col];
                                Linv[r * dim0 + col] = s / L[r * dim0 + r];
                            }
                        }
                        for (size_t r = 0; r < dim0; ++r) {
                            for (size_t col = 0; col <= r; ++col) {
                                double s = 0.0;
                                for (size_t k_i = r; k_i < dim0; ++k_i) s += Linv[k_i * dim0 + r] * Linv[k_i * dim0 + col];
                                H_inv[r * dim0 + col] = s;
                                H_inv[col * dim0 + r] = s;
                            }
                        }
                        has_h_inv = true;
                    } else if (max_diag_h > 0.0) {
                        symmetric_eigh(H, dim0, sc.eig_work, sc.eig_vals, sc.eig_vecs);
                        double emax_h = 0.0;
                        for (size_t k_i = 0; k_i < dim0; ++k_i) {
                            if (std::isfinite(sc.eig_vals[k_i]) && sc.eig_vals[k_i] > emax_h) emax_h = sc.eig_vals[k_i];
                        }
                        const double cut_h = 1e-10 * emax_h;
                        if (emax_h > 0.0) {
                            double* H_inv = sc.h_inv.data();
                            const double* Vh = sc.eig_vecs.data();
                            for (size_t r = 0; r < dim0; ++r) {
                                for (size_t col = 0; col <= r; ++col) {
                                    double s = 0.0;
                                    for (size_t k_i = 0; k_i < dim0; ++k_i) {
                                        if (sc.eig_vals[k_i] > cut_h) {
                                            s += (Vh[r * dim0 + k_i] * Vh[col * dim0 + k_i]) / sc.eig_vals[k_i];
                                        }
                                    }
                                    H_inv[r * dim0 + col] = s;
                                    H_inv[col * dim0 + r] = s;
                                }
                            }
                            has_h_inv = true;
                        }
                    }

                    if (has_h_inv) {
                        double* H_inv = sc.h_inv.data();
                        for (size_t i = 0; i < m; ++i) {
                            if (!(n_cl[i] > 1.0)) continue;
                            bool all_int = true;
                            for (size_t j = 0; j < J; ++j) {
                                if (bz_n[j * m + i] || !(sc.mu_null[j * m + i] > 1e-6)) {
                                    all_int = false;
                                    break;
                                }
                            }
                            if (!all_int) continue;
                            const double svi = sc.sum_v1[i];
                            const double* qi = q_null_ptr + i * f0;
                            double tr_hw = 0.0;
                            for (size_t a = 0; a < Jm1; ++a) {
                                const size_t ja = non_ref[a];
                                const double pia = sc.pi_null[ja * m + i];
                                const double va = sc.v1_mat[ja * m + i];
                                for (size_t b = a; b < Jm1; ++b) {
                                    const size_t jb = non_ref[b];
                                    const double pib = sc.pi_null[jb * m + i];
                                    const double vb = sc.v1_mat[jb * m + i];
                                    double wab = -pia * vb - va * pib + svi * pia * pib;
                                    if (a == b) wab += va;
                                    double qhq = 0.0;
                                    for (size_t p = 0; p < f0; ++p) {
                                        const double qp = qi[p];
                                        const double* hrow = H_inv + (a * f0 + p) * dim0 + b * f0;
                                        for (size_t q = 0; q < f0; ++q) qhq += qp * hrow[q] * qi[q];
                                    }
                                    tr_hw += ((a == b) ? 1.0 : 2.0) * wab * qhq;
                                }
                            }
                            const double h_ci = bb_ql_clamp(tr_hw / static_cast<double>(Jm1), 0.0, 0.999);
                            if (h_ci >= 0.99 - 1e-12) continue;
                            const double omh = 1.0 - h_ci;
                            double chi2_i = 0.0;
                            double sum_pi2 = 0.0;
                            for (size_t j = 0; j < J; ++j) {
                                const double diff = y_cl[j * m + i] - sc.mu_null[j * m + i];
                                chi2_i += (diff * diff) / sc.mu_null[j * m + i];
                                const double pij = sc.pi_null[j * m + i];
                                sum_pi2 += pij * pij;
                            }
                            out_cl_phi_num[c * m + i] = chi2_i - omh * static_cast<double>(Jm1);
                            out_cl_phi_den[c * m + i] = omh * (n_cl[i] - 1.0) * std::max(1.0 - sum_pi2, 0.0);
                        }
                    }
                }
            }
        }
    }
    return err_flag;
}

}  // namespace

extern "C" {

int quickmaffs_splicing_ql_cm_f64(
    const double* y_ptr,
    const double* n_cl_ptr,
    const int64_t* cl_offsets_ptr,
    const double* q_full_ptr,
    const double* q_null_ptr,
    const double* phi_ptr,
    const int32_t* sample_cl_ptr,
    size_t n_cl,
    size_t e_rows,
    size_t m,
    size_t f,
    size_t p_sample_cl,
    int phi_2d,
    int max_iter,
    double tol,
    int compute_hc2,
    size_t n_threads,
    double* out_cl_dev_null,
    double* out_cl_dev_full,
    double* out_cl_df_resid,
    double* out_cl_v0_mean,
    double* out_cl_phi_num,
    double* out_cl_phi_den,
    uint8_t* out_cl_has_bd,
    uint8_t* out_cl_conv,
    double* out_j_dd_add,
    double* out_j_delta_canon,
    double* out_j_w_null,
    double* out_j_bin_floor,
    double* out_j_r_hc2,
    double* out_j_df_hc2,
    double* out_j_v_model,
    double* out_j_cl_scores,
    uint8_t* out_j_cl_rep,
    double* out_j_csep_s2_cl,
    double* out_j_csep_df_cl,
    uint8_t* out_j_is_csep,
    uint8_t* out_j_has_bd,
    double* out_j_pi_full,
    double* out_j_gamma_full
) {
    return splicing_ql_cm_impl(
        y_ptr, n_cl_ptr, cl_offsets_ptr, q_full_ptr, q_null_ptr, phi_ptr,
        sample_cl_ptr, nullptr, nullptr, n_cl, e_rows, m, f, p_sample_cl, phi_2d,
        max_iter, tol, compute_hc2, 0, n_threads,
        out_cl_dev_null, out_cl_dev_full, out_cl_df_resid, out_cl_v0_mean,
        out_cl_phi_num, out_cl_phi_den, out_cl_has_bd, out_cl_conv,
        out_j_dd_add, out_j_delta_canon, out_j_w_null, out_j_bin_floor,
        out_j_r_hc2, out_j_df_hc2, out_j_v_model, out_j_cl_scores, out_j_cl_rep,
        out_j_csep_s2_cl, out_j_csep_df_cl, out_j_is_csep, out_j_has_bd,
        out_j_pi_full, out_j_gamma_full,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr
    );
}

int quickmaffs_splicing_ql_cm_v3_f64(
    const double* y_ptr,
    const double* n_cl_ptr,
    const int64_t* cl_offsets_ptr,
    const double* q_full_ptr,
    const double* q_null_ptr,
    const double* phi_ptr,
    const int32_t* sample_cl_ptr,
    const int8_t* arm_flag_ptr,
    const double* sample_var_scale_ptr,
    size_t n_cl,
    size_t e_rows,
    size_t m,
    size_t f,
    size_t p_sample_cl,
    int phi_2d,
    int max_iter,
    double tol,
    int compute_hc2,
    int use_cluster_pooled_hc2,
    size_t n_threads,
    double* out_cl_dev_null,
    double* out_cl_dev_full,
    double* out_cl_df_resid,
    double* out_cl_v0_mean,
    double* out_cl_phi_num,
    double* out_cl_phi_den,
    uint8_t* out_cl_has_bd,
    uint8_t* out_cl_conv,
    double* out_j_dd_add,
    double* out_j_delta_canon,
    double* out_j_w_null,
    double* out_j_bin_floor,
    double* out_j_r_hc2,
    double* out_j_df_hc2,
    double* out_j_v_model,
    double* out_j_cl_scores,
    uint8_t* out_j_cl_rep,
    double* out_j_csep_s2_cl,
    double* out_j_csep_df_cl,
    uint8_t* out_j_is_csep,
    uint8_t* out_j_has_bd,
    double* out_j_pi_full,
    double* out_j_gamma_full,
    double* out_j_s2_act,
    double* out_j_df_act,
    double* out_j_e0_null,
    double* out_j_e1_null,
    double* out_j_e_eff_bart,
    double* out_j_sample_scores
) {
    return splicing_ql_cm_impl(
        y_ptr, n_cl_ptr, cl_offsets_ptr, q_full_ptr, q_null_ptr, phi_ptr,
        sample_cl_ptr, arm_flag_ptr, sample_var_scale_ptr, n_cl, e_rows, m, f, p_sample_cl, phi_2d,
        max_iter, tol, compute_hc2, use_cluster_pooled_hc2, n_threads,
        out_cl_dev_null, out_cl_dev_full, out_cl_df_resid, out_cl_v0_mean,
        out_cl_phi_num, out_cl_phi_den, out_cl_has_bd, out_cl_conv,
        out_j_dd_add, out_j_delta_canon, out_j_w_null, out_j_bin_floor,
        out_j_r_hc2, out_j_df_hc2, out_j_v_model, out_j_cl_scores, out_j_cl_rep,
        out_j_csep_s2_cl, out_j_csep_df_cl, out_j_is_csep, out_j_has_bd,
        out_j_pi_full, out_j_gamma_full,
        out_j_s2_act, out_j_df_act, out_j_e0_null, out_j_e1_null,
        out_j_e_eff_bart, out_j_sample_scores
    );
}

int quickmaffs_bb_cond_tail_f64(
    const int64_t* s1_ptr,
    const int64_t* s_tot_ptr,
    const double* q0_ptr,
    const double* tau_ptr,
    size_t n_events,
    size_t n_threads,
    double* out_p_bb_cond
) {
    if (!s1_ptr || !s_tot_ptr || !q0_ptr || !tau_ptr || !out_p_bb_cond) return -1;
    if (n_events == 0) return 0;

    [[maybe_unused]] int eff_threads = 1;
#ifdef _OPENMP
    const int max_t = std::max(omp_get_max_threads(), 1);
    eff_threads = (n_threads > 0) ? static_cast<int>(std::min<size_t>(n_threads, static_cast<size_t>(max_t))) : max_t;
    if (eff_threads < 1) eff_threads = 1;
#else
    (void)n_threads;
#endif

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 64) num_threads(eff_threads) if (n_events >= 256 && eff_threads > 1)
#endif
    for (size_t i = 0; i < n_events; ++i) {
        out_p_bb_cond[i] = bb_cond_tail_scalar(s1_ptr[i], s_tot_ptr[i], q0_ptr[i], tau_ptr[i]);
    }
    return 0;
}

int quickmaffs_bb_cond_tail_hypergeom_f64(
    const int64_t* s1_ptr,
    const int64_t* s_tot_ptr,
    const int64_t* n1_ptr,
    const int64_t* n0_ptr,
    const double* q0_ptr,
    const double* tau_ptr,
    size_t n_events,
    size_t n_threads,
    double* out_p_bb_cond
) {
    if (!s1_ptr || !s_tot_ptr || !n1_ptr || !n0_ptr || !q0_ptr || !tau_ptr || !out_p_bb_cond) return -1;
    if (n_events == 0) return 0;

    [[maybe_unused]] int eff_threads = 1;
#ifdef _OPENMP
    const int max_t = std::max(omp_get_max_threads(), 1);
    eff_threads = (n_threads > 0) ? static_cast<int>(std::min<size_t>(n_threads, static_cast<size_t>(max_t))) : max_t;
    if (eff_threads < 1) eff_threads = 1;
#else
    (void)n_threads;
#endif

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 64) num_threads(eff_threads) if (n_events >= 256 && eff_threads > 1)
#endif
    for (size_t i = 0; i < n_events; ++i) {
        out_p_bb_cond[i] = bb_cond_tail_scalar(
            s1_ptr[i], s_tot_ptr[i], q0_ptr[i], tau_ptr[i], n1_ptr[i], n0_ptr[i]
        );
    }
    return 0;
}

int quickmaffs_splicing_ql_cm_null_moments_f64(
    const double* y_ptr,
    const double* n_cl_ptr,
    const int64_t* cl_offsets_ptr,
    const double* q_null_ptr,
    const double* phi_ptr,
    size_t n_cl,
    size_t e_rows,
    size_t m,
    size_t f0,
    int phi_2d,
    int max_iter,
    double tol,
    size_t n_threads,
    double* out_cl_v0_mean,
    double* out_cl_phi_num,
    double* out_cl_phi_den,
    uint8_t* out_cl_has_bd,
    uint8_t* out_cl_conv,
    double* out_cl_bin_floor,
    double* out_j_pi_null,
    double* out_j_sample_scores
) {
    return splicing_ql_cm_null_moments_impl(
        y_ptr, n_cl_ptr, cl_offsets_ptr, q_null_ptr, phi_ptr,
        n_cl, e_rows, m, f0, phi_2d, max_iter, tol, n_threads,
        out_cl_v0_mean, out_cl_phi_num, out_cl_phi_den,
        out_cl_has_bd, out_cl_conv, out_cl_bin_floor,
        out_j_pi_null, out_j_sample_scores
    );
}

int quickmaffs_bb_profile_lrt_f64(
    const double* k_ptr,
    const double* n_ptr,
    const double* q_full_ptr,
    const double* q_null_ptr,
    const double* rho_ptr,
    const uint8_t* bmask_null_ptr,
    const uint8_t* bmask_full_ptr,
    size_t e_count,
    size_t m,
    size_t f,
    int rho_2d,
    int max_iter,
    double tol,
    size_t n_threads,
    double* out_ll_null,
    double* out_ll_full,
    double* out_lrt,
    double* out_pi_null,
    double* out_pi_full,
    uint8_t* out_conv
) {
    if (!k_ptr || !n_ptr || !q_full_ptr || !rho_ptr || !out_ll_null || !out_ll_full || !out_lrt) {
        return -1;
    }
    if (f > 1 && !q_null_ptr) return -1;
    if (m < 1 || f < 1 || f > m || max_iter < 1 || !std::isfinite(tol) || tol <= 0.0) return -2;
    if (rho_2d != 0 && rho_2d != 1) return -2;
    if (e_count == 0) return 0;

    [[maybe_unused]] int eff_threads = 1;
#ifdef _OPENMP
    const int max_t = std::max(omp_get_max_threads(), 1);
    eff_threads = (n_threads > 0) ? static_cast<int>(std::min<size_t>(n_threads, static_cast<size_t>(max_t))) : max_t;
    if (eff_threads < 1) eff_threads = 1;
#else
    (void)n_threads;
#endif

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    int err_flag = 0;

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads) if (e_count >= 32 && eff_threads > 1)
#endif
    {
        bool sc_ok = false;
        std::unique_ptr<BbQlScratch> sc_ptr;
        std::vector<double> gamma_warm_buf;
        try {
            sc_ptr = std::make_unique<BbQlScratch>(m, f, 1);
            gamma_warm_buf.resize(f);
            sc_ok = true;
        } catch (...) {
#ifdef _OPENMP
            #pragma omp atomic write
#endif
            err_flag = -4;
        }

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 32)
#endif
        for (size_t e = 0; e < e_count; ++e) {
            if (!sc_ok) continue;
            BbQlScratch& sc = *sc_ptr;
            const double* k_row = k_ptr + e * m;
            const double* n_row = n_ptr + e * m;
            const double* rho_row = rho_2d ? (rho_ptr + e * m) : nullptr;
            const double rho_sc = rho_2d ? 0.0 : rho_ptr[e];
            const uint8_t* bn_row = bmask_null_ptr ? (bmask_null_ptr + e * m) : nullptr;
            const uint8_t* bf_row = bmask_full_ptr ? (bmask_full_ptr + e * m) : nullptr;

            out_ll_null[e] = qnan;
            out_ll_full[e] = qnan;
            out_lrt[e] = qnan;
            if (out_conv) out_conv[e] = 0;
            if (out_pi_null) std::fill_n(out_pi_null + e * m, m, qnan);
            if (out_pi_full) std::fill_n(out_pi_full + e * m, m, qnan);

            bool ok_in = true;
            if (!rho_2d && (!std::isfinite(rho_sc) || rho_sc < 0.0 || rho_sc >= 1.0)) ok_in = false;
            for (size_t i = 0; i < m && ok_in; ++i) {
                const double ri = rho_2d ? rho_row[i] : rho_sc;
                if (!std::isfinite(k_row[i]) || !std::isfinite(n_row[i]) || !(n_row[i] > 0.0) ||
                    k_row[i] < 0.0 || k_row[i] > n_row[i] || !std::isfinite(ri) || ri < 0.0 || ri >= 1.0) {
                    ok_in = false;
                }
            }
            if (!ok_in) continue;

            // 1. Null fit on interior null support A_int^(0)
            size_t m_null = 0;
            for (size_t i = 0; i < m; ++i) {
                const bool is_bn = (bn_row != nullptr && bn_row[i] != 0) && (f > 1);
                if (!is_bn) sc.idx_null[m_null++] = i;
                sc.eta_null[i] = (k_row[i] <= 0.0) ? -500.0 : 500.0;
            }
            double ll_null = 0.0;
            bool conv_null = true;
            if (m_null > 0) {
                size_t rk_null = 0;
                bool dummy_id = false;
                if (f > 1) {
                    bb_ql_extract_sub_basis(
                        q_null_ptr, m, f - 1, sc.idx_null.data(), m_null, false,
                        sc, sc.u_null.data(), rk_null, nullptr, dummy_id
                    );
                }
                for (size_t t = 0; t < m_null; ++t) {
                    const size_t i = sc.idx_null[t];
                    sc.k_sub[t] = k_row[i];
                    sc.n_sub[t] = n_row[i];
                    sc.phi_sub[t] = rho_2d ? rho_row[i] : rho_sc;
                }
                bb_profile_fit_on_basis(
                    sc.k_sub.data(), sc.n_sub.data(), sc.phi_sub.data(),
                    sc.u_null.data(), m_null, rk_null, nullptr, max_iter, tol, sc,
                    sc.gamma_cur.data(), sc.eta_sub.data(), ll_null, conv_null
                );
                for (size_t t = 0; t < m_null; ++t) sc.eta_null[sc.idx_null[t]] = sc.eta_sub[t];
            }
            if (out_pi_null) {
                for (size_t i = 0; i < m; ++i) {
                    const bool is_bn = (bn_row != nullptr && bn_row[i] != 0) && (f > 1);
                    if (is_bn) {
                        out_pi_null[e * m + i] = (k_row[i] <= 0.0) ? 0.0 : 1.0;
                    } else {
                        double p0 = 0.5, q0 = 0.5;
                        bb_ql_expit_pair(sc.eta_null[i], p0, q0);
                        out_pi_null[e * m + i] = p0;
                    }
                }
            }

            // 2. Full fit on interior full support A_int^(1), warm-started from null fit
            size_t m_full = 0;
            for (size_t i = 0; i < m; ++i) {
                const bool is_bf = (bf_row != nullptr && bf_row[i] != 0);
                if (!is_bf) sc.idx_full[m_full++] = i;
                sc.eta_full[i] = (k_row[i] <= 0.0) ? -500.0 : 500.0;
            }
            double ll_full = 0.0;
            bool conv_full = true;
            if (m_full > 0) {
                size_t rk_full = 0;
                bool dummy_id = false;
                bb_ql_extract_sub_basis(
                    q_full_ptr, m, f, sc.idx_full.data(), m_full, false,
                    sc, sc.u_full.data(), rk_full, nullptr, dummy_id
                );
                for (size_t t = 0; t < m_full; ++t) {
                    const size_t i = sc.idx_full[t];
                    sc.k_sub[t] = k_row[i];
                    sc.n_sub[t] = n_row[i];
                    sc.phi_sub[t] = rho_2d ? rho_row[i] : rho_sc;
                }
                std::fill_n(gamma_warm_buf.data(), rk_full, 0.0);
                for (size_t t = 0; t < m_full; ++t) {
                    const double en = sc.eta_null[sc.idx_full[t]];
                    const double* ut = sc.u_full.data() + t * rk_full;
                    for (size_t j = 0; j < rk_full; ++j) gamma_warm_buf[j] += ut[j] * en;
                }
                bb_profile_fit_on_basis(
                    sc.k_sub.data(), sc.n_sub.data(), sc.phi_sub.data(),
                    sc.u_full.data(), m_full, rk_full, gamma_warm_buf.data(), max_iter, tol, sc,
                    sc.gamma_cur.data(), sc.eta_sub.data(), ll_full, conv_full
                );
                for (size_t t = 0; t < m_full; ++t) sc.eta_full[sc.idx_full[t]] = sc.eta_sub[t];
            }
            if (out_pi_full) {
                for (size_t i = 0; i < m; ++i) {
                    const bool is_bf = (bf_row != nullptr && bf_row[i] != 0);
                    if (is_bf) {
                        out_pi_full[e * m + i] = (k_row[i] <= 0.0) ? 0.0 : 1.0;
                    } else {
                        double p1 = 0.5, q1 = 0.5;
                        bb_ql_expit_pair(sc.eta_full[i], p1, q1);
                        out_pi_full[e * m + i] = p1;
                    }
                }
            }
            if (std::isfinite(ll_full) && std::isfinite(ll_null) && ll_full < ll_null) {
                ll_full = ll_null;
            }
            out_ll_null[e] = ll_null;
            out_ll_full[e] = ll_full;
            out_lrt[e] = (std::isfinite(ll_full) && std::isfinite(ll_null)) ? std::max(2.0 * (ll_full - ll_null), 0.0) : qnan;
            if (out_conv) out_conv[e] = (conv_null && conv_full) ? 1 : 0;
        }
    }
    return err_flag;
}

int quickmaffs_splicing_isa_level() {
    return splicing_detect_runtime_isa();
}

int quickmaffs_grenander_lcm_f64(
    const double* p_bin,
    size_t n,
    double* out_y0,
    size_t* out_n_seg,
    double* out_dx,
    double* out_dy,
    double* out_slopes
) {
    if (!p_bin || !out_y0 || !out_n_seg || !out_dx || !out_dy || !out_slopes) return -1;
    if (n == 0) {
        *out_y0 = 0.0;
        *out_n_seg = 0;
        return 0;
    }
    try {
        std::vector<double> ps(n);
        for (size_t i = 0; i < n; ++i) {
            const double v = p_bin[i];
            if (!std::isfinite(v)) return -1;
            ps[i] = v;
        }
        std::sort(ps.begin(), ps.end());

        std::vector<double> u_vals;
        std::vector<double> u_cnts;
        u_vals.reserve(n);
        u_cnts.reserve(n);
        for (size_t i = 0; i < n; ) {
            const double v = ps[i];
            size_t j = i + 1;
            while (j < n && ps[j] == v) ++j;
            u_vals.push_back(v);
            u_cnts.push_back(static_cast<double>(j - i));
            i = j;
        }

        double c0 = 0.0;
        size_t start_idx = 0;
        if (u_vals[0] == 0.0) {
            c0 = u_cnts[0];
            start_idx = 1;
        }
        const double inv_n = 1.0 / static_cast<double>(n);
        *out_y0 = c0 * inv_n;

        if (start_idx >= u_vals.size()) {
            *out_n_seg = 1;
            out_dx[0] = 1.0;
            out_dy[0] = 0.0;
            out_slopes[0] = 0.0;
            return 0;
        }

        std::vector<double> hx;
        std::vector<double> hy;
        hx.reserve(u_vals.size() - start_idx + 2);
        hy.reserve(u_vals.size() - start_idx + 2);
        hx.push_back(0.0);
        hy.push_back(c0);

        double cum = c0;
        auto push_point = [&](double xi, double yi) {
            while (hx.size() >= 2) {
                const size_t sz = hx.size();
                const double dx1 = hx[sz - 1] - hx[sz - 2];
                const double dy1 = hy[sz - 1] - hy[sz - 2];
                const double dx2 = xi - hx[sz - 1];
                const double dy2 = yi - hy[sz - 1];
                if (dy2 * dx1 >= dy1 * dx2) {
                    hx.pop_back();
                    hy.pop_back();
                } else {
                    break;
                }
            }
            hx.push_back(xi);
            hy.push_back(yi);
        };

        for (size_t i = start_idx; i < u_vals.size(); ++i) {
            cum += u_cnts[i];
            push_point(u_vals[i], cum);
        }
        if (u_vals.back() < 1.0) {
            push_point(1.0, static_cast<double>(n));
        }

        const size_t n_seg = hx.size() - 1;
        *out_n_seg = n_seg;
        for (size_t i = 0; i < n_seg; ++i) {
            const double dx_i = hx[i + 1] - hx[i];
            const double dy_i = (hy[i + 1] * inv_n) - (hy[i] * inv_n);
            out_dx[i] = dx_i;
            out_dy[i] = dy_i;
            out_slopes[i] = dy_i / dx_i;
        }
        return 0;
    } catch (...) {
        return -3;
    }
}

}  // extern "C"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#elif defined(__clang__)
#pragma float_control(pop)
#endif
