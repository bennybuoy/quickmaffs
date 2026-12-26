// Zero-dependency C++17 OpenMP native linear algebra kernels for quickmaffs:
//   - quickmaffs_huber_nnls_batch_f64: Multi-threaded column-equilibrated Lawson-Hanson NNLS
//     with scale-invariant high-breakdown Huber IRLS robustification.
//
// Build:
//   g++ -O3 -march=native -fopenmp -shared -fPIC -std=c++17 -Wall -Wextra -Werror native/quickmaffs_linalg.cpp -o native/libquickmaffs_linalg.so.tmp && mv -f native/libquickmaffs_linalg.so.tmp native/libquickmaffs_linalg.so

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

namespace {

inline double fast_median(std::vector<double>& v) {
    const size_t n = v.size();
    if (n == 0) return 0.0;
    const size_t mid = n / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    const double hi = v[mid];
    if ((n & 1u) == 1u) return hi;
    const double lo = *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (lo + hi);
}

// High-breakdown scale reference for target vector b (unaffected by <=25% extreme outliers
// and strictly homogeneous of degree 1 under arbitrary rescaling b -> alpha * b).
inline double robust_target_scale(const double* b_col, size_t M, std::vector<double>& buf) {
    buf.resize(M);
    for (size_t m = 0; m < M; ++m) {
        buf[m] = std::abs(b_col[m]);
    }
    double s_ref = fast_median(buf);
    if (s_ref > 0.0) return s_ref;

    if (M >= 4) {
        const size_t q75 = (3 * (M - 1)) / 4;
        std::nth_element(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(q75), buf.end());
        s_ref = buf[q75];
        if (s_ref > 0.0) return s_ref;
    }

    size_t cnt_pos = 0;
    for (size_t m = 0; m < M; ++m) {
        const double ab = std::abs(b_col[m]);
        if (ab > 0.0) buf[cnt_pos++] = ab;
    }
    if (cnt_pos == 0) return 0.0;
    const size_t lo_med = (cnt_pos - 1) / 2;
    std::nth_element(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(lo_med), buf.begin() + static_cast<std::ptrdiff_t>(cnt_pos));
    return buf[lo_med];
}

struct NnlsScratch {
    std::vector<uint8_t> in_P, skip_Z;
    std::vector<size_t> p_idx;
    std::vector<double> s_sub, q, r, residual, weighted_b, candidate;

    NnlsScratch(size_t K, size_t M)
        : in_P(K), skip_Z(K), p_idx(K), s_sub(K), r(K*K),
          residual(M), weighted_b(M), candidate(M) {}
};

// Thin QR with reorthogonalization on the weighted active columns. Working
// on A directly avoids squaring the condition number of near-collinear columns.
bool solve_active_qr(size_t M, size_t p, const double* At, const double* sqrt_w,
                     NnlsScratch& sc) {
    if (p > M) return false;
    sc.q.resize(p*M);
    for (size_t j = 0; j < p; ++j) {
        double* v = sc.q.data() + j*M;
        const double* column = At + sc.p_idx[j]*M;
        for (size_t i = 0; i < M; ++i) v[i] = column[i] * (sqrt_w ? sqrt_w[i] : 1.0);
        const double norm = std::sqrt(std::inner_product(v, v+M, v, 0.0));
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t k = 0; k < j; ++k) {
                const double* q = sc.q.data() + k*M;
                const double proj = std::inner_product(q, q+M, v, 0.0);
                sc.r[k*p+j] = pass == 0 ? proj : sc.r[k*p+j] + proj;
                for (size_t i = 0; i < M; ++i) v[i] -= proj*q[i];
            }
        }
        const double diag = std::sqrt(std::inner_product(v, v+M, v, 0.0));
        if (!(diag > std::numeric_limits<double>::epsilon()*std::max(M,p)*norm)) return false;
        sc.r[j*p+j] = diag;
        for (size_t i = 0; i < M; ++i) v[i] /= diag;
        sc.s_sub[j] = std::inner_product(v, v+M, sc.weighted_b.begin(), 0.0);
    }
    for (size_t j = p; j-- > 0;) {
        for (size_t k = j+1; k < p; ++k) sc.s_sub[j] -= sc.r[j*p+k]*sc.s_sub[k];
        sc.s_sub[j] /= sc.r[j*p+j];
    }
    return true;
}

void lawson_hanson_nnls(size_t K, size_t M, const double* At, const double* b,
                       const double* sqrt_w, double norm_wb, double* x, NnlsScratch& sc) {
    for (size_t k = 0; k < K; ++k) {
        x[k] = 0.0;
        sc.in_P[k] = 0;
        sc.skip_Z[k] = 0;
    }

    for (size_t i = 0; i < M; ++i) sc.weighted_b[i] = b[i] * (sqrt_w ? sqrt_w[i] : 1.0);
    // Columns have unit norm and Huber weights are at most one.
    const double tol_dual = 8 * std::numeric_limits<double>::epsilon() * norm_wb;
    const size_t max_outer = std::max<size_t>(10 * K, 100);
    const size_t max_inner = std::max<size_t>(10 * K, 100);

    for (size_t outer = 0; outer < max_outer; ++outer) {
        std::copy_n(b, M, sc.residual.begin());
        for (size_t k = 0; k < K; ++k) {
            if (x[k] == 0) continue;
            for (size_t i = 0; i < M; ++i) sc.residual[i] -= At[k*M+i]*x[k];
        }
        if (sqrt_w) {
            for (size_t i = 0; i < M; ++i) sc.residual[i] *= sqrt_w[i];
        }
        size_t active = 0;
        for (size_t j = 0; j < K; ++j)
            if (sc.in_P[j]) sc.p_idx[active++] = j;
        if (active == K || !solve_active_qr(M, active, At, sqrt_w, sc)) break;

        size_t best_t = K;
        double best_w = 0;
        for (size_t j = 0; j < K; ++j) {
            if (sc.in_P[j] || sc.skip_Z[j]) continue;
            // Only the component orthogonal to the active space can improve
            // the fit. Scale its dual tolerance by that component's norm.
            auto& v = sc.candidate;
            for (size_t i = 0; i < M; ++i) v[i] = At[j*M+i] * (sqrt_w ? sqrt_w[i] : 1.0);
            for (size_t k = 0; k < active; ++k) {
                const double* q = sc.q.data() + k*M;
                const double proj = std::inner_product(q, q+M, v.begin(), 0.0);
                for (size_t i = 0; i < M; ++i) v[i] -= proj*q[i];
            }
            const double norm = std::sqrt(std::inner_product(v.begin(), v.end(), v.begin(), 0.0));
            const double wj = std::inner_product(v.begin(), v.end(), sc.residual.begin(), 0.0);
            if (wj > best_w && wj > tol_dual*norm) {
                best_w = wj;
                best_t = j;
            }
        }
        if (best_t == K) {
            break;  // KKT dual-feasible within scale-relative tolerance
        }

        sc.in_P[best_t] = 1;

        for (size_t inner = 0; inner < max_inner; ++inner) {
            size_t p_cnt = 0;
            for (size_t k = 0; k < K; ++k) {
                if (sc.in_P[k]) sc.p_idx[p_cnt++] = k;
            }
            if (p_cnt == 0) break;

            if (!solve_active_qr(M, p_cnt, At, sqrt_w, sc)) {
                sc.in_P[best_t] = 0;
                x[best_t] = 0.0;
                sc.skip_Z[best_t] = 1;
                break;
            }

            double min_s = std::numeric_limits<double>::infinity();
            for (size_t a = 0; a < p_cnt; ++a) {
                if (sc.s_sub[a] < min_s) min_s = sc.s_sub[a];
            }

            if (min_s > 0.0) {
                for (size_t k = 0; k < K; ++k) x[k] = 0.0;
                for (size_t a = 0; a < p_cnt; ++a) {
                    x[sc.p_idx[a]] = sc.s_sub[a];
                }
                std::fill(sc.skip_Z.begin(), sc.skip_Z.end(), 0);
                break;
            }

            double alpha = std::numeric_limits<double>::infinity();
            size_t block_k = K;
            for (size_t a = 0; a < p_cnt; ++a) {
                if (sc.s_sub[a] <= 0.0) {
                    const size_t k = sc.p_idx[a];
                    const double denom = x[k] - sc.s_sub[a];
                    const double ratio = (denom > 0.0) ? (x[k] / denom) : 0.0;
                    if (ratio < alpha) {
                        alpha = ratio;
                        block_k = k;
                    }
                }
            }
            if (!std::isfinite(alpha)) alpha = 0.0;

            if (alpha <= 0.0 && block_k == best_t) {
                sc.in_P[best_t] = 0;
                x[best_t] = 0.0;
                sc.skip_Z[best_t] = 1;
                break;
            }

            double x_max = 0.0;
            for (size_t a = 0; a < p_cnt; ++a) {
                const size_t k = sc.p_idx[a];
                double xk = x[k] + alpha * (sc.s_sub[a] - x[k]);
                if (xk < 0.0) xk = 0.0;
                x[k] = xk;
                if (xk > x_max) x_max = xk;
            }

            const double zero_tol = 1e-15 * std::max(x_max, 1e-300);
            bool dropped = false;
            for (size_t a = 0; a < p_cnt; ++a) {
                const size_t k = sc.p_idx[a];
                if (k == block_k || x[k] <= zero_tol) {
                    x[k] = 0.0;
                    sc.in_P[k] = 0;
                    dropped = true;
                }
            }
            if (!dropped && block_k < K) {
                x[block_k] = 0.0;
                sc.in_P[block_k] = 0;
            }
            if (alpha > 0.0) {
                std::fill(sc.skip_Z.begin(), sc.skip_Z.end(), 0);
            }
        }
    }

    for (size_t k = 0; k < K; ++k) {
        if (x[k] < 0.0 || !std::isfinite(x[k])) x[k] = 0.0;
    }
}

}  // namespace

extern "C" int quickmaffs_huber_nnls_batch_f64(
    const double* A,
    const double* B,
    size_t M,
    size_t K,
    size_t N,
    double c_huber,
    size_t max_irls_iter,
    size_t n_threads,
    double* out_W,
    double* out_R2
) {
    if (N == 0 || K == 0) return 0;
    if (M == 0 || A == nullptr || B == nullptr || out_W == nullptr || out_R2 == nullptr) {
        return -1;
    }
    if (K > std::numeric_limits<size_t>::max() / M ||
        N > std::numeric_limits<size_t>::max() / M ||
        K > std::numeric_limits<size_t>::max() / K ||
        N > std::numeric_limits<size_t>::max() / K) {
        return -1;
    }

    // Pre-transpose and column-equilibrate A (M x K) -> At (K x M) with unit L2 column norms.
    // Eliminates normal-equations scale sensitivity across arbitrary column/problem scalings!
    std::vector<double> At(K * M, 0.0);
    std::vector<double> col_norm(K, 0.0), col_max(K, 0.0);
    for (size_t m = 0; m < M; ++m) {
        const double* Am = A + m * K;
        for (size_t k = 0; k < K; ++k) {
            const double v = Am[k];
            if (!std::isfinite(v)) return -2;
            At[k * M + m] = v;
        }
    }
    for (size_t k = 0; k < K; ++k) {
        double* Ak = At.data() + k * M;
        double max_a = 0.0;
        for (size_t m = 0; m < M; ++m) {
            const double av = std::abs(Ak[m]);
            if (av > max_a) max_a = av;
        }
        if (max_a > 0.0) {
            col_max[k] = max_a;
            double sum_sq = 0.0;
            for (size_t m = 0; m < M; ++m) {
                const double s = Ak[m] / max_a;
                sum_sq += s * s;
            }
            const double cn = std::sqrt(sum_sq);
            col_norm[k] = cn;
            const double inv_cn = 1.0 / cn;
            for (size_t m = 0; m < M; ++m) {
                Ak[m] = (Ak[m] / max_a) * inv_cn;
            }
        }
    }

    const bool use_huber = std::isfinite(c_huber) && (c_huber > 0.0) && (max_irls_iter > 0);

#ifdef _OPENMP
    const int max_t = std::max(omp_get_max_threads(), 1);
    int num_threads = (n_threads > 0)
        ? static_cast<int>(std::min<size_t>(n_threads, static_cast<size_t>(max_t)))
        : max_t;
    if (num_threads < 1) num_threads = 1;
    const size_t max_useful_sz = std::max<size_t>(1, (N / 32) + ((N % 32) ? 1 : 0));
    const int max_useful = static_cast<int>(std::min<size_t>(max_useful_sz, static_cast<size_t>(max_t)));
    if (n_threads == 0 && num_threads > max_useful) {
        num_threads = max_useful;
    }
#else
    (void)n_threads;
#endif

    // Cache-blocked transpose of B (M x N) -> Bt (N x M)
    std::vector<double> Bt(N * M, 0.0);
    constexpr size_t TILE = 32;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(num_threads) schedule(static) collapse(2)
#endif
    for (size_t m0 = 0; m0 < M; m0 += TILE) {
        for (size_t n0 = 0; n0 < N; n0 += TILE) {
            const size_t m_end = std::min(m0 + TILE, M);
            const size_t n_end = std::min(n0 + TILE, N);
            for (size_t m = m0; m < m_end; ++m) {
                const double* Bm = B + m * N;
                for (size_t s = n0; s < n_end; ++s) {
                    Bt[s * M + m] = Bm[s];
                }
            }
        }
    }

#ifdef _OPENMP
    #pragma omp parallel num_threads(num_threads)
#endif
    {
        NnlsScratch sc(K, M);
        std::vector<double> x_eq(K, 0.0);
        std::vector<double> w_cur(K, 0.0);
        std::vector<double> previous_eq(K);
        std::vector<double> pred(M, 0.0);
        std::vector<double> resid(M, 0.0);
        std::vector<double> hw(M, 1.0);
        std::vector<double> sqrt_w(M);
        std::vector<double> med_buf(M, 0.0);

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t s = 0; s < N; ++s) {
            double* b_col = Bt.data() + s * M;
            bool all_fin = true;
            double sum_b = 0.0;
            double max_abs_b = 0.0;
            for (size_t m = 0; m < M; ++m) {
                const double bm = b_col[m];
                if (!std::isfinite(bm)) {
                    all_fin = false;
                    break;
                }
                const double ab = std::abs(bm);
                if (ab > max_abs_b) max_abs_b = ab;
            }

            double* w_out = out_W + s * K;
            if (!all_fin || !(max_abs_b > 0.0)) {
                for (size_t k = 0; k < K; ++k) w_out[k] = 0.0;
                out_R2[s] = 0.0;
                continue;
            }

            // Overflow/underflow-safe norm(b)
            double sum_b_sq = 0.0;
            for (size_t m = 0; m < M; ++m) {
                const double sb = (b_col[m] /= max_abs_b);
                sum_b += sb - b_col[0];
                sum_b_sq += sb * sb;
            }
            const double norm_b = std::sqrt(sum_b_sq);

            lawson_hanson_nnls(K, M, At.data(), b_col, nullptr, norm_b, x_eq.data(), sc);
            for (size_t k = 0; k < K; ++k) {
                w_cur[k] = (col_norm[k] > 0.0) ? (static_cast<long double>(x_eq[k]) * max_abs_b / col_max[k] / col_norm[k]) : 0.0;
            }

            if (!use_huber) {
                std::fill(pred.begin(), pred.end(), 0.0);
                for (size_t k = 0; k < K; ++k) {
                    const double xk = x_eq[k];
                    if (xk == 0.0) continue;
                    const double* Ak = At.data() + k * M;
                    for (size_t m = 0; m < M; ++m) {
                        pred[m] += xk * Ak[m];
                    }
                }
                const double mean_b = b_col[0] + sum_b / static_cast<double>(M);
                double peak = 0.0;
                for (size_t m = 0; m < M; ++m) peak = std::max(peak, std::abs(b_col[m] - mean_b));
                const double unit = peak > 0.0 ? peak : 1.0;
                double sse = 0.0;
                double sst = 0.0;
                for (size_t m = 0; m < M; ++m) {
                    const double err = (b_col[m] - pred[m]) / unit;
                    const double dev = (b_col[m] - mean_b) / unit;
                    sse += err * err;
                    sst += dev * dev;
                }
                for (size_t k = 0; k < K; ++k) w_out[k] = w_cur[k];
                out_R2[s] = (peak > 0.0) ? (1.0 - sse / sst) : 0.0;
                continue;
            }

            // Scale-invariant, high-breakdown Huber IRLS-NNLS (never uses residual RMS!)
            const double b_ref_sc = robust_target_scale(b_col, M, med_buf);
            const double scale_floor = std::max(1e-6 * b_ref_sc, 1e-300);
            std::fill(hw.begin(), hw.end(), 1.0);

            for (size_t it = 0; it < max_irls_iter; ++it) {
                std::fill(pred.begin(), pred.end(), 0.0);
                for (size_t k = 0; k < K; ++k) {
                    const double xk = x_eq[k];
                    if (xk == 0.0) continue;
                    const double* Ak = At.data() + k * M;
                    for (size_t m = 0; m < M; ++m) {
                        pred[m] += xk * Ak[m];
                    }
                }

                double max_abs_r = 0.0;
                med_buf.resize(M);
                for (size_t m = 0; m < M; ++m) {
                    const double rm = b_col[m] - pred[m];
                    resid[m] = rm;
                    med_buf[m] = rm;
                    const double ar = std::abs(rm);
                    if (ar > max_abs_r) max_abs_r = ar;
                }

                if (max_abs_r <= 1e-12) {
                    std::fill(hw.begin(), hw.end(), 1.0);
                    break;
                }

                const double med_r = fast_median(med_buf);
                for (size_t m = 0; m < M; ++m) {
                    med_buf[m] = std::abs(resid[m] - med_r);
                }
                double scale = 1.4826 * fast_median(med_buf);
                if (scale < scale_floor) {
                    if (M >= 4) {
                        const size_t q75 = (3 * (M - 1)) / 4;
                        std::nth_element(
                            med_buf.begin(),
                            med_buf.begin() + static_cast<std::ptrdiff_t>(q75),
                            med_buf.end()
                        );
                        scale = std::max(0.8693011066 * med_buf[q75], scale_floor);
                    } else {
                        scale = scale_floor;
                    }
                }

                const double inv_scale = 1.0 / scale;
                double sum_wb_sq = 0.0;
                for (size_t m = 0; m < M; ++m) {
                    const double u = std::abs(resid[m]) * inv_scale;
                    const double w_m = (u <= c_huber) ? 1.0 : (c_huber / u);
                    hw[m] = w_m;
                    const double sb = b_col[m];
                    sum_wb_sq += w_m * sb * sb;
                }
                const double norm_wb = std::sqrt(sum_wb_sq);

                for (size_t i = 0; i < M; ++i) sqrt_w[i] = std::sqrt(hw[i]);
                previous_eq = x_eq;
                lawson_hanson_nnls(K, M, At.data(), b_col, sqrt_w.data(), norm_wb, x_eq.data(), sc);

                double max_diff = 0.0;
                double max_w = 0.0;
                for (size_t k = 0; k < K; ++k) {
                    w_cur[k] = (col_norm[k] > 0.0) ? (static_cast<long double>(x_eq[k]) * max_abs_b / col_max[k] / col_norm[k]) : 0.0;
                    const double d = std::abs(x_eq[k] - previous_eq[k]);
                    if (d > max_diff) max_diff = d;
                    max_w = std::max(max_w, x_eq[k]);
                }
                if (max_diff <= 1e-8 * std::max(max_w, 1e-300)) {
                    break;
                }
            }

            // Compute scale-invariant Huber-weighted R^2
            std::fill(pred.begin(), pred.end(), 0.0);
            for (size_t k = 0; k < K; ++k) {
                const double xk = x_eq[k];
                if (xk == 0.0) continue;
                const double* Ak = At.data() + k * M;
                for (size_t m = 0; m < M; ++m) {
                    pred[m] += xk * Ak[m];
                }
            }
            double sum_w = 0.0;
            double sum_wb = 0.0;
            for (size_t m = 0; m < M; ++m) {
                sum_w += hw[m];
                sum_wb += hw[m] * (b_col[m] - b_col[0]);
            }
            const double mean_bw = (sum_w > 1e-30) ? (b_col[0] + sum_wb / sum_w) : 0.0;
            double peak = 0.0;
            for (size_t m = 0; m < M; ++m) peak = std::max(peak, std::abs(b_col[m] - mean_bw));
            const double unit = peak > 0.0 ? peak : 1.0;
            double sse_w = 0.0;
            double sst_w = 0.0;
            for (size_t m = 0; m < M; ++m) {
                const double err = (b_col[m] - pred[m]) / unit;
                const double dev = (b_col[m] - mean_bw) / unit;
                sse_w += hw[m] * err * err;
                sst_w += hw[m] * dev * dev;
            }

            for (size_t k = 0; k < K; ++k) w_out[k] = w_cur[k];
            out_R2[s] = (peak > 0.0) ? (1.0 - sse_w / sst_w) : 0.0;
        }
    }

    return 0;
}
