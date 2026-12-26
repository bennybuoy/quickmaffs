// QuickMAFFS C++20 + OpenMP Manifold, Safe Pairwise-Hodge & Asymmetric ASH Native Engine
//
// Attribution:
//   The Pairwise-Hodge signed-NB-deviance spike-and-slab shift estimator, single-pass
//   64-bit CSR micro-stratum accumulator, Block-Schur paired 2-pole elimination, and
//   asymmetric unimodal scale-mixture NPMLE shrinkage (Gaussian likelihoods with
//   half-normal slabs, using Student-t-equivalent effective SEs from Python) are inspired
//   by Alexander Tarashansky / OpenEvidence Isocline (MIT License,
//   github.com/openevidence/isocline), extended here with exact O(D p^2 + p^3)
//   donor-level Bell-McCaffrey CR2 sandwich variance + Satterthwaite df_eff, strict
//   donor identifiability / separation / leverage-one gating, exact log-space ASH tail
//   likelihoods + Laplace continued-fraction truncated-normal moments, canonical
//   antisymmetric Pairwise-Hodge evaluation, and incremental chunk-streaming CSR
//   accumulation with validated bounds.
//
// Zero external dependencies (pure C++20 standard library + optional OpenMP).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(QM_SCALAR_GRID)
#include <immintrin.h>
#define QM_AVX2_GRID 1
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double INV_SQRT_2 = 0.70710678118654752440084436210485;
constexpr double INV_SQRT_2PI = 0.39894228040143267793994605993438;
constexpr double LOG_2PI = 1.83787706640934548356065947281124;
constexpr double LOG_2 = 0.69314718055994530941723212145818;

// Eight positive/negative slab densities share one argument. Expand at the
// nearest multiple of 1/16, using f' = -x f/v +/- c exp(-x*x/2).
// |dx| <= 1/32, through degree 8. Keep the original formula for tails.
struct SlabGrid {
    struct alignas(64) Node { double a[9][16]; };
    Node grid[97];
    SlabGrid() {
        for (int i = 0; i <= 96; ++i) {
            const double x = i / 16.;
            auto& a = grid[i].a;
            for (int j = 0; j < 16; ++j) {
                const double v = 1. + (1 << (2*(j%8)));
                const double slope = std::sqrt(1.-1./v) * (j < 8 ? 1. : -1.);
                const double coef = INV_SQRT_2PI / std::sqrt(v);
                a[0][j] = coef * std::exp(-.5*x*x/v) * std::erfc(-x*slope*INV_SQRT_2);
                double u = 2.*coef*slope*INV_SQRT_2PI*std::exp(-.5*x*x), prev = 0.;
                for (int m = 0; m < 8; ++m) {
                    const double last = m ? a[m-1][j] : 0.;
                    a[m+1][j] = (u - (x*a[m][j] + last)/v)/(m+1);
                    const double next = -(x*u + prev)/(m+1);
                    prev = u;
                    u = next;
                }
            }
        }
    }
#ifdef QM_AVX2_GRID
    // Four independent columns per vector. Deliberately no FMA contraction
    // or 512-bit instructions on the portable x86-64 build.
    __attribute__((target("avx2")))
    static void eval4(const Node& node, double dx, double* f) {
        const auto h = _mm256_set1_pd(dx);
        __m256d v[4];
        for (int j = 0; j < 4; ++j) v[j] = _mm256_load_pd(node.a[8]+4*j);
        for (int m = 7; m >= 0; --m)
            for (int j = 0; j < 4; ++j)
                v[j] = _mm256_add_pd(_mm256_mul_pd(v[j], h), _mm256_load_pd(node.a[m]+4*j));
        for (int j = 0; j < 4; ++j) _mm256_storeu_pd(f+4*j, v[j]);
    }
#endif
    inline void eval(double z, double* f) const {
        const int i = static_cast<int>(z*16.+.5);
        const double h = z-i/16.;
#ifdef QM_AVX2_GRID
        if (__builtin_cpu_supports("avx2")) return eval4(grid[i], h, f);
#endif
        const auto& a = grid[i].a;
        for (int j = 0; j < 16; ++j) {
            double y = a[8][j];
            for (int m = 7; m >= 0; --m) y = y*h + a[m][j];
            f[j] = y;
        }
    }
};

// Evaluate tail continued-fraction components for Mills ratio M(t) = Phi(-t) / phi(t)
// at t >= 5.0:
//   M(t) = 1 / (t + r1),   where r1 = 1 / (t + r2),
//   r2   = 2 / (t + 3 / (t + 4 / (t + ... + 24 / t))).
// Then inv_mills(-t) = t + r1, exact mean shift a + lambda(a) = r1,
// and exact variance factor 1 - lambda(-t)*(lambda(-t) - t) = r1 * (r2 - r1).
inline void mills_tail_cf(double t, double& r1_out, double& r2_out) noexcept {
    double r2 = 0.0;
    for (int j = 24; j >= 2; --j) {
        r2 = static_cast<double>(j) / (t + r2);
    }
    r2_out = r2;
    r1_out = 1.0 / (t + r2);
}

inline void log_norm_cdf_pair(double x, double& log_pos_out, double& log_neg_out) noexcept {
    const double ax = std::abs(x);
    double log_big = 0.0, log_small = 0.0;
    if (ax < 5.0) {
        const double sf = 0.5 * std::erfc(ax * INV_SQRT_2);
        log_big = std::log1p(-sf);
        log_small = std::log(std::max(sf, 1e-300));
    } else {
        double r1 = 0.0, r2 = 0.0;
        mills_tail_cf(ax, r1, r2);
        log_small = -0.5 * LOG_2PI - 0.5 * ax * ax - std::log(ax + r1);
        log_big = (ax < 8.5) ? std::log1p(-std::exp(std::max(log_small, -700.0))) : 0.0;
    }
    if (x >= 0.0) {
        log_pos_out = log_big;
        log_neg_out = log_small;
    } else {
        log_pos_out = log_small;
        log_neg_out = log_big;
    }
}

inline double nb_unit_dev_pre(
    double c,
    double mu,
    double k,
    double phi,
    double log_c,
    double r_pre,
    double log_c_plus_r
) noexcept {
    const double mu_s = std::max(mu, 1e-300);
    const double k_s = std::max(k, 1e-300);
    const double p_s = std::max(phi, 0.0);
    const double c_s = (c > 0.0) ? c : 0.0;

    if (p_s == 0.0 || p_s * std::max(c_s, mu_s) < 1e-12 * k_s || !(r_pre > 0.0) || !std::isfinite(r_pre)) {
        if (c_s <= 0.0) {
            return (2.0 * mu_s) / k_s;
        }
        const double diff = c_s - mu_s;
        const double u = diff / mu_s;
        if (std::abs(u) < 1e-4) {
            const double u2 = u * u;
            const double poly = 1.0 - u / 3.0 + u2 / 6.0 - (u2 * u) / 10.0;
            const double v = (diff * diff) / (k_s * mu_s) * poly;
            return (v > 0.0) ? v : 0.0;
        }
        const double log_ratio = (std::abs(u) < 0.5)
            ? std::log1p(u)
            : (log_c - std::log(mu_s));
        const double v = 2.0 * (c_s * log_ratio - diff) / k_s;
        return (v > 0.0) ? v : 0.0;
    }

    if (c_s <= 0.0) {
        const double v = (2.0 / p_s) * std::log1p((p_s * mu_s) / k_s);
        return (v > 0.0) ? v : 0.0;
    }

    const double r = r_pre;
    const double diff = c_s - mu_s;
    const double u = diff / mu_s;
    const double v_rel = diff / (mu_s + r);
    if (std::abs(u) < 1e-4) {
        const double uv_sum = u + v_rel;
        const double u2 = u * u;
        const double v2 = v_rel * v_rel;
        const double poly = 1.0 - uv_sum / 3.0 + (u2 + u * v_rel + v2) / 6.0
                            - uv_sum * (u2 + v2) / 10.0;
        const double denom = mu_s * (k_s + p_s * mu_s);
        const double val = (diff * diff / denom) * poly;
        return (val > 0.0) ? val : 0.0;
    }

    const double log_c_mu = (std::abs(u) < 0.5)
        ? std::log1p(u)
        : (log_c - std::log(mu_s));
    const double log_cr_mr = (std::abs(v_rel) < 0.5)
        ? std::log1p(v_rel)
        : (log_c_plus_r - std::log(mu_s + r));
    const double val = 2.0 * (c_s * log_c_mu - (c_s + r) * log_cr_mr) / k_s;
    return (val > 0.0) ? val : 0.0;
}

// Standardized moments of Z ~ N(a, 1) truncated to Z > 0:
//   mean_std = E[Z | Z > 0] = a + lambda(a) > 0
//   var_std  = Var[Z | Z > 0] = 1 - lambda(a)*(lambda(a) + a) in (0, 1]
inline void trunc_norm_pos_moments(double a, double& mean_std, double& var_std) noexcept {
    if (a >= 38.0) {
        mean_std = a;
        var_std = 1.0;
        return;
    }
    if (a > -5.0) {
        const double cdf = (a >= 0.0)
            ? (1.0 - 0.5 * std::erfc(a * INV_SQRT_2))
            : (0.5 * std::erfc(-a * INV_SQRT_2));
        const double pdf = INV_SQRT_2PI * std::exp(-0.5 * a * a);
        const double lam = (cdf > 0.0) ? (pdf / cdf) : 0.0;
        mean_std = std::max(a + lam, 0.0);
        var_std = std::clamp(1.0 - lam * (lam + a), 0.0, 1.0);
        return;
    }
    if (a <= -1e150 || !std::isfinite(a)) {
        mean_std = 0.0;
        var_std = 0.0;
        return;
    }
    const double t = -a;
    double r1 = 0.0, r2 = 0.0;
    mills_tail_cf(t, r1, r2);
    mean_std = r1;
    var_std = std::clamp(r1 * (r2 - r1), 0.0, 1.0);
}

inline double expit_clamped(double x) noexcept {
    x = std::clamp(x, -20.0, 20.0);
    return 1.0 / (1.0 + std::exp(-x));
}

// Strict Cholesky symmetric positive-definite inversion with zero artificial ridge fallback.
// Returns false if A_in is singular, indefinite, or non-finite.
inline bool invert_sym_pd(int p, const double* A_in, double* A_inv, double& logdet_out) {
    if (p <= 0) return false;
    const size_t ps = static_cast<size_t>(p);
    if (ps > std::numeric_limits<size_t>::max() / ps) return false;
    const size_t p2 = ps * ps;

    double max_diag = 0.0;
    for (size_t i = 0; i < ps; ++i) {
        const double d = A_in[i * ps + i];
        if (!std::isfinite(d) || d <= 0.0) return false;
        if (d > max_diag) max_diag = d;
    }
    if (!(max_diag > 0.0) || !std::isfinite(max_diag)) return false;

    const double piv_tol = 1e-12 * max_diag;
    std::vector<double> L(p2, 0.0);
    double ld = 0.0;

    for (size_t i = 0; i < ps; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double s = A_in[i * ps + j];
            if (!std::isfinite(s)) return false;
            for (size_t k = 0; k < j; ++k) {
                s -= L[i * ps + k] * L[j * ps + k];
            }
            if (i == j) {
                if (!(s > piv_tol) || !std::isfinite(s)) {
                    return false;
                }
                const double d = std::sqrt(s);
                L[i * ps + j] = d;
                ld += 2.0 * std::log(d);
            } else {
                L[i * ps + j] = s / L[j * ps + j];
            }
        }
    }
    logdet_out = ld;

    std::vector<double> Linv(p2, 0.0);
    for (size_t i = 0; i < ps; ++i) {
        Linv[i * ps + i] = 1.0 / L[i * ps + i];
        for (size_t j = 0; j < i; ++j) {
            double s = 0.0;
            for (size_t k = j; k < i; ++k) {
                s -= L[i * ps + k] * Linv[k * ps + j];
            }
            Linv[i * ps + j] = s / L[i * ps + i];
        }
    }
    for (size_t i = 0; i < ps; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double s = 0.0;
            for (size_t k = i; k < ps; ++k) {
                s += Linv[k * ps + i] * Linv[k * ps + j];
            }
            if (!std::isfinite(s)) return false;
            A_inv[i * ps + j] = s;
            A_inv[j * ps + i] = s;
        }
    }
    return true;
}

// Symmetric Jacobi eigendecomposition for small (p x p) PSD matrices.
inline void sym_eigh_small(
    size_t p,
    const std::vector<double>& A_in,
    std::vector<double>& evals,
    std::vector<double>& evecs
) {
    std::vector<double> A = A_in;
    evecs.assign(p * p, 0.0);
    for (size_t i = 0; i < p; ++i) evecs[i * p + i] = 1.0;
    for (int sweep = 0; sweep < 80; ++sweep) {
        double max_off = 0.0;
        double max_diag = 1.0;
        for (size_t i = 0; i < p; ++i) {
            max_diag = std::max(max_diag, std::abs(A[i * p + i]));
            for (size_t j = i + 1; j < p; ++j) {
                max_off = std::max(max_off, std::abs(A[i * p + j]));
            }
        }
        if (max_off <= 1e-14 * max_diag) break;
        for (size_t i = 0; i < p; ++i) {
            for (size_t j = i + 1; j < p; ++j) {
                const double aij = A[i * p + j];
                if (std::abs(aij) <= 1e-15 * max_diag) continue;
                const double aii = A[i * p + i];
                const double ajj = A[j * p + j];
                const double tau = (ajj - aii) / (2.0 * aij);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::hypot(1.0, tau)))
                    : (-1.0 / (-tau + std::hypot(1.0, tau)));
                const double c = 1.0 / std::hypot(1.0, t);
                const double s = t * c;
                A[i * p + i] = aii - t * aij;
                A[j * p + j] = ajj + t * aij;
                A[i * p + j] = 0.0;
                A[j * p + i] = 0.0;
                for (size_t k = 0; k < p; ++k) {
                    if (k == i || k == j) continue;
                    const double aki = A[k * p + i];
                    const double akj = A[k * p + j];
                    A[k * p + i] = c * aki - s * akj;
                    A[i * p + k] = A[k * p + i];
                    A[k * p + j] = s * aki + c * akj;
                    A[j * p + k] = A[k * p + j];
                }
                for (size_t k = 0; k < p; ++k) {
                    const double vki = evecs[k * p + i];
                    const double vkj = evecs[k * p + j];
                    evecs[k * p + i] = c * vki - s * vkj;
                    evecs[k * p + j] = s * vki + c * vkj;
                }
            }
        }
    }
    evals.resize(p);
    for (size_t i = 0; i < p; ++i) evals[i] = A[i * p + i];
}

// Solve min_{s} ||A_P s - y||_2 via two-pass Modified Gram-Schmidt QR (A_P is r x k).
// Returns false if columns are rank-deficient.
inline bool solve_ls_mgs_qr(
    size_t r,
    size_t k,
    const std::vector<double>& B_rows,
    const std::vector<size_t>& P_idx,
    const std::vector<double>& y,
    std::vector<double>& s_out
) {
    if (k == 0 || k > r) return false;
    std::vector<double> Q(r * k, 0.0);
    std::vector<double> R(k * k, 0.0);
    for (size_t j = 0; j < k; ++j) {
        const size_t col = P_idx[j];
        for (size_t i = 0; i < r; ++i) Q[i * k + j] = B_rows[col * r + i];
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t prev = 0; prev < j; ++prev) {
                double dot = 0.0;
                for (size_t i = 0; i < r; ++i) dot += Q[i * k + prev] * Q[i * k + j];
                R[prev * k + j] += dot;
                for (size_t i = 0; i < r; ++i) Q[i * k + j] -= dot * Q[i * k + prev];
            }
        }
        double nrm = 0.0;
        for (size_t i = 0; i < r; ++i) nrm += Q[i * k + j] * Q[i * k + j];
        nrm = std::sqrt(nrm);
        if (!(nrm > 1e-11) || !std::isfinite(nrm)) return false;
        R[j * k + j] = nrm;
        const double inv_n = 1.0 / nrm;
        for (size_t i = 0; i < r; ++i) Q[i * k + j] *= inv_n;
    }
    std::vector<double> qty(k, 0.0);
    for (size_t j = 0; j < k; ++j) {
        double dot = 0.0;
        for (size_t i = 0; i < r; ++i) dot += Q[i * k + j] * y[i];
        qty[j] = dot;
    }
    s_out.assign(k, 0.0);
    for (size_t jj = k; jj-- > 0;) {
        double sum = qty[jj];
        for (size_t l = jj + 1; l < k; ++l) sum -= R[jj * k + l] * s_out[l];
        s_out[jj] = sum / R[jj * k + jj];
        if (!std::isfinite(s_out[jj])) return false;
    }
    return true;
}

// Lawson-Hanson active-set NNLS residual min_{w >= 0} ||B^T w - y||_2 (B_rows is m x r).
inline double nnls_min_residual(
    size_t m,
    size_t r,
    const std::vector<double>& B_rows,
    const std::vector<double>& y
) {
    std::vector<double> w(m, 0.0);
    std::vector<uint8_t> in_P(m, 0);
    std::vector<size_t> P_idx;
    P_idx.reserve(r + 1);
    std::vector<double> res(r, 0.0);
    std::vector<double> s_P;

    const size_t max_outer = 5 * m + 60;
    for (size_t outer = 0; outer < max_outer; ++outer) {
        for (size_t i = 0; i < r; ++i) res[i] = y[i];
        for (size_t j : P_idx) {
            const double wj = w[j];
            for (size_t i = 0; i < r; ++i) res[i] -= wj * B_rows[j * r + i];
        }
        double res_nrm = 0.0;
        for (size_t i = 0; i < r; ++i) res_nrm += res[i] * res[i];
        res_nrm = std::sqrt(res_nrm);
        if (res_nrm <= 1e-10) return res_nrm;

        std::vector<uint8_t> blocked(m, 0);
        bool added = false;
        while (true) {
            double best_g = 1e-11;
            size_t best_j = m;
            for (size_t j = 0; j < m; ++j) {
                if (in_P[j] || blocked[j]) continue;
                double gj = 0.0;
                for (size_t i = 0; i < r; ++i) gj += B_rows[j * r + i] * res[i];
                if (gj > best_g) {
                    best_g = gj;
                    best_j = j;
                }
            }
            if (best_j == m) break;
            P_idx.push_back(best_j);
            in_P[best_j] = 1;
            if (!solve_ls_mgs_qr(r, P_idx.size(), B_rows, P_idx, y, s_P)) {
                P_idx.pop_back();
                in_P[best_j] = 0;
                blocked[best_j] = 1;
                continue;
            }
            added = true;
            break;
        }
        if (!added) return res_nrm;

        const size_t max_inner = 5 * r + 40;
        for (size_t inner = 0; inner < max_inner; ++inner) {
            double min_s = std::numeric_limits<double>::infinity();
            for (double v : s_P) min_s = std::min(min_s, v);
            if (min_s > 0.0) {
                for (size_t idx = 0; idx < P_idx.size(); ++idx) w[P_idx[idx]] = s_P[idx];
                break;
            }
            double alpha = 1.0;
            for (size_t idx = 0; idx < P_idx.size(); ++idx) {
                if (s_P[idx] <= 0.0) {
                    const double wi = w[P_idx[idx]];
                    const double denom = wi - s_P[idx];
                    if (denom > 0.0) alpha = std::min(alpha, wi / denom);
                }
            }
            alpha = std::clamp(alpha, 0.0, 1.0);
            std::vector<size_t> next_P;
            next_P.reserve(P_idx.size());
            for (size_t idx = 0; idx < P_idx.size(); ++idx) {
                const size_t j = P_idx[idx];
                const double w_new = w[j] + alpha * (s_P[idx] - w[j]);
                if (w_new <= 1e-14) {
                    w[j] = 0.0;
                    in_P[j] = 0;
                } else {
                    w[j] = w_new;
                    next_P.push_back(j);
                }
            }
            P_idx.swap(next_P);
            if (P_idx.empty()) break;
            if (!solve_ls_mgs_qr(r, P_idx.size(), B_rows, P_idx, y, s_P)) break;
        }
    }
    double final_nrm = 0.0;
    for (size_t i = 0; i < r; ++i) {
        double ri = y[i];
        for (size_t j : P_idx) ri -= w[j] * B_rows[j * r + i];
        final_nrm += ri * ri;
    }
    return std::sqrt(final_nrm);
}

// Exact Albert-Anderson / Farkas separation check along contrast c_unit for paired-pole
// binomial/NB likelihood with arbitrary covariates.
// Contrast c^T beta is separated iff there exists v in R^p with c^T v != 0 such that:
//   x_d^T v = 0   for all interior donors d (Cn_d > 0 and Cp_d > 0)
//   x_d^T v <= 0  for all neg-only boundary donors d (Cn_d > 0 and Cp_d == 0)
//   x_d^T v >= 0  for all pos-only boundary donors d (Cp_d > 0 and Cn_d == 0)
inline bool is_paired_contrast_separated(
    size_t Ds,
    size_t ps,
    size_t Gs,
    size_t g,
    const double* X,
    const double* Cn,
    const double* Cp,
    const std::vector<uint8_t>& active_donor,
    const std::vector<double>& wpair,
    const std::vector<double>& c_unit
) {
    size_t n_act = 0, n_I = 0, n_N0 = 0, n_P0 = 0;
    for (size_t d = 0; d < Ds; ++d) {
        if (!active_donor[d] || !(wpair[d] > 0.0)) continue;
        ++n_act;
        const double cn = Cn[d * Gs + g];
        const double cp = Cp[d * Gs + g];
        if (cn > 0.0 && cp > 0.0) ++n_I;
        else if (cn > 0.0) ++n_N0;
        else if (cp > 0.0) ++n_P0;
    }
    if (n_act == 0) return true;
    // Fast path: all active donors are interior; S_mat is already strictly PD => X_I full rank.
    if (n_N0 == 0 && n_P0 == 0) return false;

    std::vector<double> col_s(ps, 0.0);
    for (size_t d = 0; d < Ds; ++d) {
        if (!active_donor[d] || !(wpair[d] > 0.0)) continue;
        for (size_t j = 0; j < ps; ++j) {
            const double xdj = X[d * ps + j];
            col_s[j] += xdj * xdj;
        }
    }
    std::vector<double> c_t(ps, 0.0);
    double c_nrm2 = 0.0;
    for (size_t j = 0; j < ps; ++j) {
        col_s[j] = std::sqrt(col_s[j]);
        if (!(col_s[j] > 1e-15) || !std::isfinite(col_s[j])) return true;
        c_t[j] = c_unit[j] / col_s[j];
        c_nrm2 += c_t[j] * c_t[j];
    }
    const double c_nrm = std::sqrt(c_nrm2);
    if (!(c_nrm > 1e-15) || !std::isfinite(c_nrm)) return true;
    for (size_t j = 0; j < ps; ++j) c_t[j] /= c_nrm;

    std::vector<double> M_I(ps * ps, 0.0);
    std::vector<double> xt(ps, 0.0);
    if (n_I > 0) {
        for (size_t d = 0; d < Ds; ++d) {
            if (!active_donor[d] || !(wpair[d] > 0.0)) continue;
            if (!(Cn[d * Gs + g] > 0.0 && Cp[d * Gs + g] > 0.0)) continue;
            for (size_t j = 0; j < ps; ++j) xt[j] = X[d * ps + j] / col_s[j];
            for (size_t i = 0; i < ps; ++i) {
                for (size_t j = i; j < ps; ++j) {
                    M_I[i * ps + j] += xt[i] * xt[j];
                }
            }
        }
        for (size_t i = 0; i < ps; ++i) {
            for (size_t j = 0; j < i; ++j) M_I[i * ps + j] = M_I[j * ps + i];
        }
    }

    std::vector<double> evals, evecs;
    sym_eigh_small(ps, M_I, evals, evecs);
    double eig_max = 1.0;
    for (size_t i = 0; i < ps; ++i) eig_max = std::max(eig_max, evals[i]);
    const double eig_tol = 1e-10 * eig_max;

    std::vector<size_t> null_cols;
    null_cols.reserve(ps);
    for (size_t k = 0; k < ps; ++k) {
        if (evals[k] <= eig_tol) null_cols.push_back(k);
    }
    const size_t r = null_cols.size();
    if (r == 0) return false;

    std::vector<double> c_perp(r, 0.0);
    double cp_nrm2 = 0.0;
    for (size_t a = 0; a < r; ++a) {
        const size_t col = null_cols[a];
        double dot = 0.0;
        for (size_t j = 0; j < ps; ++j) dot += evecs[j * ps + col] * c_t[j];
        c_perp[a] = dot;
        cp_nrm2 += dot * dot;
    }
    const double cp_nrm = std::sqrt(cp_nrm2);
    if (cp_nrm <= 1e-7) return false;
    for (size_t a = 0; a < r; ++a) c_perp[a] /= cp_nrm;

    std::vector<double> B_rows;
    B_rows.reserve((n_N0 + n_P0) * r);
    std::vector<double> b_tmp(r, 0.0);
    for (size_t d = 0; d < Ds; ++d) {
        if (!active_donor[d] || !(wpair[d] > 0.0)) continue;
        const double cn = Cn[d * Gs + g];
        const double cp = Cp[d * Gs + g];
        if (cn > 0.0 && cp > 0.0) continue;
        const double sgn = (cp > 0.0) ? 1.0 : -1.0;
        double xt_nrm2 = 0.0;
        for (size_t j = 0; j < ps; ++j) {
            xt[j] = X[d * ps + j] / col_s[j];
            xt_nrm2 += xt[j] * xt[j];
        }
        const double xt_nrm = std::sqrt(xt_nrm2);
        double bn2 = 0.0;
        for (size_t a = 0; a < r; ++a) {
            const size_t col = null_cols[a];
            double dot = 0.0;
            for (size_t j = 0; j < ps; ++j) dot += evecs[j * ps + col] * xt[j];
            b_tmp[a] = sgn * dot;
            bn2 += b_tmp[a] * b_tmp[a];
        }
        const double bn = std::sqrt(bn2);
        if (bn > 1e-7 * std::max(xt_nrm, 1e-12)) {
            for (size_t a = 0; a < r; ++a) B_rows.push_back(b_tmp[a] / bn);
        }
    }
    const size_t m_b = B_rows.size() / r;
    if (m_b == 0) return true;

    if (r == 1) {
        bool has_pos = false, has_neg = false;
        for (size_t k = 0; k < m_b; ++k) {
            if (B_rows[k] > 1e-9) has_pos = true;
            if (B_rows[k] < -1e-9) has_neg = true;
        }
        return !(has_pos && has_neg);
    }

    if (r == 2) {
        const double q0 = -c_perp[1];
        const double q1 = c_perp[0];
        for (int dir = 0; dir < 2; ++dir) {
            const double sgn = (dir == 0) ? 1.0 : -1.0;
            double z_lo = -std::numeric_limits<double>::infinity();
            double z_hi = std::numeric_limits<double>::infinity();
            bool ok = true;
            for (size_t k = 0; k < m_b; ++k) {
                const double b0 = B_rows[2 * k];
                const double b1 = B_rows[2 * k + 1];
                const double d0 = sgn * (b0 * c_perp[0] + b1 * c_perp[1]);
                const double a1 = b0 * q0 + b1 * q1;
                if (a1 > 1e-12) {
                    z_lo = std::max(z_lo, -d0 / a1);
                } else if (a1 < -1e-12) {
                    z_hi = std::min(z_hi, -d0 / a1);
                } else if (d0 < -1e-10) {
                    ok = false;
                    break;
                }
            }
            if (ok && z_lo <= z_hi + 1e-9) return true;
        }
        return false;
    }

    std::vector<double> neg_c(r, 0.0);
    for (size_t a = 0; a < r; ++a) neg_c[a] = -c_perp[a];
    if (nnls_min_residual(m_b, r, B_rows, c_perp) > 1e-7) return true;
    if (nnls_min_residual(m_b, r, B_rows, neg_c) > 1e-7) return true;
    return false;
}

inline double half_sample_mode_inplace(std::vector<double>& x) {
    int64_t n = static_cast<int64_t>(x.size());
    if (n <= 0) return 0.0;
    std::sort(x.begin(), x.end());
    int64_t lo = 0;
    while (n > 3) {
        int64_t h = (n + 1) / 2;
        double best_w = std::numeric_limits<double>::infinity();
        int64_t best_j = 0;
        for (int64_t j = 0; j <= n - h; ++j) {
            double w = x[static_cast<size_t>(lo + j + h - 1)] - x[static_cast<size_t>(lo + j)];
            if (w < best_w) {
                best_w = w;
                best_j = j;
            }
        }
        lo += best_j;
        n = h;
    }
    if (n == 1) return x[static_cast<size_t>(lo)];
    if (n == 2) return 0.5 * (x[static_cast<size_t>(lo)] + x[static_cast<size_t>(lo + 1)]);
    double d_lo = x[static_cast<size_t>(lo + 1)] - x[static_cast<size_t>(lo)];
    double d_hi = x[static_cast<size_t>(lo + 2)] - x[static_cast<size_t>(lo + 1)];
    if (d_lo < d_hi) return 0.5 * (x[static_cast<size_t>(lo)] + x[static_cast<size_t>(lo + 1)]);
    if (d_hi < d_lo) return 0.5 * (x[static_cast<size_t>(lo + 1)] + x[static_cast<size_t>(lo + 2)]);
    return x[static_cast<size_t>(lo + 1)];
}

struct DonorSig {
    double L;
    double sum_c2;
    double max_c;
    int64_t idx;
};

inline bool donor_sig_less(const DonorSig& a, const DonorSig& b) noexcept {
    if (a.L != b.L) return a.L < b.L;
    if (a.sum_c2 != b.sum_c2) return a.sum_c2 < b.sum_c2;
    if (a.max_c != b.max_c) return a.max_c < b.max_c;
    return a.idx < b.idx;
}

inline int resolve_threads(int n_threads) noexcept {
#ifdef _OPENMP
    if (n_threads > 0) return n_threads;
    return omp_get_max_threads();
#else
    (void)n_threads;
    return 1;
#endif
}

} // namespace

extern "C" {

// ---------------------------------------------------------------------------
// 0. ISA / Capability probe
// ---------------------------------------------------------------------------
int quickmaffs_manifold_isa_level() {
#if defined(__aarch64__) || defined(__ARM_NEON)
    return 3; // ARM64 NEON
#elif defined(__AVX512F__) && defined(__AVX512DQ__)
    return 2; // AVX-512
#elif defined(__AVX2__)
    return 1; // AVX2
#else
    return 0; // Portable x86-64 / scalar
#endif
}

// ---------------------------------------------------------------------------
// 1. Overdispersed Pairwise-Hodge Signed NB Deviance Spike-and-Slab Shift Quasi-Scoring
// ---------------------------------------------------------------------------
int quickmaffs_pairwise_hodge_shifts_f64(
    int64_t D,
    int64_t G,
    int64_t n_pairs,
    const double* C,      // (D, G) row-major
    const double* L,      // (D,)
    const double* k,      // (D,)
    const double* phi,    // (D, G) row-major
    const int32_t* pairs, // (n_pairs, 2)
    int max_iter,
    int n_threads,
    double* deltas_out,   // (n_pairs,)
    double* curvs_out,    // (n_pairs,)
    double* pi0_out,      // (n_pairs,) optional (nullable)
    double* asym_out      // (n_pairs,) optional (nullable): sum(pi_pos) - sum(pi_neg)
) {
    if (D < 0 || G < 0 || n_pairs < 0) return -1;
    if (n_pairs == 0) return 0;
    if (!C || !L || !k || !phi || !pairs || !deltas_out || !curvs_out) {
        return -1;
    }
    if (max_iter <= 0) max_iter = 40;

    constexpr double slab_vars[8] = {1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0};
    double vt[8], inv_vt[8], log_vt[8], sphi[8], sphi_inv_sqrt2[8], slab_coef[8];
    for (int m = 0; m < 8; ++m) {
        vt[m] = 1.0 + slab_vars[m];
        inv_vt[m] = 1.0 / vt[m];
        log_vt[m] = std::log(vt[m]);
        sphi[m] = std::sqrt(slab_vars[m] * inv_vt[m]);
        sphi_inv_sqrt2[m] = sphi[m] * INV_SQRT_2;
        slab_coef[m] = 2.0 * INV_SQRT_2PI / std::sqrt(vt[m]);
    }

    static const SlabGrid grid;
    struct PairGeneCache {
        double y1, y2, S;
        double ph1, ph2;
        double log_y1, log_y2;
        double r1, r2;
        double log_y1_r1, log_y2_r2;
    };

    // Precompute deterministic donor signatures (L, sum C^2, max C, idx) for exact
    // canonical unordered pair evaluation and guaranteed antisymmetry under (d1,d2)<->(d2,d1).
    std::vector<DonorSig> sigs(static_cast<size_t>(D));
    for (int64_t d = 0; d < D; ++d) {
        const double* cd = C + static_cast<size_t>(d) * static_cast<size_t>(G);
        double sc2 = 0.0;
        double mc = 0.0;
        for (int64_t g = 0; g < G; ++g) {
            const double v = cd[g];
            if (std::isfinite(v) && v > 0.0) {
                sc2 += v * v;
                if (v > mc) mc = v;
            }
        }
        sigs[static_cast<size_t>(d)] = DonorSig{L[d], sc2, mc, d};
    }

    [[maybe_unused]] int nt = resolve_threads(n_threads);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        std::vector<double> lr_buf;
        lr_buf.reserve(static_cast<size_t>(G));
        std::vector<PairGeneCache> act_genes;
        act_genes.reserve(static_cast<size_t>(G));

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t pi_idx = 0; pi_idx < n_pairs; ++pi_idx) {
            int64_t d1 = pairs[2 * pi_idx];
            int64_t d2 = pairs[2 * pi_idx + 1];
            if (d1 < 0 || d1 >= D || d2 < 0 || d2 >= D || d1 == d2 ||
                !(std::isfinite(L[d1]) && L[d1] > 0.0) ||
                !(std::isfinite(L[d2]) && L[d2] > 0.0) ||
                !(std::isfinite(k[d1]) && k[d1] > 0.0) ||
                !(std::isfinite(k[d2]) && k[d2] > 0.0)) {
                deltas_out[pi_idx] = 0.0;
                curvs_out[pi_idx] = 0.0;
                if (pi0_out) pi0_out[pi_idx] = 1.0;
                if (asym_out) asym_out[pi_idx] = 0.0;
                continue;
            }

            // Canonicalize donor order so (d1, d2) and (d2, d1) run the exact same arithmetic
            bool swapped = false;
            if (donor_sig_less(sigs[static_cast<size_t>(d2)], sigs[static_cast<size_t>(d1)])) {
                std::swap(d1, d2);
                swapped = true;
            }

            const double L1 = L[d1], L2 = L[d2];
            const double k1 = k[d1], k2 = k[d2];
            const double log_L1 = std::log(L1);
            const double log_L2 = std::log(L2);
            const double log_L_ratio = log_L1 - log_L2;

            const double* c1 = C + static_cast<size_t>(d1) * static_cast<size_t>(G);
            const double* c2 = C + static_cast<size_t>(d2) * static_cast<size_t>(G);
            const double* p1 = phi + static_cast<size_t>(d1) * static_cast<size_t>(G);
            const double* p2 = phi + static_cast<size_t>(d2) * static_cast<size_t>(G);

            act_genes.clear();
            lr_buf.clear();
            for (int64_t g = 0; g < G; ++g) {
                const double y1 = c1[g], y2 = c2[g];
                if (!(std::isfinite(y1) && std::isfinite(y2) && y1 >= 0.0 && y2 >= 0.0)) {
                    continue;
                }
                const double S = y1 + y2;
                if (S > 0.0) {
                    const double ph1 = (std::isfinite(p1[g]) && p1[g] > 0.0) ? p1[g] : 0.0;
                    const double ph2 = (std::isfinite(p2[g]) && p2[g] > 0.0) ? p2[g] : 0.0;
                    const double ly1 = (y1 > 0.0) ? std::log(y1) : 0.0;
                    const double ly2 = (y2 > 0.0) ? std::log(y2) : 0.0;
                    const bool nb1 = (ph1 > 0.0) && (ph1 * S >= 1e-12 * k1);
                    const bool nb2 = (ph2 > 0.0) && (ph2 * S >= 1e-12 * k2);
                    const double r1 = nb1 ? (k1 / ph1) : 0.0;
                    const double r2 = nb2 ? (k2 / ph2) : 0.0;
                    const double ly1r = (nb1 && y1 > 0.0 && std::isfinite(r1)) ? std::log(y1 + r1) : 0.0;
                    const double ly2r = (nb2 && y2 > 0.0 && std::isfinite(r2)) ? std::log(y2 + r2) : 0.0;
                    act_genes.push_back(PairGeneCache{y1, y2, S, ph1, ph2, ly1, ly2, r1, r2, ly1r, ly2r});
                    if (y1 > 0.0 && y2 > 0.0) {
                        lr_buf.push_back((ly1 - log_L1) - (ly2 - log_L2));
                    }
                }
            }
            const int64_t Ga = static_cast<int64_t>(act_genes.size());
            if (Ga < 5 || lr_buf.empty()) {
                deltas_out[pi_idx] = 0.0;
                curvs_out[pi_idx] = 0.0;
                if (pi0_out) pi0_out[pi_idx] = (Ga < 5) ? 1.0 : 0.0;
                if (asym_out) asym_out[pi_idx] = 0.0;
                continue;
            }

            double delta = (static_cast<int64_t>(lr_buf.size()) >= 10)
                ? half_sample_mode_inplace(lr_buf)
                : 0.0;
            delta = std::clamp(delta, -20.0 - log_L_ratio, 20.0 - log_L_ratio);

            double pi0 = 0.65;
            double pi_pos[8], pi_neg[8];
            for (int m = 0; m < 8; ++m) {
                pi_pos[m] = 0.35 / 16.0;
                pi_neg[m] = 0.35 / 16.0;
            }

            auto eval_e_step = [&](
                double cur_delta,
                double cur_pi0,
                const double cur_pos[8],
                const double cur_neg[8],
                double& out_sum_r0,
                double out_sum_pos[8],
                double out_sum_neg[8],
                double& out_grad,
                double& out_curv
            ) {
                const double p = expit_clamped(log_L_ratio + cur_delta);
                const double q = 1.0 - p;
                const double log_pi0 = std::log(cur_pi0);
                double log_pi_pos[8], log_pi_neg[8];
                for (int m = 0; m < 8; ++m) {
                    log_pi_pos[m] = std::log(cur_pos[m]);
                    log_pi_neg[m] = std::log(cur_neg[m]);
                    out_sum_pos[m] = 0.0;
                    out_sum_neg[m] = 0.0;
                }
                out_sum_r0 = 0.0;
                out_grad = 0.0;
                out_curv = 0.0;

                for (int64_t idx = 0; idx < Ga; ++idx) {
                    const PairGeneCache& pg = act_genes[static_cast<size_t>(idx)];
                    const double y1 = pg.y1, y2 = pg.y2, S = pg.S;
                    const double ph1 = pg.ph1, ph2 = pg.ph2;
                    const double mu1 = std::max(p * S, 1e-300);
                    const double mu2 = std::max(q * S, 1e-300);
                    const double dev_pair =
                        nb_unit_dev_pre(y1, mu1, k1, ph1, pg.log_y1, pg.r1, pg.log_y1_r1) +
                        nb_unit_dev_pre(y2, mu2, k2, ph2, pg.log_y2, pg.r2, pg.log_y2_r2);
                    const double resid = q * y1 - p * y2;
                    const double abs_z = std::sqrt(std::max(dev_pair, 0.0));
                    const double z = (resid >= 0.0) ? abs_z : -abs_z;
                    const double z2 = dev_pair > 0.0 ? dev_pair : 0.0;

                    double r0 = 0.0;
                    if (z2 <= 500.0) {
                        // Exact direct-probability fast path: zero underflow for z^2 <= 500
                        // (e0 >= 5e-111, erfc <= 15.8 -> >= 1e-111), single erfc per slab, zero logs!
                        const double neg_hz2 = -0.5 * z2;
                        const double e0 = cur_pi0 * INV_SQRT_2PI * std::exp(neg_hz2);
                        double ep[8], en[8];
                        double sum_e = e0;
                        const bool z_nonneg = (resid >= 0.0);
                        if (abs_z <= 6.) {
                            double f[16];
                            grid.eval(abs_z, f);
                            for (int m = 0; m < 8; ++m) {
                                ep[m] = cur_pos[m]*f[z_nonneg ? m : m+8];
                                en[m] = cur_neg[m]*f[z_nonneg ? m+8 : m];
                                sum_e += ep[m]+en[m];
                            }
                        } else for (int m = 0; m < 8; ++m) {
                            const double base = slab_coef[m] * std::exp(neg_hz2 * inv_vt[m]);
                            const double half_erfc = 0.5 * std::erfc(abs_z * sphi_inv_sqrt2[m]);
                            const double phi_big = 1.0 - half_erfc;
                            const double phi_pos = z_nonneg ? phi_big : half_erfc;
                            const double phi_neg = z_nonneg ? half_erfc : phi_big;
                            ep[m] = cur_pos[m] * base * phi_pos;
                            en[m] = cur_neg[m] * base * phi_neg;
                            sum_e += ep[m] + en[m];
                        }
                        const double inv_sum = 1.0 / sum_e;
                        r0 = e0 * inv_sum;
                        out_sum_r0 += r0;
                        for (int m = 0; m < 8; ++m) {
                            out_sum_pos[m] += ep[m] * inv_sum;
                            out_sum_neg[m] += en[m] * inv_sum;
                        }
                    } else {
                        // Exact log-space deep-tail path for |z| > 22.36 (z^2 > 500)
                        const double l0 = log_pi0 - 0.5 * LOG_2PI - 0.5 * z2;
                        double lp[8], ln[8];
                        double max_lv = l0;
                        for (int m = 0; m < 8; ++m) {
                            const double log_base = LOG_2 - 0.5 * LOG_2PI - 0.5 * log_vt[m] - 0.5 * (z2 * inv_vt[m]);
                            double lc_pos = 0.0, lc_neg = 0.0;
                            log_norm_cdf_pair(z * sphi[m], lc_pos, lc_neg);
                            lp[m] = log_pi_pos[m] + log_base + lc_pos;
                            ln[m] = log_pi_neg[m] + log_base + lc_neg;
                            if (lp[m] > max_lv) max_lv = lp[m];
                            if (ln[m] > max_lv) max_lv = ln[m];
                        }
                        const double e0 = std::exp(l0 - max_lv);
                        double ep[8], en[8];
                        double sum_e = e0;
                        for (int m = 0; m < 8; ++m) {
                            ep[m] = std::exp(lp[m] - max_lv);
                            en[m] = std::exp(ln[m] - max_lv);
                            sum_e += ep[m] + en[m];
                        }
                        const double inv_sum = 1.0 / sum_e;
                        r0 = e0 * inv_sum;
                        out_sum_r0 += r0;
                        for (int m = 0; m < 8; ++m) {
                            out_sum_pos[m] += ep[m] * inv_sum;
                            out_sum_neg[m] += en[m] * inv_sum;
                        }
                    }

                    const double w1 = mu1 / (k1 + ph1 * mu1);
                    const double w2 = mu2 / (k2 + ph2 * mu2);
                    const double w_sum = w1 + w2;
                    const double w_pair = (w_sum > 0.0) ? ((w1 * w2) / w_sum) : 0.0;
                    const double sc_delta = w_pair * (y1 / mu1 - y2 / mu2);
                    out_curv += r0 * w_pair;
                    out_grad += r0 * sc_delta;
                }
            };

            auto update_weights = [&](
                double sum_r0,
                const double sum_pos[8],
                const double sum_neg[8],
                double& out_d_pi0
            ) -> double {
                const double inv_Ga = 1.0 / static_cast<double>(Ga);
                const double new_pi0 = std::clamp(sum_r0 * inv_Ga, 0.05, 0.999);
                double new_pos[8], new_neg[8];
                double slab_sum = 0.0;
                for (int m = 0; m < 8; ++m) {
                    new_pos[m] = std::max(sum_pos[m] * inv_Ga, 1e-6);
                    new_neg[m] = std::max(sum_neg[m] * inv_Ga, 1e-6);
                    slab_sum += new_pos[m] + new_neg[m];
                }
                const double slab_scale = (1.0 - new_pi0) / slab_sum;
                out_d_pi0 = std::abs(new_pi0 - pi0);
                double max_dpi = out_d_pi0;
                pi0 = new_pi0;
                for (int m = 0; m < 8; ++m) {
                    new_pos[m] *= slab_scale;
                    new_neg[m] *= slab_scale;
                    max_dpi = std::max(max_dpi, std::abs(new_pos[m] - pi_pos[m]));
                    max_dpi = std::max(max_dpi, std::abs(new_neg[m] - pi_neg[m]));
                    pi_pos[m] = new_pos[m];
                    pi_neg[m] = new_neg[m];
                }
                return max_dpi;
            };

            double sum_r0 = 0.0, grad = 0.0, curv = 0.0;
            double sum_pos[8] = {0}, sum_neg[8] = {0};
            bool hit_boundary = false;

            for (int it = 0; it < max_iter; ++it) {
                eval_e_step(delta, pi0, pi_pos, pi_neg, sum_r0, sum_pos, sum_neg, grad, curv);
                double d_pi0 = 0.0;
                const double max_dpi = update_weights(sum_r0, sum_pos, sum_neg, d_pi0);

                if (!(curv > 0.0) || !std::isfinite(curv) || !std::isfinite(grad)) {
                    curv = 0.0;
                    break;
                }
                const double raw_step = std::clamp(grad / curv, -1.0, 1.0);
                const double eta_cur = log_L_ratio + delta;
                const double eta_next = std::clamp(eta_cur + raw_step, -20.0, 20.0);
                const double actual_step = eta_next - eta_cur;
                delta += actual_step;

                if ((eta_next >= 20.0 - 1e-12 && grad > 0.0) ||
                    (eta_next <= -20.0 + 1e-12 && grad < 0.0)) {
                    hit_boundary = true;
                    break;
                }
                if (it >= 2 && std::abs(actual_step) < 1e-6 && d_pi0 < 1e-3 && max_dpi < 1e-2) {
                    break;
                }
            }

            // Recompute final responsibilities and working curvature AFTER the final delta update
            if (hit_boundary) {
                curv = 0.0;
            } else {
                eval_e_step(delta, pi0, pi_pos, pi_neg, sum_r0, sum_pos, sum_neg, grad, curv);
                double d_pi0_final = 0.0;
                (void)update_weights(sum_r0, sum_pos, sum_neg, d_pi0_final);
                if (!std::isfinite(curv) || curv < 0.0) curv = 0.0;
            }

            double sp = 0.0, sn = 0.0;
            for (int m = 0; m < 8; ++m) {
                sp += pi_pos[m];
                sn += pi_neg[m];
            }
            double asym = sp - sn;

            if (swapped) {
                delta = -delta;
                asym = -asym;
            }

            deltas_out[pi_idx] = delta;
            curvs_out[pi_idx] = curv;
            if (pi0_out) pi0_out[pi_idx] = pi0;
            if (asym_out) asym_out[pi_idx] = asym;
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 2. Single-Pass / Incremental Chunk-Streaming 64-Bit CSR Strata Accumulator
//    Requires canonical (deduplicated) CSR for exact cell-level Q_out second moments.
// ---------------------------------------------------------------------------
int quickmaffs_accumulate_csr_strata_f64(
    int64_t N,
    int K,
    int D,
    int64_t G,
    int64_t nnz,
    const double* data,
    const int32_t* indices,
    const int64_t* indptr,
    const int32_t* donor,
    const int32_t* stratum,
    const double* ell,
    int reset_outputs,
    int n_threads,
    double* C_out,    // (K, D, G)
    double* Q_out,    // (K, D, G)
    double* CYe_out,  // (K, D, G)
    double* L_out,    // (K, D)
    double* S2_out,   // (K, D)
    double* T3_out,   // (K, D)
    int64_t* cnt_out  // (K, D)
) {
    // Validate ALL dimensions, overflow bounds, and CSR offsets BEFORE touching outputs
    if (N < 0 || K <= 0 || D <= 0 || G <= 0 || nnz < 0 ||
        G > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        !indptr || !donor || !stratum || !ell ||
        !C_out || !Q_out || !CYe_out || !L_out || !S2_out || !T3_out || !cnt_out) {
        return -1;
    }

    const int64_t K64 = static_cast<int64_t>(K);
    const int64_t D64 = static_cast<int64_t>(D);
    if (K64 > std::numeric_limits<int64_t>::max() / D64) return -1;
    const int64_t KD = K64 * D64;
    if (KD > std::numeric_limits<int64_t>::max() / G) return -1;
    const int64_t KDG = KD * G;
    if (static_cast<uint64_t>(KDG) > std::numeric_limits<size_t>::max() / sizeof(double)) return -1;
    if (static_cast<uint64_t>(KD) > std::numeric_limits<size_t>::max() / sizeof(int64_t)) return -1;

    if (indptr[0] < 0 || indptr[0] > nnz) return -1;
    for (int64_t c = 0; c < N; ++c) {
        const int64_t start = indptr[c];
        const int64_t end = indptr[c + 1];
        if (end < start || end > nnz) return -1;
    }
    if (indptr[N] > indptr[0] && (!data || !indices)) return -1;

    // Bucket valid cells and verify count addition will not overflow int64_t
    std::vector<std::vector<int64_t>> buckets(static_cast<size_t>(KD));
    for (int64_t c = 0; c < N; ++c) {
        const int k = stratum[c];
        const int d = donor[c];
        if (k >= 0 && k < K && d >= 0 && d < D) {
            buckets[static_cast<size_t>(k) * static_cast<size_t>(D) + static_cast<size_t>(d)].push_back(c);
        }
    }
    if (!reset_outputs) {
        for (int64_t b = 0; b < KD; ++b) {
            const int64_t add_n = static_cast<int64_t>(buckets[static_cast<size_t>(b)].size());
            if (cnt_out[b] > std::numeric_limits<int64_t>::max() - add_n) {
                return -1;
            }
        }
    }

    if (reset_outputs) {
        std::memset(C_out, 0, sizeof(double) * static_cast<size_t>(KDG));
        std::memset(Q_out, 0, sizeof(double) * static_cast<size_t>(KDG));
        std::memset(CYe_out, 0, sizeof(double) * static_cast<size_t>(KDG));
        std::memset(L_out, 0, sizeof(double) * static_cast<size_t>(KD));
        std::memset(S2_out, 0, sizeof(double) * static_cast<size_t>(KD));
        std::memset(T3_out, 0, sizeof(double) * static_cast<size_t>(KD));
        std::memset(cnt_out, 0, sizeof(int64_t) * static_cast<size_t>(KD));
    }
    if (N == 0) return 0;

    [[maybe_unused]] int nt = resolve_threads(n_threads);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
#endif
    for (int64_t b = 0; b < KD; ++b) {
        const auto& cells = buckets[static_cast<size_t>(b)];
        if (cells.empty()) continue;
        double Ld = L_out[b], S2d = S2_out[b], T3d = T3_out[b];
        double* c_ptr = C_out + static_cast<size_t>(b) * static_cast<size_t>(G);
        double* q_ptr = Q_out + static_cast<size_t>(b) * static_cast<size_t>(G);
        double* cye_ptr = CYe_out + static_cast<size_t>(b) * static_cast<size_t>(G);
        for (int64_t c : cells) {
            const double ec = ell[c];
            Ld += ec;
            S2d += ec * ec;
            T3d += ec * ec * ec;
            const int64_t start = indptr[c];
            const int64_t end = indptr[c + 1];
            for (int64_t pos = start; pos < end; ++pos) {
                const int32_t g = indices[pos];
                if (g >= 0 && static_cast<int64_t>(g) < G) {
                    const double v = data[pos];
                    c_ptr[g] += v;
                    q_ptr[g] += v * v;
                    cye_ptr[g] += v * ec;
                }
            }
        }
        L_out[b] = Ld;
        S2_out[b] = S2d;
        T3_out[b] = T3d;
        cnt_out[b] += static_cast<int64_t>(cells.size());
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 3. Exact O(G * D * p^2) Block-Schur Paired 2-Pole Firth NB + Donor-CR2
//    Eliminates D donor fixed effects analytically via Schur complement AND
//    computes exact donor-level Bell-McCaffrey CR2 sandwich variance & df_eff
//    in O(D * p^2 + p^3) time with zero D x D allocation and strict
//    identifiability / separation / leverage-one gating via testable_out.
// ---------------------------------------------------------------------------
int quickmaffs_paired_schur_cr2_f64(
    int64_t D,
    int64_t G,
    int p,
    const double* Cn,        // (D, G)
    const double* Cp,        // (D, G)
    const double* Ln,        // (D,)
    const double* Lp,        // (D,)
    const double* kn,        // (D,)
    const double* kp,        // (D,)
    const double* phin,      // (D, G)
    const double* phip,      // (D, G)
    const double* X,         // (D, p) full-rank design
    const double* c_vec,     // (p,) contrast vector
    double c_huber,          // must be 0.0 (unclipped Firth NB); != 0.0 returns -2
    int max_iter,
    int n_threads,
    double* beta_out,        // (p, G)
    double* est_out,         // (G,) c^T beta_g
    double* v_model_out,     // (G,) c^T S^{-1} c
    double* v_cr2_out,       // (G,) exact Bell-McCaffrey donor CR2 sandwich variance
    double* df_bm_out,       // (G,) exact Bell-McCaffrey Satterthwaite df_eff
    int8_t* testable_out,    // (G,) 1 if identifiable/testable, 0 otherwise
    double* wpair_out,       // (D, G) optional (nullable)
    double* sinv_out,        // (G, p, p) optional (nullable)
    double* res_pair_out     // (D, G) optional (nullable): paired working residual
) {
    if (D <= p || G < 0 || p <= 0 || !Cn || !Cp || !Ln || !Lp || !kn || !kp || !phin || !phip ||
        !X || !c_vec || !beta_out || !est_out || !v_model_out || !v_cr2_out || !df_bm_out ||
        !testable_out) {
        return -1;
    }
    // Reject non-zero c_huber explicitly so uncentred Huber clipping can never silently run
    if (!(c_huber == 0.0)) {
        return -2;
    }
    if (G == 0) return 0;
    if (max_iter <= 0) max_iter = 25;

    const size_t Ds = static_cast<size_t>(D);
    const size_t Gs = static_cast<size_t>(G);
    const size_t ps = static_cast<size_t>(p);
    if (ps > std::numeric_limits<size_t>::max() / ps) return -1;
    const size_t p2 = ps * ps;
    if (Ds > std::numeric_limits<size_t>::max() / ps) return -1;
    if (Ds > std::numeric_limits<size_t>::max() / Gs) return -1;
    if (Gs > std::numeric_limits<size_t>::max() / p2) return -1;

    // Normalize contrast vector upfront for exact contrast-scale invariance
    double c_norm_sq = 0.0;
    for (size_t i = 0; i < ps; ++i) {
        if (!std::isfinite(c_vec[i])) return -1;
        c_norm_sq += c_vec[i] * c_vec[i];
    }
    const double c_norm = std::sqrt(c_norm_sq);
    if (!(c_norm > 0.0) || !std::isfinite(c_norm)) return -1;
    std::vector<double> c_unit(ps);
    for (size_t i = 0; i < ps; ++i) {
        c_unit[i] = c_vec[i] / c_norm;
    }

    // Identify donors with valid positive exposures on BOTH poles
    std::vector<uint8_t> exp_ok(Ds, 0);
    std::vector<double> logLn(Ds, 0.0);
    std::vector<double> logLp(Ds, 0.0);
    int64_t n_exp_donors = 0;
    std::vector<double> XtX(p2, 0.0);
    std::vector<double> XtX_inv(p2, 0.0);

    for (size_t d = 0; d < Ds; ++d) {
        const bool ok_d = std::isfinite(Ln[d]) && Ln[d] > 0.0 &&
                          std::isfinite(Lp[d]) && Lp[d] > 0.0 &&
                          std::isfinite(kn[d]) && kn[d] > 0.0 &&
                          std::isfinite(kp[d]) && kp[d] > 0.0;
        if (ok_d) {
            exp_ok[d] = 1;
            logLn[d] = std::log(Ln[d]);
            logLp[d] = std::log(Lp[d]);
            ++n_exp_donors;
            for (size_t i = 0; i < ps; ++i) {
                for (size_t j = 0; j < ps; ++j) {
                    XtX[i * ps + j] += X[d * ps + i] * X[d * ps + j];
                }
            }
        }
    }

    double dummy_ld = 0.0;
    const bool design_ok = (n_exp_donors > p) && invert_sym_pd(p, XtX.data(), XtX_inv.data(), dummy_ld);
    const double qnan = std::numeric_limits<double>::quiet_NaN();

    if (!design_ok) {
        for (size_t g = 0; g < Gs; ++g) {
            testable_out[g] = 0;
            est_out[g] = 0.0;
            v_model_out[g] = qnan;
            v_cr2_out[g] = qnan;
            df_bm_out[g] = qnan;
            for (size_t i = 0; i < ps; ++i) {
                beta_out[i * Gs + g] = 0.0;
            }
            if (wpair_out) {
                for (size_t d = 0; d < Ds; ++d) wpair_out[d * Gs + g] = 0.0;
            }
            if (res_pair_out) {
                for (size_t d = 0; d < Ds; ++d) res_pair_out[d * Gs + g] = 0.0;
            }
            if (sinv_out) {
                const size_t sbase = g * p2;
                for (size_t idx = 0; idx < p2; ++idx) sinv_out[sbase + idx] = qnan;
            }
        }
        return 0;
    }

    [[maybe_unused]] int nt = resolve_threads(n_threads);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        std::vector<uint8_t> active_donor(Ds);
        std::vector<double> alpha(Ds);
        std::vector<double> ydiff(Ds);
        std::vector<double> beta(ps);
        std::vector<double> mn(Ds), mp(Ds);
        std::vector<double> wn(Ds), wp(Ds);
        std::vector<double> wpair(Ds), A_dd(Ds);
        std::vector<double> S_mat(p2), S_inv(p2);
        std::vector<double> S_nz(p2), S_nz_inv(p2);
        std::vector<double> K_mat(p2), SK_mat(p2);
        std::vector<double> grad_a(Ds), step_a(Ds);
        std::vector<double> grad_b(ps), rhs(ps), step_b(ps);
        std::vector<double> Sinv_c(ps);
        std::vector<double> a_vec(Ds), h_vec(Ds);
        std::vector<double> q2_vec(Ds), u_donor(Ds);

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t g_i = 0; g_i < G; ++g_i) {
            const size_t g = static_cast<size_t>(g_i);
            auto mark_untestable = [&]() {
                testable_out[g] = 0;
                est_out[g] = 0.0;
                v_model_out[g] = qnan;
                v_cr2_out[g] = qnan;
                df_bm_out[g] = qnan;
                for (size_t i = 0; i < ps; ++i) {
                    beta_out[i * Gs + g] = 0.0;
                }
                if (wpair_out) {
                    for (size_t d = 0; d < Ds; ++d) wpair_out[d * Gs + g] = 0.0;
                }
                if (res_pair_out) {
                    for (size_t d = 0; d < Ds; ++d) res_pair_out[d * Gs + g] = 0.0;
                }
                if (sinv_out) {
                    const size_t sbase = g * p2;
                    for (size_t idx = 0; idx < p2; ++idx) sinv_out[sbase + idx] = qnan;
                }
            };

            // Pre-fit identifiability, empty-pair exclusion (Cn+Cp > 0) & pole-separation gate
            double tot_n = 0.0, tot_p = 0.0;
            int64_t n_active_donors = 0;
            bool bad_input = false;
            std::fill(S_nz.begin(), S_nz.end(), 0.0);

            for (size_t d = 0; d < Ds; ++d) {
                active_donor[d] = 0;
                alpha[d] = 0.0;
                ydiff[d] = 0.0;
                if (!exp_ok[d]) continue;

                const double cn = Cn[d * Gs + g];
                const double cp = Cp[d * Gs + g];
                if (!std::isfinite(cn) || !std::isfinite(cp) || cn < 0.0 || cp < 0.0) {
                    bad_input = true;
                    break;
                }
                tot_n += cn;
                tot_p += cp;
                if (cn + cp > 0.0) {
                    active_donor[d] = 1;
                    ++n_active_donors;
                    for (size_t i = 0; i < ps; ++i) {
                        for (size_t j = 0; j <= i; ++j) {
                            S_nz[i * ps + j] += X[d * ps + i] * X[d * ps + j];
                        }
                    }
                    const double yn = std::log(cn + 0.5 * kn[d]) - logLn[d];
                    const double yp = std::log(cp + 0.5 * kp[d]) - logLp[d];
                    alpha[d] = yn;
                    ydiff[d] = yp - yn;
                }
            }
            for (size_t i = 0; i < ps; ++i) {
                for (size_t j = 0; j < i; ++j) {
                    S_nz[j * ps + i] = S_nz[i * ps + j];
                }
            }

            double ld_nz = 0.0;
            if (bad_input || tot_n <= 0.0 || tot_p <= 0.0 || n_active_donors < p + 1 ||
                !invert_sym_pd(p, S_nz.data(), S_nz_inv.data(), ld_nz)) {
                mark_untestable();
                continue;
            }

            for (size_t i = 0; i < ps; ++i) {
                double s = 0.0;
                for (size_t d = 0; d < Ds; ++d) {
                    if (active_donor[d]) {
                        s += X[d * ps + i] * ydiff[d];
                    }
                }
                rhs[i] = s;
            }
            for (size_t i = 0; i < ps; ++i) {
                double s = 0.0;
                for (size_t j = 0; j < ps; ++j) {
                    s += S_nz_inv[i * ps + j] * rhs[j];
                }
                beta[i] = s;
            }

            double ld_S = 0.0;
            bool fit_ok = true;
            bool converged = false;
            double last_d_beta = std::numeric_limits<double>::infinity();
            double last_d_alpha = std::numeric_limits<double>::infinity();

            for (int it = 0; it < max_iter; ++it) {
                std::fill(S_mat.begin(), S_mat.end(), 0.0);
                for (size_t d = 0; d < Ds; ++d) {
                    if (!active_donor[d]) {
                        mn[d] = 0.0;
                        mp[d] = 0.0;
                        wn[d] = 0.0;
                        wp[d] = 0.0;
                        A_dd[d] = 0.0;
                        wpair[d] = 0.0;
                        continue;
                    }
                    double xb = 0.0;
                    for (size_t i = 0; i < ps; ++i) xb += X[d * ps + i] * beta[i];
                    const double eta_n = std::clamp(logLn[d] + alpha[d], -25.0, 25.0);
                    const double eta_p = std::clamp(logLp[d] + alpha[d] + xb, -25.0, 25.0);
                    const double m_n = std::exp(eta_n);
                    const double m_p = std::exp(eta_p);
                    mn[d] = m_n;
                    mp[d] = m_p;
                    const double phn = (std::isfinite(phin[d * Gs + g]) && phin[d * Gs + g] > 0.0) ? phin[d * Gs + g] : 0.0;
                    const double php = (std::isfinite(phip[d * Gs + g]) && phip[d * Gs + g] > 0.0) ? phip[d * Gs + g] : 0.0;
                    const double dn = kn[d] + phn * m_n;
                    const double dp = kp[d] + php * m_p;
                    const double w_n = m_n / dn;
                    const double w_p = m_p / dp;
                    wn[d] = w_n;
                    wp[d] = w_p;
                    const double ad = w_n + w_p;
                    A_dd[d] = ad;
                    const double wpr = (ad > 0.0) ? ((w_n * w_p) / ad) : 0.0;
                    wpair[d] = wpr;
                    for (size_t i = 0; i < ps; ++i) {
                        const double xi = X[d * ps + i] * wpr;
                        for (size_t j = 0; j <= i; ++j) {
                            S_mat[i * ps + j] += xi * X[d * ps + j];
                        }
                    }
                }
                for (size_t i = 0; i < ps; ++i) {
                    for (size_t j = 0; j < i; ++j) {
                        S_mat[j * ps + i] = S_mat[i * ps + j];
                    }
                }
                if (!invert_sym_pd(p, S_mat.data(), S_inv.data(), ld_S)) {
                    fit_ok = false;
                    break;
                }

                std::fill(grad_b.begin(), grad_b.end(), 0.0);
                for (size_t d = 0; d < Ds; ++d) {
                    if (!active_donor[d] || !(A_dd[d] > 0.0)) {
                        grad_a[d] = 0.0;
                        continue;
                    }
                    double qf = 0.0;
                    for (size_t i = 0; i < ps; ++i) {
                        double tmp = 0.0;
                        for (size_t j = 0; j < ps; ++j) tmp += S_inv[i * ps + j] * X[d * ps + j];
                        qf += X[d * ps + i] * tmp;
                    }
                    const double rn = wn[d] / A_dd[d];
                    const double rp = wp[d] / A_dd[d];
                    const double h_n = std::clamp(rn + wpair[d] * rp * qf, 0.0, 1.0);
                    const double h_p = std::clamp(rp + wpair[d] * rn * qf, 0.0, 1.0);

                    const double m_n = mn[d];
                    const double m_p = mp[d];
                    const double phn = (std::isfinite(phin[d * Gs + g]) && phin[d * Gs + g] > 0.0) ? phin[d * Gs + g] : 0.0;
                    const double php = (std::isfinite(phip[d * Gs + g]) && phip[d * Gs + g] > 0.0) ? phip[d * Gs + g] : 0.0;
                    const double dn = kn[d] + phn * m_n;
                    const double dp = kp[d] + php * m_p;

                    const double sc_n = (Cn[d * Gs + g] - m_n) / dn + 0.5 * h_n * (kn[d] / dn);
                    const double sc_p = (Cp[d * Gs + g] - m_p) / dp + 0.5 * h_p * (kp[d] / dp);

                    grad_a[d] = sc_n + sc_p;
                    const double eff_sc = rn * sc_p - rp * sc_n;
                    for (size_t i = 0; i < ps; ++i) grad_b[i] += X[d * ps + i] * eff_sc;
                }

                double max_s = 0.0;
                for (size_t i = 0; i < ps; ++i) {
                    double s = 0.0;
                    for (size_t j = 0; j < ps; ++j) s += S_inv[i * ps + j] * grad_b[j];
                    step_b[i] = s;
                    max_s = std::max(max_s, std::abs(s));
                }
                double max_a = 0.0;
                for (size_t d = 0; d < Ds; ++d) {
                    if (!active_donor[d] || !(A_dd[d] > 0.0)) {
                        step_a[d] = 0.0;
                        continue;
                    }
                    double xb_s = 0.0;
                    for (size_t i = 0; i < ps; ++i) xb_s += X[d * ps + i] * step_b[i];
                    const double sa = (grad_a[d] - wp[d] * xb_s) / A_dd[d];
                    step_a[d] = sa;
                    max_a = std::max(max_a, std::abs(sa));
                }
                const double m_tot = std::max(max_s, max_a);
                if (!std::isfinite(m_tot)) {
                    fit_ok = false;
                    break;
                }
                const double damp = (m_tot > 2.0) ? (2.0 / m_tot) : 1.0;
                for (size_t i = 0; i < ps; ++i) beta[i] += step_b[i] * damp;
                for (size_t d = 0; d < Ds; ++d) {
                    if (active_donor[d]) {
                        alpha[d] += step_a[d] * damp;
                    }
                }
                last_d_beta = max_s * damp;
                last_d_alpha = max_a * damp;
                if (last_d_beta < 1e-8 && last_d_alpha < 1e-8) {
                    converged = true;
                    break;
                }
            }

            if (!fit_ok) {
                mark_untestable();
                continue;
            }
            // Require BOTH beta and alpha convergence (reject partial convergence e.g. max_iter=1)
            if (!converged) {
                if (!std::isfinite(last_d_beta) || !std::isfinite(last_d_alpha) ||
                    last_d_beta >= 1e-6 || last_d_alpha >= 1e-6) {
                    mark_untestable();
                    continue;
                }
            }

            // Final pass: Schur S_inv, exact unclipped leverages, donor profile scores, CR2 & df_bm
            std::fill(S_mat.begin(), S_mat.end(), 0.0);
            bool hit_eta_clamp = false;
            for (size_t d = 0; d < Ds; ++d) {
                if (!active_donor[d]) {
                    mn[d] = 0.0;
                    mp[d] = 0.0;
                    wn[d] = 0.0;
                    wp[d] = 0.0;
                    A_dd[d] = 0.0;
                    wpair[d] = 0.0;
                    continue;
                }
                double xb = 0.0;
                for (size_t i = 0; i < ps; ++i) xb += X[d * ps + i] * beta[i];
                const double raw_eta_n = logLn[d] + alpha[d];
                const double raw_eta_p = logLp[d] + alpha[d] + xb;
                if (!std::isfinite(raw_eta_n) || !std::isfinite(raw_eta_p) ||
                    std::abs(raw_eta_n) >= 24.99 || std::abs(raw_eta_p) >= 24.99) {
                    hit_eta_clamp = true;
                    break;
                }
                const double m_n = std::exp(raw_eta_n);
                const double m_p = std::exp(raw_eta_p);
                mn[d] = m_n;
                mp[d] = m_p;
                const double phn = (std::isfinite(phin[d * Gs + g]) && phin[d * Gs + g] > 0.0) ? phin[d * Gs + g] : 0.0;
                const double php = (std::isfinite(phip[d * Gs + g]) && phip[d * Gs + g] > 0.0) ? phip[d * Gs + g] : 0.0;
                const double dn = kn[d] + phn * m_n;
                const double dp = kp[d] + php * m_p;
                const double w_n = m_n / dn;
                const double w_p = m_p / dp;
                wn[d] = w_n;
                wp[d] = w_p;
                const double ad = w_n + w_p;
                A_dd[d] = ad;
                const double wpr = (ad > 0.0) ? ((w_n * w_p) / ad) : 0.0;
                wpair[d] = wpr;

                for (size_t i = 0; i < ps; ++i) {
                    const double xi = X[d * ps + i] * wpr;
                    for (size_t j = 0; j <= i; ++j) {
                        S_mat[i * ps + j] += xi * X[d * ps + j];
                    }
                }
            }
            if (hit_eta_clamp) {
                mark_untestable();
                continue;
            }
            for (size_t i = 0; i < ps; ++i) {
                for (size_t j = 0; j < i; ++j) {
                    S_mat[j * ps + i] = S_mat[i * ps + j];
                }
            }
            if (!invert_sym_pd(p, S_mat.data(), S_inv.data(), ld_S)) {
                mark_untestable();
                continue;
            }

            for (size_t i = 0; i < ps; ++i) {
                double s = 0.0;
                for (size_t j = 0; j < ps; ++j) s += S_inv[i * ps + j] * c_unit[j];
                Sinv_c[i] = s;
            }
            double v_model_unit = 0.0;
            for (size_t i = 0; i < ps; ++i) v_model_unit += c_unit[i] * Sinv_c[i];
            if (!(v_model_unit > 0.0) || !std::isfinite(v_model_unit)) {
                mark_untestable();
                continue;
            }

            // Compute exact unclipped donor leverages h_d and contrast projections a_d
            double max_a = 0.0;
            for (size_t d = 0; d < Ds; ++d) {
                if (!active_donor[d] || !(wpair[d] > 0.0)) {
                    a_vec[d] = 0.0;
                    h_vec[d] = 0.0;
                    continue;
                }
                double qf = 0.0;
                for (size_t i = 0; i < ps; ++i) {
                    double tmp = 0.0;
                    for (size_t j = 0; j < ps; ++j) tmp += S_inv[i * ps + j] * X[d * ps + j];
                    qf += X[d * ps + i] * tmp;
                }
                h_vec[d] = wpair[d] * qf;
                double a_d = 0.0;
                for (size_t i = 0; i < ps; ++i) a_d += Sinv_c[i] * X[d * ps + i];
                a_vec[d] = a_d;
                if (std::abs(a_d) > max_a) max_a = std::abs(a_d);
            }
            if (!(max_a > 0.0) || !std::isfinite(max_a)) {
                mark_untestable();
                continue;
            }

            // Check strict leverage-one identifiability AND exact covariate-invariant separation
            bool unsupported_leverage = false;
            bool has_supp = false;
            for (size_t d = 0; d < Ds; ++d) {
                if (!active_donor[d] || !(wpair[d] > 0.0)) continue;
                const double a_d = a_vec[d];
                if (std::abs(a_d) > 1e-12 * max_a) {
                    has_supp = true;
                    const double hd = h_vec[d];
                    if (!std::isfinite(hd) || hd >= 1.0 - 1e-6 || hd < -1e-6) {
                        unsupported_leverage = true;
                        break;
                    }
                }
            }
            const bool separated = (!has_supp) || unsupported_leverage
                || is_paired_contrast_separated(Ds, ps, Gs, g, X, Cn, Cp, active_donor, wpair, c_unit);
            if (separated) {
                mark_untestable();
                continue;
            }

            // Exact donor-level Bell-McCaffrey CR2 sandwich variance & scale-invariant df_bm
            double v_cr2_unit = 0.0;
            double trG = 0.0;
            for (size_t d = 0; d < Ds; ++d) {
                if (!active_donor[d] || !(wpair[d] > 0.0)) {
                    q2_vec[d] = 0.0;
                    u_donor[d] = 0.0;
                    continue;
                }
                const double a_d = a_vec[d];
                if (std::abs(a_d) <= 1e-12 * max_a) {
                    q2_vec[d] = 0.0;
                    u_donor[d] = 0.0;
                    continue;
                }
                const double wpr = wpair[d];
                const double hd = std::max(h_vec[d], 0.0);
                const double one_m_h = 1.0 - hd; // strictly > 1e-6 by gate above

                const double rn = wn[d] / A_dd[d];
                const double rp = wp[d] / A_dd[d];
                const double h_n = std::clamp(rn + rp * hd, 0.0, 1.0);
                const double h_p = std::clamp(rp + rn * hd, 0.0, 1.0);
                const double m_n = mn[d];
                const double m_p = mp[d];
                const double phn = (std::isfinite(phin[d * Gs + g]) && phin[d * Gs + g] > 0.0) ? phin[d * Gs + g] : 0.0;
                const double php = (std::isfinite(phip[d * Gs + g]) && phip[d * Gs + g] > 0.0) ? phip[d * Gs + g] : 0.0;
                const double dn = kn[d] + phn * m_n;
                const double dp = kp[d] + php * m_p;

                const double sc_n = (Cn[d * Gs + g] - m_n) / dn + 0.5 * h_n * (kn[d] / dn);
                const double sc_p = (Cp[d * Gs + g] - m_p) / dp + 0.5 * h_p * (kp[d] / dp);
                const double ud = rn * sc_p - rp * sc_n;
                u_donor[d] = ud;

                v_cr2_unit += (a_d * a_d * ud * ud) / one_m_h;

                const double q2 = (a_d * a_d * wpr) / one_m_h;
                q2_vec[d] = q2;
                trG += q2 * one_m_h;
            }
            if (!(trG > 0.0) || !std::isfinite(trG) || !std::isfinite(v_cr2_unit) ||
                !(v_cr2_unit > 1e-10 * v_model_unit)) {
                mark_untestable();
                continue;
            }

            // Normalize q2 by trG so tr(G_tilde) = 1.0 identically (zero absolute floor distortion)
            const double inv_trG = 1.0 / trG;
            double sum_qt4 = 0.0;
            double sum_h_qt4 = 0.0;
            std::fill(K_mat.begin(), K_mat.end(), 0.0);

            for (size_t d = 0; d < Ds; ++d) {
                const double qt2 = q2_vec[d] * inv_trG;
                if (!(qt2 > 0.0)) continue;
                const double wpr = wpair[d];
                const double hd = std::max(h_vec[d], 0.0);
                const double qt4 = qt2 * qt2;
                sum_qt4 += qt4;
                sum_h_qt4 += hd * qt4;

                const double wk = wpr * qt2;
                for (size_t i = 0; i < ps; ++i) {
                    const double xi = X[d * ps + i] * wk;
                    for (size_t j = 0; j <= i; ++j) {
                        K_mat[i * ps + j] += xi * X[d * ps + j];
                    }
                }
            }
            for (size_t i = 0; i < ps; ++i) {
                for (size_t j = 0; j < i; ++j) {
                    K_mat[j * ps + i] = K_mat[i * ps + j];
                }
            }
            for (size_t i = 0; i < ps; ++i) {
                for (size_t j = 0; j < ps; ++j) {
                    double s = 0.0;
                    for (size_t k_i = 0; k_i < ps; ++k_i) {
                        s += S_inv[i * ps + k_i] * K_mat[k_i * ps + j];
                    }
                    SK_mat[i * ps + j] = s;
                }
            }
            double tr_SK2 = 0.0;
            for (size_t i = 0; i < ps; ++i) {
                for (size_t j = 0; j < ps; ++j) {
                    tr_SK2 += SK_mat[i * ps + j] * SK_mat[j * ps + i];
                }
            }
            const double trGt2 = sum_qt4 - 2.0 * sum_h_qt4 + tr_SK2;
            if (!(trGt2 > 0.0) || !std::isfinite(trGt2)) {
                mark_untestable();
                continue;
            }
            const double df_bm_raw = 1.0 / trGt2;
            if (!std::isfinite(df_bm_raw) || df_bm_raw < 1.0 - 1e-9) {
                mark_untestable();
                continue;
            }
            const double df_bm = std::clamp(df_bm_raw, 1.0, static_cast<double>(n_active_donors - p));

            double est_unit = 0.0;
            for (size_t i = 0; i < ps; ++i) {
                est_unit += c_unit[i] * beta[i];
                beta_out[i * Gs + g] = beta[i];
            }
            if (wpair_out) {
                for (size_t d = 0; d < Ds; ++d) wpair_out[d * Gs + g] = wpair[d];
            }
            if (res_pair_out) {
                for (size_t d = 0; d < Ds; ++d) {
                    if (active_donor[d] && mn[d] > 0.0 && mp[d] > 0.0) {
                        res_pair_out[d * Gs + g] = (Cp[d * Gs + g] - mp[d]) / mp[d]
                                                 - (Cn[d * Gs + g] - mn[d]) / mn[d];
                    } else {
                        res_pair_out[d * Gs + g] = 0.0;
                    }
                }
            }
            if (sinv_out) {
                const size_t sbase = g * p2;
                for (size_t idx = 0; idx < p2; ++idx) sinv_out[sbase + idx] = S_inv[idx];
            }

            const double c_norm2 = c_norm * c_norm;
            testable_out[g] = 1;
            est_out[g] = est_unit * c_norm;
            v_model_out[g] = v_model_unit * c_norm2;
            v_cr2_out[g] = std::max(v_cr2_unit * c_norm2, 0.0);
            df_bm_out[g] = df_bm;
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 4. Asymmetric Unimodal Scale-Mixture NPMLE EM Shrinkage
//    Gaussian likelihoods with half-normal slabs (using Student-t-equivalent
//    effective SEs from Python), exact log-space log_ndtr + log-sum-exp E-step,
//    exact (N_j + 1_{j=0}) / (n_valid + 1) M-step, and cancellation-free
//    continued-fraction truncated-normal posterior mean & centred variance.
// ---------------------------------------------------------------------------
int quickmaffs_asymmetric_ash_em_f64(
    int64_t n_valid,
    int K,
    const double* bv,       // (n_valid,)
    const double* se_eff,   // (n_valid,)
    const double* w_grid,   // (K,)
    int max_iter,
    double tol,
    int n_threads,
    double* post_mean_out,  // (n_valid,)
    double* post_sd_out,    // (n_valid,)
    double* lfsr_out        // (n_valid,)
) {
    if (n_valid <= 0 || K <= 0 || !bv || !se_eff || !w_grid || !post_mean_out || !post_sd_out || !lfsr_out) {
        return -1;
    }
    for (int k = 0; k < K; ++k) {
        if (!std::isfinite(w_grid[k]) || !(w_grid[k] > 0.0)) return -1;
    }
    for (int64_t i = 0; i < n_valid; ++i) {
        if (!std::isfinite(bv[i]) || !std::isfinite(se_eff[i]) || !(se_eff[i] > 0.0)) return -1;
    }
    if (K > (std::numeric_limits<int>::max() - 1) / 2) return -1;
    if (max_iter <= 0) max_iter = 400;
    if (tol <= 0.0) tol = 1e-7;
    const size_t Ks = static_cast<size_t>(K);
    const size_t Ms = 1 + 2 * Ks;
    const size_t Ns = static_cast<size_t>(n_valid);
    if (Ns > std::numeric_limits<size_t>::max() / Ms) return -1;

    // Precompute exact log-likelihood matrix logL_mat AND row-scaled L_scaled = exp(logL - max_row)
    // using scale-normalized std::hypot arithmetic (zero overflow/underflow even at 1e160 or 1e-160).
    std::vector<double> logL_mat(Ns * Ms);
    std::vector<double> L_scaled(Ns * Ms);
    [[maybe_unused]] int nt = resolve_threads(n_threads);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int64_t i_i = 0; i_i < n_valid; ++i_i) {
        const size_t i = static_cast<size_t>(i_i);
        const double b = bv[i];
        const double s = se_eff[i];
        double* row = logL_mat.data() + i * Ms;
        double* srow = L_scaled.data() + i * Ms;
        const double z0 = b / s;
        row[0] = -0.5 * LOG_2PI - std::log(s) - 0.5 * z0 * z0;
        double max_r = row[0];
        for (size_t k = 0; k < Ks; ++k) {
            const double wk = w_grid[k];
            const double sd_tot = std::hypot(s, wk);
            const double b_over_sd = b / sd_tot;
            const double w_over_sd = wk / sd_tot;
            const double s_over_sd = s / sd_tot;
            const double log_base = LOG_2 - 0.5 * LOG_2PI - std::log(sd_tot) - 0.5 * (b_over_sd * b_over_sd);
            const double arg = (b == 0.0) ? 0.0 : ((b_over_sd * w_over_sd) / s_over_sd);
            double lc_pos = 0.0, lc_neg = 0.0;
            log_norm_cdf_pair(arg, lc_pos, lc_neg);
            const double lp = log_base + lc_pos;
            const double ln = log_base + lc_neg;
            row[1 + k] = lp;
            row[1 + Ks + k] = ln;
            if (lp > max_r) max_r = lp;
            if (ln > max_r) max_r = ln;
        }
        for (size_t m = 0; m < Ms; ++m) {
            const double d = row[m] - max_r;
            srow[m] = (d > -700.0) ? std::exp(d) : 0.0;
        }
    }

    std::vector<double> pi(Ms, 0.5 / static_cast<double>(2 * Ks));
    pi[0] = 0.5;
    std::vector<double> log_pi(Ms, 0.0);
    std::vector<double> pi_sum(Ms, 0.0);
    // Avoid OpenMP barrier spin dominating cheap per-iter FMA sweeps on <= 64k genes
    const int max_em_t = (n_valid < 8192) ? 1 : ((n_valid < 65536) ? 4 : nt);
    [[maybe_unused]] const int nt_em = std::max(1, std::min(nt, max_em_t));
    if (static_cast<size_t>(nt_em) > std::numeric_limits<size_t>::max() / Ms) return -1;
    std::vector<double> thread_sums(static_cast<size_t>(nt_em) * Ms, 0.0);
    const double neg_inf = -std::numeric_limits<double>::infinity();
    const double denom_n = static_cast<double>(n_valid) + 1.0;

    bool converged = false;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt_em)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double* local_sum = thread_sums.data() + static_cast<size_t>(tid) * Ms;
        std::vector<double> lw(Ms);

        for (int it = 0; it < max_iter; ++it) {
#ifdef _OPENMP
            #pragma omp single
#endif
            {
                for (size_t m = 0; m < Ms; ++m) {
                    log_pi[m] = (pi[m] > 0.0) ? std::log(pi[m]) : neg_inf;
                }
            }
            std::fill(local_sum, local_sum + Ms, 0.0);
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int64_t i_i = 0; i_i < n_valid; ++i_i) {
                const size_t i = static_cast<size_t>(i_i);
                const double* srow = L_scaled.data() + i * Ms;
                double sum_p = 0.0;
                for (size_t m = 0; m < Ms; ++m) {
                    const double p_m = srow[m] * pi[m];
                    lw[m] = p_m;
                    sum_p += p_m;
                }
                if (sum_p > 1e-280) {
                    const double inv_sum = 1.0 / sum_p;
                    for (size_t m = 0; m < Ms; ++m) {
                        local_sum[m] += lw[m] * inv_sum;
                    }
                } else {
                    // Exact log-sum-exp fallback for ultra-extreme weight depletion
                    const double* row = logL_mat.data() + i * Ms;
                    double max_lv = neg_inf;
                    for (size_t m = 0; m < Ms; ++m) {
                        const double v = row[m] + log_pi[m];
                        lw[m] = v;
                        if (v > max_lv) max_lv = v;
                    }
                    double sum_e = 0.0;
                    for (size_t m = 0; m < Ms; ++m) {
                        const double e = (lw[m] > neg_inf) ? std::exp(lw[m] - max_lv) : 0.0;
                        lw[m] = e;
                        sum_e += e;
                    }
                    const double inv_sum = 1.0 / sum_e;
                    for (size_t m = 0; m < Ms; ++m) {
                        local_sum[m] += lw[m] * inv_sum;
                    }
                }
            }
#ifdef _OPENMP
            #pragma omp single
#endif
            {
                std::fill(pi_sum.begin(), pi_sum.end(), 0.0);
                for (int t = 0; t < nt_em; ++t) {
                    const double* ls = thread_sums.data() + static_cast<size_t>(t) * Ms;
                    for (size_t m = 0; m < Ms; ++m) pi_sum[m] += ls[m];
                }
                double max_diff = 0.0;
                for (size_t m = 0; m < Ms; ++m) {
                    const double val = (pi_sum[m] + (m == 0 ? 1.0 : 0.0)) / denom_n;
                    max_diff = std::max(max_diff, std::abs(val - pi[m]));
                    pi[m] = val;
                }
                converged = (max_diff < tol);
            }
            if (converged) break;
        }
    }

    for (size_t m = 0; m < Ms; ++m) {
        log_pi[m] = (pi[m] > 0.0) ? std::log(pi[m]) : neg_inf;
    }

    // Exact log-sum-exp posterior means, scale-factored centred Law-of-Total-Variance SDs, and LFSR
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
        std::vector<double> w_post(Ms);
        std::vector<double> tau_buf(Ks);
        std::vector<double> mp_buf(Ks), vp_std_buf(Ks);
        std::vector<double> mn_buf(Ks), vn_std_buf(Ks);

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int64_t i_i = 0; i_i < n_valid; ++i_i) {
            const size_t i = static_cast<size_t>(i_i);
            const double b = bv[i];
            const double s = se_eff[i];
            const double* row = logL_mat.data() + i * Ms;

            double max_lv = neg_inf;
            for (size_t m = 0; m < Ms; ++m) {
                const double v = row[m] + log_pi[m];
                w_post[m] = v;
                if (v > max_lv) max_lv = v;
            }
            double sum_e = 0.0;
            for (size_t m = 0; m < Ms; ++m) {
                const double e = (w_post[m] > neg_inf) ? std::exp(w_post[m] - max_lv) : 0.0;
                w_post[m] = e;
                sum_e += e;
            }
            const double inv_sum = 1.0 / sum_e;
            for (size_t m = 0; m < Ms; ++m) {
                w_post[m] *= inv_sum;
            }

            const double w0 = w_post[0];
            double sum_wp = 0.0, sum_wn = 0.0;
            double pm = 0.0;
            double scale = 0.0;

            for (size_t k = 0; k < Ks; ++k) {
                const double wp = w_post[1 + k];
                const double wn = w_post[1 + Ks + k];
                sum_wp += wp;
                sum_wn += wn;

                const double wk = w_grid[k];
                const double sd_tot = std::hypot(s, wk);
                const double w_over_sd = wk / sd_tot;
                const double s_over_sd = s / sd_tot;
                const double tau_k = s * w_over_sd;
                const double alpha_p = (b == 0.0) ? 0.0 : (((b / sd_tot) * w_over_sd) / s_over_sd);

                double mp_std = 0.0, vp_std = 0.0, mn_std = 0.0, vn_std = 0.0;
                trunc_norm_pos_moments(alpha_p, mp_std, vp_std);
                trunc_norm_pos_moments(-alpha_p, mn_std, vn_std);

                const double mp = (alpha_p >= 38.0) ? (b * w_over_sd * w_over_sd) : (tau_k * mp_std);
                const double mn = (-alpha_p >= 38.0) ? (b * w_over_sd * w_over_sd) : (-tau_k * mn_std);
                tau_buf[k] = tau_k;
                mp_buf[k] = mp;
                mn_buf[k] = mn;
                vp_std_buf[k] = vp_std;
                vn_std_buf[k] = vn_std;

                pm += wp * mp + wn * mn;
                if (tau_k > scale) scale = tau_k;
                if (std::abs(mp) > scale) scale = std::abs(mp);
                if (std::abs(mn) > scale) scale = std::abs(mn);
            }
            if (std::abs(pm) > scale) scale = std::abs(pm);

            // Scale-factored centred Law of Total Variance (zero overflow at 1e160, zero underflow at 1e-160)
            double post_sd = 0.0;
            if (scale > 0.0 && std::isfinite(scale)) {
                const double inv_sc = 1.0 / scale;
                const double pm_s = pm * inv_sc;
                double pvar_s = w0 * (pm_s * pm_s);
                for (size_t k = 0; k < Ks; ++k) {
                    const double wp = w_post[1 + k];
                    const double wn = w_post[1 + Ks + k];
                    const double tau_s = tau_buf[k] * inv_sc;
                    const double tau_s2 = tau_s * tau_s;
                    const double dp_s = (mp_buf[k] - pm) * inv_sc;
                    const double dn_s = (mn_buf[k] - pm) * inv_sc;
                    pvar_s += wp * (tau_s2 * vp_std_buf[k] + dp_s * dp_s);
                    pvar_s += wn * (tau_s2 * vn_std_buf[k] + dn_s * dn_s);
                }
                post_sd = scale * std::sqrt(std::max(pvar_s, 0.0));
            }

            post_mean_out[i] = pm;
            post_sd_out[i] = post_sd;
            lfsr_out[i] = std::clamp(w0 + std::min(sum_wn, sum_wp), 0.0, 1.0);
        }
    }
    return 0;
}

} // extern "C"

// Stage B. Accumulate sufficient statistics during EM, materialise responsibilities
// only for the final likelihood/curvature evaluations. Seven signed slabs.
extern "C" int quickmaffs_stage_b(
    int64_t n, const double* b, const double* se, const double* precision,
    const double* variances, int iterations, double* state, double* resp
) {
    constexpr int k = 7, width = 1 + 2*k;
    if (n <= 0 || !b || !se || !precision || !variances || !state ||
        iterations < 0 || (!iterations && !resp)) return -1;
    double scale[k], slope[k], half_inv[k];
    for (int j = 0; j < k; ++j) {
        const double v = 1. + variances[j];
        scale[j] = 2. * INV_SQRT_2PI / std::sqrt(v);
        slope[j] = std::sqrt(variances[j]/v);
        half_inv[j] = .5/v;
    }
    static const SlabGrid grid;
    bool standard = true;
    for (int j = 0; j < k; ++j) standard &= variances[j] == (1 << (2*j));
    double& delta = state[0];
    double* pi = state + 1;
    for (int it = 0; it < std::max(iterations, 1); ++it) {
        double sums[width] = {}, info = 0, score = 0, ll = 0;
        for (int64_t i = 0; i < n; ++i) {
            const double z = (b[i]+delta)/se[i], zz = z*z;
            double r[width];
            r[0] = std::max(pi[0],1e-300)*INV_SQRT_2PI*std::exp(-.5*zz);
            double total = r[0];
            if (standard && std::abs(z) <= 6.) {
                double f[16];
                grid.eval(std::abs(z), f);
                for (int j = 0; j < k; ++j) {
                    r[j+1] = f[z < 0 ? j+8 : j]*std::max(pi[j+1],1e-300);
                    r[j+1+k] = f[z < 0 ? j : j+8]*std::max(pi[j+1+k],1e-300);
                    total += r[j+1]+r[j+1+k];
                }
            } else for (int j = 0; j < k; ++j) {
                const double density = scale[j]*std::exp(-half_inv[j]*zz);
                const double tail = .5*std::erfc(std::abs(z)*slope[j]*INV_SQRT_2);
                r[j+1] = density*(z < 0 ? tail : 1-tail)*std::max(pi[j+1],1e-300);
                r[j+1+k] = density*(z < 0 ? 1-tail : tail)*std::max(pi[j+1+k],1e-300);
                total += r[j+1]+r[j+1+k];
            }
            double peak = 0;
            if (total < 1e-250) {
                r[0] = std::log(std::max(pi[0],1e-300)) - .5*(zz+LOG_2PI);
                for (int j = 0; j < k; ++j) {
                    double lp, ln;
                    log_norm_cdf_pair(z*slope[j], lp, ln);
                    const double base = std::log(scale[j])-half_inv[j]*zz;
                    r[j+1] = std::log(std::max(pi[j+1],1e-300))+base+lp;
                    r[j+k+1] = std::log(std::max(pi[j+k+1],1e-300))+base+ln;
                }
                peak = *std::max_element(r, r+width);
                total = 0;
                for (double& x : r) total += (x = std::exp(x-peak));
            }
            if (!iterations) ll += peak+std::log(total);
            for (int j = 0; j < width; ++j) {
                r[j] /= total;
                sums[j] += r[j];
                if (resp) resp[i*width+j] = r[j];
            }
            info += r[0]*precision[i];
            score += r[0]*precision[i]*(b[i]+delta);
        }
        if (!iterations) { state[width+1] = ll; break; }
        sums[0] = std::clamp(sums[0]/n, .05, .999);
        double norm = sums[0], change = 0;
        for (int j = 1; j < width; ++j) norm += (sums[j] = std::max(sums[j]/n,1e-5));
        for (int j = 0; j < width; ++j) {
            change = std::max(change, std::abs(pi[j]-sums[j]/norm));
            pi[j] = sums[j]/norm;
        }
        if (info <= 1e-12) break;
        const double step = std::clamp(-score/info,-1.,1.);
        delta += step;
        if (std::abs(step) < 1e-7 && change < 1e-4) break;
    }
    return 0;
}
