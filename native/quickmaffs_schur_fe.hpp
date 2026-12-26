#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

// Exact Orthonormal Block Schur-Complement Fixed-Effect Engine (Q = [Q_1, Q_2]).
//
// Given a raw row-major design matrix X_in (N x F) containing a large family of
// disjoint constant-nonzero indicator columns Z_2 (p2 columns, p2 >= max(8, F/3),
// p1 = F - p2 <= 64, F > 16), constructs an exact orthonormal basis Q = [Q_1, Q_2]
// of col(X_in) satisfying Q^T Q = N I_r (r = r1 + p2, r1 <= p1):
//   - Q_2[i, b] = gamma_b * 1[b(i) == b],  gamma_b = sqrt(N / n_b)
//   - Q_1 (N x r1) from rank-revealing 2-pass MGS on within-block demeaned X_{1,perp}
//     so Q_1^T Q_1 = N I_{r1} and Q_1^T Q_2 = 0.
//
// Because Q = X_orth * R_rot for an exact orthogonal matrix R_rot in O(r), every
// weighted Gram matrix Q^T W Q + lambda I_r is orthogonally congruent to
// X_orth^T W X_orth + lambda I_r for every weight vector w >= 0 and ridge lambda >= 0.
// All 6 passes of QuickMAFFS (OLS/Mallows leverages, empty-arm detection, IRLS,
// refresh_phi, Stefanski-Boos, HC2 df_BM, Poisson floor, Firth & constrained null)
// execute in O(N r1^2 + r1^3) with zero F x F matrices and zero per-gene allocations
// (falling back to zero-block-deflated spectral eigh only when a lambda == 0
// pseudoinverse fails the airtight Cauchy-Schwarz conditioning certificate).

namespace schur_detail {

// Scale-invariant cyclic Jacobi eigendecomposition of an m x m symmetric matrix:
//   mat = Q * diag(eig) * Q^T,  Q stored row-major (Q[r * m + c] = row r of eigvec c).
inline void symmetric_eigh_jacobi(
    const double* mat, int m,
    double* work, double* eig, double* q_mat
) {
    if (m <= 0) return;
    const size_t ms = static_cast<size_t>(m);
    std::fill(q_mat, q_mat + ms * ms, 0.0);
    for (size_t i = 0; i < ms; ++i) q_mat[i * ms + i] = 1.0;

    if (m == 1) {
        eig[0] = mat[0];
        return;
    }
    if (m == 2) {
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
    for (size_t i = 0; i < ms * ms; ++i) {
        const double v = std::abs(mat[i]);
        if (!std::isfinite(v)) {
            std::fill(eig, eig + ms, 0.0);
            return;
        }
        if (v > scale) scale = v;
    }
    if (!(scale > 0.0)) {
        std::fill(eig, eig + ms, 0.0);
        return;
    }
    const double inv_scale = 1.0 / scale;
    for (size_t r = 0; r < ms; ++r) {
        work[r * ms + r] = mat[r * ms + r] * inv_scale;
        for (size_t c = r + 1; c < ms; ++c) {
            const double v = 0.5 * (mat[r * ms + c] + mat[c * ms + r]) * inv_scale;
            work[r * ms + c] = v;
            work[c * ms + r] = v;
        }
    }
    for (int sweep = 0; sweep < 80; ++sweep) {
        double max_off = 0.0;
        for (size_t p = 0; p < ms; ++p) {
            for (size_t q = p + 1; q < ms; ++q) {
                const double apq = work[p * ms + q];
                const double abs_apq = std::abs(apq);
                if (abs_apq > max_off) max_off = abs_apq;
                if (abs_apq <= 1e-15) continue;
                const double app = work[p * ms + p];
                const double aqq = work[q * ms + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::hypot(1.0, tau)))
                    : (-1.0 / (-tau + std::hypot(1.0, tau)));
                const double c = 1.0 / std::hypot(1.0, t);
                const double s = t * c;
                work[p * ms + p] = app - t * apq;
                work[q * ms + q] = aqq + t * apq;
                work[p * ms + q] = 0.0;
                work[q * ms + p] = 0.0;
                for (size_t r = 0; r < ms; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = work[r * ms + p];
                    const double arq = work[r * ms + q];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    work[r * ms + p] = nrp;
                    work[p * ms + r] = nrp;
                    work[r * ms + q] = nrq;
                    work[q * ms + r] = nrq;
                }
                for (size_t r = 0; r < ms; ++r) {
                    const double qrp = q_mat[r * ms + p];
                    const double qrq = q_mat[r * ms + q];
                    q_mat[r * ms + p] = c * qrp - s * qrq;
                    q_mat[r * ms + q] = s * qrp + c * qrq;
                }
            }
        }
        if (max_off <= 1e-15) break;
    }
    for (size_t i = 0; i < ms; ++i) eig[i] = work[i * ms + i] * scale;
}

// Householder tridiagonalization (tred2) + implicit Wilkinson-shifted QL (tql2)
// for m > 24. Returns false if QL fails to converge within 60 iterations on any
// eigenvalue (caller falls back to cyclic Jacobi).
inline bool symmetric_eigh_householder_ql(
    const double* mat, int m,
    double* e_buf, double* eig, double* z
) {
    const size_t ms = static_cast<size_t>(m);
    double scale = 0.0;
    for (size_t i = 0; i < ms * ms; ++i) {
        const double v = std::abs(mat[i]);
        if (!std::isfinite(v)) return false;
        if (v > scale) scale = v;
    }
    if (!(scale > 0.0)) {
        std::fill(eig, eig + ms, 0.0);
        std::fill(z, z + ms * ms, 0.0);
        for (size_t i = 0; i < ms; ++i) z[i * ms + i] = 1.0;
        return true;
    }
    const double inv_scale = 1.0 / scale;
    for (size_t r = 0; r < ms; ++r) {
        z[r * ms + r] = mat[r * ms + r] * inv_scale;
        for (size_t c = r + 1; c < ms; ++c) {
            const double v = 0.5 * (mat[r * ms + c] + mat[c * ms + r]) * inv_scale;
            z[r * ms + c] = v;
            z[c * ms + r] = v;
        }
    }

    // Householder reduction to tridiagonal form (EISPACK tred2, 0-indexed).
    for (int i = m - 1; i >= 1; --i) {
        const int l = i - 1;
        double h = 0.0;
        double scale_row = 0.0;
        const size_t is = static_cast<size_t>(i);
        const size_t ls = static_cast<size_t>(l);
        if (l > 0) {
            for (size_t k = 0; k <= ls; ++k) scale_row += std::abs(z[is * ms + k]);
            if (scale_row == 0.0) {
                e_buf[is] = z[is * ms + ls];
            } else {
                const double inv_sr = 1.0 / scale_row;
                for (size_t k = 0; k <= ls; ++k) {
                    z[is * ms + k] *= inv_sr;
                    h += z[is * ms + k] * z[is * ms + k];
                }
                const double f_val = z[is * ms + ls];
                const double g_val = (f_val >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e_buf[is] = scale_row * g_val;
                h -= f_val * g_val;
                z[is * ms + ls] = f_val - g_val;
                double f_acc = 0.0;
                const double inv_h = 1.0 / h;
                for (size_t j = 0; j <= ls; ++j) {
                    z[j * ms + is] = z[is * ms + j] * inv_h;
                    double g_acc = 0.0;
                    for (size_t k = 0; k <= j; ++k) g_acc += z[j * ms + k] * z[is * ms + k];
                    for (size_t k = j + 1; k <= ls; ++k) g_acc += z[k * ms + j] * z[is * ms + k];
                    e_buf[j] = g_acc * inv_h;
                    f_acc += e_buf[j] * z[is * ms + j];
                }
                const double hh = f_acc / (h + h);
                for (size_t j = 0; j <= ls; ++j) {
                    const double fj = z[is * ms + j];
                    const double gj = e_buf[j] - hh * fj;
                    e_buf[j] = gj;
                    double* zj = z + j * ms;
                    const double* zi = z + is * ms;
                    for (size_t k = 0; k <= j; ++k) {
                        zj[k] -= (fj * e_buf[k] + gj * zi[k]);
                    }
                }
            }
        } else {
            e_buf[is] = z[is * ms + ls];
        }
        eig[is] = h;
    }
    eig[0] = 0.0;
    e_buf[0] = 0.0;

    // Accumulate orthogonal transformation matrix Q in z.
    for (size_t i = 0; i < ms; ++i) {
        if (eig[i] != 0.0) {
            for (size_t j = 0; j < i; ++j) {
                double g_acc = 0.0;
                for (size_t k = 0; k < i; ++k) g_acc += z[i * ms + k] * z[k * ms + j];
                for (size_t k = 0; k < i; ++k) z[k * ms + j] -= g_acc * z[k * ms + i];
            }
        }
        eig[i] = z[i * ms + i];
        z[i * ms + i] = 1.0;
        for (size_t j = 0; j < i; ++j) {
            z[j * ms + i] = 0.0;
            z[i * ms + j] = 0.0;
        }
    }

    // Shift off-diagonal e left by 1.
    for (size_t i = 1; i < ms; ++i) e_buf[i - 1u] = e_buf[i];
    e_buf[ms - 1u] = 0.0;

    // Implicit Wilkinson-shifted QL algorithm (EISPACK tql2).
    const double eps = std::numeric_limits<double>::epsilon();
    for (int l = 0; l < m; ++l) {
        int iter = 0;
        int mm = l;
        do {
            for (mm = l; mm < m - 1; ++mm) {
                const double dd = std::abs(eig[static_cast<size_t>(mm)])
                                + std::abs(eig[static_cast<size_t>(mm + 1)]);
                if (std::abs(e_buf[static_cast<size_t>(mm)]) <= eps * dd) break;
            }
            if (mm != l) {
                if (++iter > 60) return false;
                double g = (eig[static_cast<size_t>(l + 1)] - eig[static_cast<size_t>(l)])
                         / (2.0 * e_buf[static_cast<size_t>(l)]);
                double r = std::hypot(g, 1.0);
                g = eig[static_cast<size_t>(mm)] - eig[static_cast<size_t>(l)]
                  + e_buf[static_cast<size_t>(l)] / (g + std::copysign(r, g));
                double s = 1.0, c = 1.0, p = 0.0;
                bool underflow_break = false;
                for (int i = mm - 1; i >= l; --i) {
                    const size_t is = static_cast<size_t>(i);
                    const double f_val = s * e_buf[is];
                    const double b_val = c * e_buf[is];
                    r = std::hypot(f_val, g);
                    e_buf[is + 1u] = r;
                    if (r == 0.0) {
                        eig[is + 1u] -= p;
                        e_buf[static_cast<size_t>(mm)] = 0.0;
                        underflow_break = true;
                        break;
                    }
                    s = f_val / r;
                    c = g / r;
                    g = eig[is + 1u] - p;
                    r = (eig[is] - g) * s + 2.0 * c * b_val;
                    p = s * r;
                    eig[is + 1u] = g + p;
                    g = c * r - b_val;
                    for (size_t k = 0; k < ms; ++k) {
                        const double t = z[k * ms + is + 1u];
                        z[k * ms + is + 1u] = s * z[k * ms + is] + c * t;
                        z[k * ms + is] = c * z[k * ms + is] - s * t;
                    }
                }
                if (underflow_break) continue;
                eig[static_cast<size_t>(l)] -= p;
                e_buf[static_cast<size_t>(l)] = g;
                e_buf[static_cast<size_t>(mm)] = 0.0;
            }
        } while (mm != l);
    }

    for (size_t i = 0; i < ms; ++i) eig[i] *= scale;
    return true;
}

// Unified symmetric eigensolver: cyclic Jacobi for m <= 24, Householder+QL for m > 24
// with automatic Jacobi fallback on non-convergence.
// work must have capacity >= m * m.
inline void symmetric_eigh(
    const double* mat, int m,
    double* work, double* eig, double* q_mat
) {
    if (m <= 24) {
        symmetric_eigh_jacobi(mat, m, work, eig, q_mat);
        return;
    }
    if (!symmetric_eigh_householder_ql(mat, m, work, eig, q_mat)) {
        symmetric_eigh_jacobi(mat, m, work, eig, q_mat);
    }
}

// Lower-triangular Cholesky A = L L^T (row-major, L upper strictly zero).
// Returns false if any diagonal pivot squared <= piv_sq_tol or non-finite.
inline bool cholesky_lower(const double* a, int m, double* l_out, double piv_sq_tol = 1e-15) {
    const size_t ms = static_cast<size_t>(m);
    std::fill(l_out, l_out + ms * ms, 0.0);
    for (size_t i = 0; i < ms; ++i) {
        double* li = l_out + i * ms;
        const double* ai = a + i * ms;
        for (size_t j = 0; j <= i; ++j) {
            const double* lj = l_out + j * ms;
            double sum = ai[j];
            for (size_t k = 0; k < j; ++k) sum -= li[k] * lj[k];
            if (i == j) {
                if (!(sum > piv_sq_tol) || !std::isfinite(sum)) return false;
                li[j] = std::sqrt(sum);
            } else {
                li[j] = sum / lj[j];
            }
        }
    }
    return true;
}

// Solve L * y = b (forward substitution, L m x m lower triangular).
inline void cholesky_forward(const double* l_mat, int m, const double* b, double* y) {
    const size_t ms = static_cast<size_t>(m);
    for (size_t i = 0; i < ms; ++i) {
        const double* li = l_mat + i * ms;
        double sum = b[i];
        for (size_t k = 0; k < i; ++k) sum -= li[k] * y[k];
        y[i] = sum / li[i];
    }
}

// Solve L^T * x = y (backward substitution, L m x m lower triangular).
inline void cholesky_backward(const double* l_mat, int m, const double* y, double* x) {
    const size_t ms = static_cast<size_t>(m);
    for (size_t ii = ms; ii-- > 0;) {
        double sum = y[ii];
        for (size_t k = ii + 1; k < ms; ++k) sum -= l_mat[k * ms + ii] * x[k];
        x[ii] = sum / l_mat[ii * ms + ii];
    }
}

// In-place LU factorization with partial pivoting of an m x m row-major matrix.
// Stores L (unit diagonal, implicit) in strict lower triangle and U in upper triangle.
inline bool lu_factor_pp(double* lu, int* piv, int m) {
    if (m <= 0) return true;
    const size_t ms = static_cast<size_t>(m);
    double max_entry = 0.0;
    for (size_t i = 0; i < ms * ms; ++i) {
        const double v = std::abs(lu[i]);
        if (!std::isfinite(v)) return false;
        if (v > max_entry) max_entry = v;
    }
    if (max_entry <= 1e-30) return false;
    const double piv_tol = 1e-12 * max_entry;
    for (int k = 0; k < m; ++k) piv[k] = k;

    for (size_t k = 0; k < ms; ++k) {
        size_t piv_row = k;
        double piv_abs = std::abs(lu[k * ms + k]);
        for (size_t r = k + 1; r < ms; ++r) {
            const double v = std::abs(lu[r * ms + k]);
            if (v > piv_abs) {
                piv_abs = v;
                piv_row = r;
            }
        }
        if (!(piv_abs > piv_tol) || !std::isfinite(piv_abs)) return false;
        if (piv_row != k) {
            for (size_t c = 0; c < ms; ++c) {
                std::swap(lu[k * ms + c], lu[piv_row * ms + c]);
            }
            std::swap(piv[k], piv[piv_row]);
        }
        const double inv_piv = 1.0 / lu[k * ms + k];
        for (size_t r = k + 1; r < ms; ++r) {
            const double fac = lu[r * ms + k] * inv_piv;
            lu[r * ms + k] = fac;
            for (size_t c = k + 1; c < ms; ++c) {
                lu[r * ms + c] -= fac * lu[k * ms + c];
            }
        }
    }
    return true;
}

// Solve P * L * U * x = rhs using factors from lu_factor_pp.
inline bool lu_solve_pp(
    const double* lu, const int* piv, int m,
    const double* rhs, double* x_out
) {
    if (m <= 0) return true;
    const size_t ms = static_cast<size_t>(m);
    for (size_t i = 0; i < ms; ++i) {
        double sum = rhs[piv[i]];
        const double* row = lu + i * ms;
        for (size_t k = 0; k < i; ++k) sum -= row[k] * x_out[k];
        x_out[i] = sum;
    }
    for (size_t ii = ms; ii-- > 0;) {
        const double* row = lu + ii * ms;
        double sum = x_out[ii];
        for (size_t c = ii + 1; c < ms; ++c) sum -= row[c] * x_out[c];
        const double xi = sum / row[ii];
        if (!std::isfinite(xi)) return false;
        x_out[ii] = xi;
    }
    return true;
}

// Scale-safe Euclidean norm of a length-m vector (zero overflow/underflow).
inline double safe_norm2(const double* v, int m) {
    double max_abs = 0.0;
    for (int i = 0; i < m; ++i) {
        const double av = std::abs(v[i]);
        if (av > max_abs) max_abs = av;
    }
    if (!(max_abs > 0.0) || !std::isfinite(max_abs)) return max_abs;
    const double inv_m = 1.0 / max_abs;
    double s2 = 0.0;
    for (int i = 0; i < m; ++i) {
        const double z = v[i] * inv_m;
        s2 += z * z;
    }
    return max_abs * std::sqrt(s2);
}

// Exact thin SVD pseudoinverse quadratic form c^T (M^T M)^+ c = ||(M^T)^+ c||_2^2
// via column-pivoted Householder QR (when n > m) + Demmel-Veselic scale-free
// one-sided Jacobi SVD with singular-value cutoff sv > sv_rcond * sv_max.
// M_col is column-major n x m (modified in place); c_sub has length m.
inline double thin_svd_pinv_quadform(
    double* m_col, int n, int m, const double* c_sub, double sv_rcond = 1e-14
) {
    if (n <= 0 || m <= 0) return 0.0;
    const size_t ns = static_cast<size_t>(n);
    const size_t ms = static_cast<size_t>(m);

    std::vector<int> col_perm(ms);
    std::iota(col_perm.begin(), col_perm.end(), 0);

    int a_rows = n;
    std::vector<double> a_col_buf;
    double* a_col = m_col;

    if (n > m) {
        // Column-pivoted Householder QR: M * P = Q_qr * R (m x m upper triangular).
        std::vector<double> cnorm(ms, 0.0);
        for (size_t j = 0; j < ms; ++j) cnorm[j] = safe_norm2(m_col + j * ns, n);
        std::vector<double> v_house(ns, 0.0);

        for (int k = 0; k < m; ++k) {
            const size_t ks = static_cast<size_t>(k);
            size_t piv = ks;
            double best = cnorm[ks];
            for (size_t j = ks + 1u; j < ms; ++j) {
                if (cnorm[j] > best) {
                    best = cnorm[j];
                    piv = j;
                }
            }
            if (!(best > 0.0) || !std::isfinite(best)) break;
            if (piv != ks) {
                double* ck = m_col + ks * ns;
                double* cp = m_col + piv * ns;
                for (size_t i = 0; i < ns; ++i) std::swap(ck[i], cp[i]);
                std::swap(col_perm[ks], col_perm[piv]);
                std::swap(cnorm[ks], cnorm[piv]);
            }

            double* col_k = m_col + ks * ns;
            const int rem_n = n - k;
            const double norm_x = safe_norm2(col_k + ks, rem_n);
            if (!(norm_x > 0.0) || !std::isfinite(norm_x)) continue;

            const double x0 = col_k[ks];
            const double alpha = (x0 >= 0.0) ? -norm_x : norm_x;
            const double v0 = x0 - alpha;
            const double inv_v0 = 1.0 / v0;
            const double beta = -v0 / alpha;

            v_house[ks] = 1.0;
            for (size_t i = ks + 1u; i < ns; ++i) v_house[i] = col_k[i] * inv_v0;
            col_k[ks] = alpha;
            for (size_t i = ks + 1u; i < ns; ++i) col_k[i] = 0.0;

            for (size_t j = ks + 1u; j < ms; ++j) {
                double* col_j = m_col + j * ns;
                double dot = col_j[ks];
                for (size_t i = ks + 1u; i < ns; ++i) dot += v_house[i] * col_j[i];
                const double bd = beta * dot;
                col_j[ks] -= bd;
                for (size_t i = ks + 1u; i < ns; ++i) col_j[i] -= bd * v_house[i];
                cnorm[j] = (k + 1 < n) ? safe_norm2(col_j + ks + 1u, n - k - 1) : 0.0;
            }
        }

        // Pack m x m upper triangular R into a_col_buf (column-major).
        a_rows = m;
        a_col_buf.assign(ms * ms, 0.0);
        for (size_t j = 0; j < ms; ++j) {
            const double* src = m_col + j * ns;
            double* dst = a_col_buf.data() + j * ms;
            for (size_t i = 0; i <= j; ++i) dst[i] = src[i];
        }
        a_col = a_col_buf.data();
    }

    // Demmel-Veselic scale-free one-sided Jacobi SVD on a_col (a_rows x m):
    //   a_col * V = U * Sigma  (columns of a_col become mutually orthogonal).
    const size_t ars = static_cast<size_t>(a_rows);
    std::vector<double> v_col(ms * ms, 0.0);
    for (size_t j = 0; j < ms; ++j) v_col[j * ms + j] = 1.0;
    std::vector<double> cnorm(ms, 0.0);
    for (size_t j = 0; j < ms; ++j) cnorm[j] = safe_norm2(a_col + j * ars, a_rows);

    for (int sweep = 0; sweep < 60; ++sweep) {
        double max_gamma = 0.0;
        for (size_t p = 0; p < ms; ++p) {
            for (size_t q = p + 1u; q < ms; ++q) {
                const double sp = cnorm[p];
                const double sq = cnorm[q];
                if (!(sp > 0.0) || !(sq > 0.0)) continue;
                const double inv_sp = 1.0 / sp;
                const double inv_sq = 1.0 / sq;
                double* ap = a_col + p * ars;
                double* aq = a_col + q * ars;
                double gamma = 0.0;
                for (size_t i = 0; i < ars; ++i) gamma += (ap[i] * inv_sp) * (aq[i] * inv_sq);
                const double ag = std::abs(gamma);
                if (ag > max_gamma) max_gamma = ag;
                if (ag <= 1e-15) continue;

                double t = 0.0;
                if (sq >= sp) {
                    const double ratio = sp * inv_sq;
                    if (ratio < 1e-150) {
                        t = ratio * gamma;
                    } else {
                        const double tau = (1.0 - ratio * ratio) / (2.0 * ratio * gamma);
                        t = (tau >= 0.0)
                            ? (1.0 / (tau + std::hypot(1.0, tau)))
                            : (-1.0 / (-tau + std::hypot(1.0, tau)));
                    }
                } else {
                    const double ratio = sq * inv_sp;
                    if (ratio < 1e-150) {
                        t = -ratio * gamma;
                    } else {
                        const double tau = (ratio * ratio - 1.0) / (2.0 * ratio * gamma);
                        t = (tau >= 0.0)
                            ? (1.0 / (tau + std::hypot(1.0, tau)))
                            : (-1.0 / (-tau + std::hypot(1.0, tau)));
                    }
                }
                const double c = 1.0 / std::hypot(1.0, t);
                const double s = t * c;
                for (size_t i = 0; i < ars; ++i) {
                    const double a0 = ap[i];
                    const double b0 = aq[i];
                    ap[i] = c * a0 - s * b0;
                    aq[i] = s * a0 + c * b0;
                }
                double* vp = v_col.data() + p * ms;
                double* vq = v_col.data() + q * ms;
                for (size_t r = 0; r < ms; ++r) {
                    const double v0 = vp[r];
                    const double w0 = vq[r];
                    vp[r] = c * v0 - s * w0;
                    vq[r] = s * v0 + c * w0;
                }
                cnorm[p] = safe_norm2(ap, a_rows);
                cnorm[q] = safe_norm2(aq, a_rows);
            }
        }
        if (max_gamma <= 1e-14) break;
    }

    double sv_max = 0.0;
    for (size_t k = 0; k < ms; ++k) {
        if (cnorm[k] > sv_max) sv_max = cnorm[k];
    }
    if (!(sv_max > 0.0) || !std::isfinite(sv_max)) return 0.0;

    std::vector<double> c_perm(ms, 0.0);
    for (size_t j = 0; j < ms; ++j) c_perm[j] = c_sub[static_cast<size_t>(col_perm[j])];

    const double sv_tol = sv_rcond * sv_max;
    double qf = 0.0;
    for (size_t k = 0; k < ms; ++k) {
        if (cnorm[k] <= sv_tol) continue;
        const double* vk = v_col.data() + k * ms;
        double dot = 0.0;
        for (size_t r = 0; r < ms; ++r) dot += vk[r] * c_perm[r];
        const double ratio = dot / cnorm[k];
        qf += ratio * ratio;
    }
    return std::max(0.0, qf);
}

// Find an exact implicit intercept vector u in R^f (X_in * u == 1_N to <= 1e-10) when
// !has_full_partition (blk_starts[p2] < n) and no single J_1 column is globally constant.
// Exploits the disjoint J_2 block structure so total cost is O(N p1^2) (independent of p2):
//   Pass 1: Exact disjoint constant-nonzero indicator partition within J_1 (O(N p1)).
//   Pass 2: Power-of-2 equilibrated row-difference elimination within J_1 (u_2 == 0).
//   Pass 3: Block-anchored row-difference elimination across J_1 with exact closed-form u_2.
inline std::vector<double> find_implicit_intercept(
    const double* x, int n, int f,
    const std::vector<int>& j1_cols,
    const std::vector<int>& j2_cols,
    const std::vector<double>& inv_alpha2,
    const std::vector<int32_t>& b_of_i,
    const std::vector<int32_t>& blk_starts,
    const std::vector<int32_t>& blk_rows
) {
    const size_t ns = static_cast<size_t>(n);
    const size_t fs = static_cast<size_t>(f);
    const size_t p1s = j1_cols.size();
    const size_t p2s = j2_cols.size();
    if (ns == 0 || p1s == 0 || blk_starts[p2s] >= n) return {};

    // Pass 1: Disjoint constant-nonzero indicator partition within J_1.
    {
        std::vector<uint8_t> covered(ns, 0);
        std::vector<double> u(fs, 0.0);
        size_t n_cov = 0;
        for (size_t k = 0; k < p1s; ++k) {
            const size_t col = static_cast<size_t>(j1_cols[k]);
            double level = 0.0;
            bool disjoint = true;
            for (size_t i = 0; i < ns; ++i) {
                const double v = x[i * fs + col];
                if (v == 0.0) continue;
                if (covered[i] || (level != 0.0 && v != level)) {
                    disjoint = false;
                    break;
                }
                level = v;
            }
            if (disjoint && level != 0.0) {
                const double inv_lvl = 1.0 / level;
                if (!std::isfinite(inv_lvl)) continue;
                u[col] = inv_lvl;
                for (size_t i = 0; i < ns; ++i) {
                    if (x[i * fs + col] != 0.0) {
                        covered[i] = 1;
                        ++n_cov;
                    }
                }
                if (n_cov == ns) return u;
            }
        }
    }

    const size_t i0 = static_cast<size_t>(blk_rows[static_cast<size_t>(blk_starts[p2s])]);
    std::vector<double> max_abs_j1(p1s, 0.0);
    std::vector<int> exp_j1(p1s, 0);
    std::vector<uint8_t> ld_j1(p1s, 0);
    for (size_t k = 0; k < p1s; ++k) {
        const size_t col = static_cast<size_t>(j1_cols[k]);
        double ma = 0.0;
        for (size_t i = 0; i < ns; ++i) {
            const double av = std::abs(x[i * fs + col]);
            if (av > ma) ma = av;
        }
        max_abs_j1[k] = ma;
        if (ma > 1e300) {
            std::frexp(ma, &exp_j1[k]);
            ld_j1[k] = 1;
        }
    }

    auto verify_and_build = [&](const std::vector<double>& u1, bool allow_j2, std::vector<double>& u_out) -> bool {
        for (size_t k = 0; k < p1s; ++k) {
            if (!std::isfinite(u1[k])) return false;
        }
        std::vector<double> u2(p2s, 0.0);
        if (allow_j2) {
            for (size_t b = 0; b < p2s; ++b) {
                const size_t ib = static_cast<size_t>(blk_rows[static_cast<size_t>(blk_starts[b])]);
                double diff_sum = 0.0;
                for (size_t k = 0; k < p1s; ++k) {
                    if (u1[k] == 0.0) continue;
                    const size_t col = static_cast<size_t>(j1_cols[k]);
                    if (ld_j1[k]) {
                        const double d_s = std::ldexp(x[i0 * fs + col], -exp_j1[k])
                                         - std::ldexp(x[ib * fs + col], -exp_j1[k]);
                        diff_sum += d_s * std::ldexp(u1[k], exp_j1[k]);
                    } else {
                        diff_sum += (x[i0 * fs + col] - x[ib * fs + col]) * u1[k];
                    }
                }
                const double u2b = diff_sum * inv_alpha2[b];
                if (!std::isfinite(u2b)) return false;
                u2[b] = u2b;
            }
        }
        for (size_t i = 0; i < ns; ++i) {
            double fitted = 0.0;
            for (size_t k = 0; k < p1s; ++k) {
                if (u1[k] == 0.0) continue;
                fitted += x[i * fs + static_cast<size_t>(j1_cols[k])] * u1[k];
            }
            if (allow_j2) {
                const int32_t b = b_of_i[i];
                if (b >= 0) {
                    const size_t bu = static_cast<size_t>(b);
                    if (u2[bu] != 0.0) {
                        fitted += x[i * fs + static_cast<size_t>(j2_cols[bu])] * u2[bu];
                    }
                }
            }
            if (!std::isfinite(fitted) || std::abs(fitted - 1.0) > 1e-10) return false;
        }
        u_out.assign(fs, 0.0);
        for (size_t k = 0; k < p1s; ++k) u_out[static_cast<size_t>(j1_cols[k])] = u1[k];
        if (allow_j2) {
            for (size_t b = 0; b < p2s; ++b) u_out[static_cast<size_t>(j2_cols[b])] = u2[b];
        }
        return true;
    };

    auto run_anchored_elim = [&](bool use_blocks) -> std::vector<double> {
        std::vector<size_t> anc(ns, i0);
        if (use_blocks) {
            for (size_t i = 0; i < ns; ++i) {
                const int32_t b = b_of_i[i];
                if (b >= 0) {
                    anc[i] = static_cast<size_t>(blk_rows[static_cast<size_t>(blk_starts[static_cast<size_t>(b)])]);
                }
            }
        }

        std::vector<double> peak_s(p1s, 0.0);
        std::vector<double> origins(p1s, 0.0);
        std::vector<size_t> order;
        std::vector<std::pair<double, size_t>> zero_diff_cands;
        order.reserve(p1s);

        for (size_t k = 0; k < p1s; ++k) {
            if (max_abs_j1[k] == 0.0) continue;
            const size_t col = static_cast<size_t>(j1_cols[k]);
            const bool ld = (ld_j1[k] != 0);
            const int ek = exp_j1[k];
            double pk = 0.0;
            for (size_t i = 0; i < ns; ++i) {
                const double vi = ld ? std::ldexp(x[i * fs + col], -ek) : x[i * fs + col];
                const double va = ld ? std::ldexp(x[anc[i] * fs + col], -ek) : x[anc[i] * fs + col];
                const double d = std::abs(vi - va);
                if (d > pk) pk = d;
            }
            const double v_i0 = ld ? std::ldexp(x[i0 * fs + col], -ek) : x[i0 * fs + col];
            if (pk > 0.0) {
                peak_s[k] = pk;
                origins[k] = std::abs(v_i0) / pk;
                order.push_back(k);
            } else if (use_blocks && v_i0 != 0.0) {
                double blk_diff = 0.0;
                for (size_t b = 0; b < p2s; ++b) {
                    const size_t ib = static_cast<size_t>(blk_rows[static_cast<size_t>(blk_starts[b])]);
                    const double vb = ld ? std::ldexp(x[ib * fs + col], -ek) : x[ib * fs + col];
                    const double d = std::abs(vb - v_i0);
                    if (d > blk_diff) blk_diff = d;
                }
                const double ratio = (blk_diff > 0.0) ? (std::abs(v_i0) / blk_diff) : 0.0;
                zero_diff_cands.emplace_back(ratio, k);
            }
        }

        if (use_blocks && !zero_diff_cands.empty()) {
            std::stable_sort(zero_diff_cands.begin(), zero_diff_cands.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
            for (const auto& cand : zero_diff_cands) {
                const size_t k = cand.second;
                const size_t col = static_cast<size_t>(j1_cols[k]);
                const double x0 = x[i0 * fs + col];
                if (x0 == 0.0) continue;
                std::vector<double> u1(p1s, 0.0);
                u1[k] = 1.0 / x0;
                std::vector<double> u_out;
                if (verify_and_build(u1, true, u_out)) return u_out;
            }
        }

        std::stable_sort(order.begin(), order.end(),
            [&](size_t a, size_t b) { return origins[a] < origins[b]; });

        std::vector<size_t> pivots;
        std::vector<std::vector<double>> basis;
        std::vector<std::vector<double>> coeffs;
        pivots.reserve(order.size());
        basis.reserve(order.size());
        coeffs.reserve(order.size());
        const double elim_tol = std::numeric_limits<double>::epsilon() * static_cast<double>(std::max(n, f));

        for (size_t k : order) {
            const size_t col = static_cast<size_t>(j1_cols[k]);
            const bool ld = (ld_j1[k] != 0);
            const int ek = exp_j1[k];
            const double inv_pk = 1.0 / peak_s[k];
            std::vector<double> v(ns, 0.0);
            std::vector<double> u_work(p1s, 0.0);
            for (size_t i = 0; i < ns; ++i) {
                const double vi = ld ? std::ldexp(x[i * fs + col], -ek) : x[i * fs + col];
                const double va = ld ? std::ldexp(x[anc[i] * fs + col], -ek) : x[anc[i] * fs + col];
                v[i] = (vi - va) * inv_pk;
            }
            u_work[k] = 1.0;

            for (size_t m = 0; m < basis.size(); ++m) {
                const double mult = v[pivots[m]];
                if (mult == 0.0) continue;
                for (size_t i = 0; i < ns; ++i) v[i] -= mult * basis[m][i];
                for (size_t h = 0; h < p1s; ++h) u_work[h] -= mult * coeffs[m][h];
            }

            size_t piv = 0;
            double piv_abs = 0.0;
            for (size_t i = 0; i < ns; ++i) {
                const double av = std::abs(v[i]);
                if (av > piv_abs) {
                    piv_abs = av;
                    piv = i;
                }
            }
            const double divisor = v[piv];
            if (piv_abs > elim_tol) {
                const double inv_div = 1.0 / divisor;
                for (double& val : v) val *= inv_div;
                for (double& val : u_work) val *= inv_div;
                pivots.push_back(piv);
                basis.push_back(std::move(v));
                coeffs.push_back(std::move(u_work));
                continue;
            }

            // Dependent column in difference space -> candidate constant on U & blocks.
            double level = 0.0;
            std::vector<double> u1(p1s, 0.0);
            bool ok = true;
            for (size_t h = 0; h < p1s; ++h) {
                if (u_work[h] == 0.0 || peak_s[h] == 0.0) continue;
                const size_t hcol = static_cast<size_t>(j1_cols[h]);
                const double uh_sc = u_work[h] / peak_s[h];
                const double uh = ld_j1[h] ? std::ldexp(uh_sc, -exp_j1[h]) : uh_sc;
                if (!std::isfinite(uh)) {
                    ok = false;
                    break;
                }
                u1[h] = uh;
                const double vh0 = ld_j1[h] ? std::ldexp(x[i0 * fs + hcol], -exp_j1[h]) : x[i0 * fs + hcol];
                level += vh0 * uh_sc;
            }
            if (!ok || !std::isfinite(level) || level == 0.0) continue;
            const double inv_lvl = 1.0 / level;
            if (!std::isfinite(inv_lvl)) continue;
            for (double& val : u1) val *= inv_lvl;
            std::vector<double> u_out;
            if (verify_and_build(u1, use_blocks, u_out)) return u_out;
        }
        return {};
    };

    // Pass 2: Pure J_1 row-difference elimination (keeps u_2 == 0 whenever possible).
    std::vector<double> u_pure = run_anchored_elim(false);
    if (!u_pure.empty()) return u_pure;

    // Pass 3: Block-anchored J_1 + J_2 elimination (exact closed-form u_2).
    return run_anchored_elim(true);
}

} // namespace schur_detail

struct SchurFeDesign {
    static constexpr int MAX_P1 = 64;
    bool active = false;
    int n = 0;
    int f = 0;
    int p1 = 0;
    int p2 = 0;
    int r1 = 0;
    int rank = 0; // r1 + p2

    // Column partition in original X_in (0..f-1), both sorted ascending.
    std::vector<int> j1_cols;       // size p1
    std::vector<int> j2_cols;       // size p2
    std::vector<double> alpha2;     // size p2: constant nonzero scale alpha_b of col j2_cols[b]
    std::vector<double> inv_alpha2; // size p2: 1 / alpha_b

    // Row-to-block assignment & block statistics.
    std::vector<int32_t> b_of_i; // size n: block index in [0, p2) or -1 for unassigned reference row
    std::vector<int32_t> n_b;    // size p2: block size |B_b| >= 1
    std::vector<double> gamma_b; // size p2: sqrt(N / n_b)
    std::vector<double> inv_nb;  // size p2: 1 / n_b

    // CSR block membership:
    //   Assigned rows of block b live at blk_rows[blk_starts[b] .. blk_starts[b+1] - 1].
    //   Unassigned reference rows (b_of_i[i] == -1) live at blk_rows[blk_starts[p2] .. n - 1].
    std::vector<int32_t> blk_starts; // size p2 + 1
    std::vector<int32_t> blk_rows;   // size n

    // Orthonormal Q_1 basis (row-major N x r1, Q_1^T Q_1 = N I_{r1}, Q_1^T Q_2 = 0).
    std::vector<double> q1; // size n * r1

    // Exact linear maps between original X_in coordinates and Q = [Q_1, Q_2]:
    //   When n_ref > 0 and an explicit constant column const_j1 exists in J_1 (value const_val),
    //   we apply exact column shear X_1^sh[:, k] = X_1[:, k] - shift1[k] * (X_1[:, const_j1] / const_val)
    //   for non-constant k != const_j1 so large common origins (e.g. 1e14) never cause rank loss.
    //   X_1^sh = X_{1,perp}^sh + Q_2 * (M_sh / gamma),  block_means[b * p1 + k] = block mean of X_1^sh[:, k].
    //   Q_1 = X_{1,perp}^sh * T_1^sh,  t1[m * p1 + h] = T_1^sh[h, m].
    //   s1[k] = column equilibration scale of X_1^sh[:, k] (origin-shifted when 1 in col(X)).
    int const_j1 = -1;
    double inv_const_val = 1.0;
    std::vector<double> imp_u;       // size f when non-empty: X_in * imp_u == 1_N (multi-col implicit intercept)
    std::vector<double> shift1;      // size p1 (nonzero only when !full_partition && const_j1 >= 0)
    std::vector<double> block_means; // size p2 * p1 (row-major: block b, col k of X_1^sh)
    std::vector<double> t1;          // size r1 * p1 (t1[m * p1 + h] = T_1^sh[h, m])
    std::vector<double> s1;          // size p1

    // Exact rank-deficiency tracking across ALL f original columns:
    //   dropped_j1: indices h in [0, p1) dropped during MGS on X_{1,perp}.
    //   raw_null_b, raw_null_err: raw scaled MGS null coefficients + rounding bounds for estimability.
    //   nulls: orthonormal basis of ker(X_in) in R^f (size (p1 - r1) x f) for exact minimum-norm restore_beta.
    std::vector<int> dropped_j1;
    std::vector<std::vector<double>> raw_null_b;
    std::vector<std::vector<double>> raw_null_err;
    std::vector<std::vector<double>> nulls;

    void reset() {
        active = false;
        n = f = p1 = p2 = r1 = rank = 0;
        j1_cols.clear();
        j2_cols.clear();
        alpha2.clear();
        inv_alpha2.clear();
        b_of_i.clear();
        n_b.clear();
        gamma_b.clear();
        inv_nb.clear();
        blk_starts.clear();
        blk_rows.clear();
        q1.clear();
        const_j1 = -1;
        inv_const_val = 1.0;
        imp_u.clear();
        shift1.clear();
        block_means.clear();
        t1.clear();
        s1.clear();
        dropped_j1.clear();
        raw_null_b.clear();
        raw_null_err.clear();
        nulls.clear();
    }

    void rebuild_csr() {
        blk_starts.assign(static_cast<size_t>(p2) + 1u, 0);
        for (int b = 0; b < p2; ++b) {
            blk_starts[static_cast<size_t>(b) + 1u] =
                blk_starts[static_cast<size_t>(b)] + n_b[static_cast<size_t>(b)];
        }
        blk_rows.assign(static_cast<size_t>(n), 0);
        std::vector<int32_t> cursor(blk_starts.begin(), blk_starts.begin() + p2);
        int32_t unass_cursor = blk_starts[static_cast<size_t>(p2)];
        for (int i = 0; i < n; ++i) {
            const int32_t b = b_of_i[static_cast<size_t>(i)];
            if (b >= 0) {
                blk_rows[static_cast<size_t>(cursor[static_cast<size_t>(b)]++)] = i;
            } else {
                blk_rows[static_cast<size_t>(unass_cursor++)] = i;
            }
        }
    }

    // Reorder row-indexed arrays (b_of_i, q1, blk_starts/blk_rows) under a sample permutation
    // perm[pi] = orig_row_index (e.g. contiguous bucket sorting in fit_nb_layout).
    void permute_rows(const uint32_t* perm) {
        if (!active || !perm || n <= 0) return;
        std::vector<int32_t> new_b(static_cast<size_t>(n));
        std::vector<double> new_q1(static_cast<size_t>(n) * static_cast<size_t>(r1));
        for (int pi = 0; pi < n; ++pi) {
            const size_t orig = static_cast<size_t>(perm[pi]);
            new_b[static_cast<size_t>(pi)] = b_of_i[orig];
            if (r1 > 0) {
                std::memcpy(
                    new_q1.data() + static_cast<size_t>(pi) * static_cast<size_t>(r1),
                    q1.data() + orig * static_cast<size_t>(r1),
                    static_cast<size_t>(r1) * sizeof(double));
            }
        }
        b_of_i.swap(new_b);
        q1.swap(new_q1);
        rebuild_csr();
    }

    static bool detect_and_build(const double* x_in_rowmajor, int n_in, int f_in, SchurFeDesign& out) {
        out.reset();
        if (!x_in_rowmajor || n_in <= 0 || f_in <= 16) return false;

        const size_t ns = static_cast<size_t>(n_in);
        const size_t fs = static_cast<size_t>(f_in);
        if (ns > std::numeric_limits<size_t>::max() / fs) return false;

        // Reject any non-finite entry in X_in so caller falls back safely.
        for (size_t idx = 0; idx < ns * fs; ++idx) {
            if (!std::isfinite(x_in_rowmajor[idx])) return false;
        }

        // Step 1: Identify scaled indicator columns (nnz >= 1, all nonzeros equal constant alpha != 0).
        struct Candidate {
            int col;
            int nnz;
            double alpha;
        };
        std::vector<Candidate> cands;
        cands.reserve(fs);
        for (int j = 0; j < f_in; ++j) {
            int nnz = 0;
            double alpha = 0.0;
            bool is_ind = true;
            for (size_t i = 0; i < ns; ++i) {
                const double v = x_in_rowmajor[i * fs + static_cast<size_t>(j)];
                if (v == 0.0) continue;
                if (nnz == 0) {
                    alpha = v;
                } else if (v != alpha) {
                    is_ind = false;
                    break;
                }
                ++nnz;
            }
            if (is_ind && nnz >= 1 && alpha != 0.0) {
                cands.push_back({j, nnz, alpha});
            }
        }

        // Sort ascending by nnz, tie-breaking by descending column index j.
        std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
            if (a.nnz != b.nnz) return a.nnz < b.nnz;
            return a.col > b.col;
        });

        // Greedy maximal disjoint partition into J_2.
        std::vector<uint8_t> row_covered(ns, 0);
        std::vector<uint8_t> in_j2(fs, 0);
        std::vector<double> col_alpha(fs, 0.0);
        int p2_cnt = 0;
        for (const auto& c : cands) {
            bool disjoint = true;
            for (size_t i = 0; i < ns; ++i) {
                if (x_in_rowmajor[i * fs + static_cast<size_t>(c.col)] != 0.0 && row_covered[i]) {
                    disjoint = false;
                    break;
                }
            }
            if (!disjoint) continue;
            in_j2[static_cast<size_t>(c.col)] = 1;
            col_alpha[static_cast<size_t>(c.col)] = c.alpha;
            ++p2_cnt;
            for (size_t i = 0; i < ns; ++i) {
                if (x_in_rowmajor[i * fs + static_cast<size_t>(c.col)] != 0.0) {
                    row_covered[i] = 1;
                }
            }
        }

        const int p1_cnt = f_in - p2_cnt;
        if (p2_cnt < std::max(8, f_in / 3) || p1_cnt > MAX_P1) {
            return false;
        }

        // Populate partition metadata in deterministic ascending original column order.
        out.n = n_in;
        out.f = f_in;
        out.p1 = p1_cnt;
        out.p2 = p2_cnt;
        out.j1_cols.reserve(static_cast<size_t>(p1_cnt));
        out.j2_cols.reserve(static_cast<size_t>(p2_cnt));
        out.alpha2.reserve(static_cast<size_t>(p2_cnt));
        out.inv_alpha2.reserve(static_cast<size_t>(p2_cnt));
        for (int j = 0; j < f_in; ++j) {
            if (in_j2[static_cast<size_t>(j)]) {
                out.j2_cols.push_back(j);
                const double a = col_alpha[static_cast<size_t>(j)];
                out.alpha2.push_back(a);
                out.inv_alpha2.push_back(1.0 / a);
            } else {
                out.j1_cols.push_back(j);
            }
        }

        // Build row-to-block assignment, block sizes, orthonormal scales gamma_b = sqrt(N / n_b), and CSR.
        out.b_of_i.assign(ns, -1);
        out.n_b.assign(static_cast<size_t>(p2_cnt), 0);
        for (int b = 0; b < p2_cnt; ++b) {
            const size_t col = static_cast<size_t>(out.j2_cols[static_cast<size_t>(b)]);
            int32_t cnt = 0;
            for (size_t i = 0; i < ns; ++i) {
                if (x_in_rowmajor[i * fs + col] != 0.0) {
                    out.b_of_i[i] = static_cast<int32_t>(b);
                    ++cnt;
                }
            }
            out.n_b[static_cast<size_t>(b)] = cnt;
        }
        out.gamma_b.resize(static_cast<size_t>(p2_cnt));
        out.inv_nb.resize(static_cast<size_t>(p2_cnt));
        const double nd = static_cast<double>(n_in);
        for (int b = 0; b < p2_cnt; ++b) {
            const double nb = static_cast<double>(out.n_b[static_cast<size_t>(b)]);
            out.inv_nb[static_cast<size_t>(b)] = 1.0 / nb;
            out.gamma_b[static_cast<size_t>(b)] = std::sqrt(nd / nb);
        }
        out.rebuild_csr();

        // Step 2: Handle p1 == 0 cleanly (pure disjoint block design, r1 == 0).
        if (p1_cnt == 0) {
            out.r1 = 0;
            out.rank = p2_cnt;
            out.active = true;
            return true;
        }

        // Step 3: Within-block demeaning of X_1 with exact origin-shift & shift-in-block guards.
        // When 1 in col(X) (full partition n_ref == 0, explicit nonzero constant column in J_1,
        // OR multi-column implicit intercept X_in * imp_u == 1_N reduced via invertible E_imp),
        // large common origins (e.g. X[:, 0] += 1e14) are removed before MGS equilibration using
        // power-of-2 frexp/ldexp overflow protection so estimable slopes are never dropped.
        const size_t p1s = static_cast<size_t>(p1_cnt);
        const size_t p2s = static_cast<size_t>(p2_cnt);
        const bool has_full_partition = (out.blk_starts[p2s] == n_in);
        out.const_j1 = -1;
        out.inv_const_val = 1.0;
        out.imp_u.clear();
        for (size_t k = 0; k < p1s; ++k) {
            const size_t col = static_cast<size_t>(out.j1_cols[k]);
            const double v0 = x_in_rowmajor[col];
            if (v0 == 0.0) continue;
            bool is_const = true;
            for (size_t i = 1; i < ns; ++i) {
                if (x_in_rowmajor[i * fs + col] != v0) {
                    is_const = false;
                    break;
                }
            }
            if (is_const) {
                out.const_j1 = static_cast<int>(k);
                out.inv_const_val = 1.0 / v0;
                break;
            }
        }
        if (!has_full_partition && out.const_j1 < 0) {
            std::vector<double> u_imp = schur_detail::find_implicit_intercept(
                x_in_rowmajor, n_in, f_in, out.j1_cols, out.j2_cols,
                out.inv_alpha2, out.b_of_i, out.blk_starts, out.blk_rows);
            if (!u_imp.empty()) {
                int best_k = -1;
                double best_contrib = 0.0;
                for (size_t k = 0; k < p1s; ++k) {
                    const size_t col = static_cast<size_t>(out.j1_cols[k]);
                    const double uk = std::abs(u_imp[col]);
                    if (uk == 0.0) continue;
                    double pk = 0.0;
                    for (size_t i = 0; i < ns; ++i) {
                        const double av = std::abs(x_in_rowmajor[i * fs + col]);
                        if (av > pk) pk = av;
                    }
                    const double contrib = uk * pk;
                    if (std::isfinite(contrib) && contrib > best_contrib) {
                        best_contrib = contrib;
                        best_k = static_cast<int>(k);
                    }
                }
                if (best_k >= 0) {
                    out.imp_u = std::move(u_imp);
                    out.const_j1 = best_k;
                    out.inv_const_val = 1.0;
                }
            }
        }
        const bool has_global_one = has_full_partition || (out.const_j1 >= 0);

        out.shift1.assign(p1s, 0.0);
        out.block_means.assign(p2s * p1s, 0.0);
        out.s1.assign(p1s, 1.0);
        std::vector<std::vector<double>> x1p_sc(p1s, std::vector<double>(ns, 0.0));

        for (size_t k = 0; k < p1s; ++k) {
            const size_t col = static_cast<size_t>(out.j1_cols[k]);
            const bool is_virt_one = (!out.imp_u.empty() && static_cast<int>(k) == out.const_j1);
            auto col_val = [&](size_t i) -> double {
                return is_virt_one ? 1.0 : x_in_rowmajor[i * fs + col];
            };

            const double x_first = col_val(0);
            double max_abs = 0.0;
            bool is_nonconst = false;
            for (size_t i = 0; i < ns; ++i) {
                const double val = col_val(i);
                if (val != x_first) is_nonconst = true;
                const double av = std::abs(val);
                if (av > max_abs) max_abs = av;
            }

            // Overflow-safe exact power-of-2 exponent for frexp/ldexp when |X| > 1e300.
            int exp_sc = 0;
            if (max_abs > 0.0) std::frexp(max_abs, &exp_sc);
            const bool need_ldexp = (max_abs > 1e300);

            // Equilibration scale s1[k]: when 1 in col(X) and column is non-constant,
            // use origin-shifted peak max_i |X[i, col] - X[0, col]| (Sterbenz-exact via ldexp)
            // whenever finite and strictly smaller than max_abs.
            double sc = (max_abs > 0.0) ? max_abs : 1.0;
            bool valid_sh = false;
            double peak_diff_s = 0.0;
            if (has_global_one && is_nonconst && max_abs > 0.0) {
                const double x0_s = need_ldexp ? std::ldexp(x_first, -exp_sc) : x_first;
                double peak_diff = 0.0;
                for (size_t i = 0; i < ns; ++i) {
                    const double vi = col_val(i);
                    const double d = std::abs((need_ldexp ? std::ldexp(vi, -exp_sc) : vi) - x0_s);
                    if (d > peak_diff) peak_diff = d;
                }
                const double sc_sh = need_ldexp ? std::ldexp(peak_diff, exp_sc) : peak_diff;
                if (sc_sh > 0.0 && std::isfinite(sc_sh) && sc_sh < max_abs) {
                    sc = sc_sh;
                    valid_sh = true;
                    peak_diff_s = peak_diff;
                }
            }

            // Apply explicit shear into const_j1 ONLY when !has_full_partition && const_j1 >= 0
            // AND origin-shifted range sc_sh is finite and strictly smaller than max_abs
            // (prevents block_means overflow on opposite-sign +/-1e308 covariates).
            const bool apply_shear = (!has_full_partition && out.const_j1 >= 0
                                      && static_cast<int>(k) != out.const_j1
                                      && is_nonconst && valid_sh);
            const double sh_k = apply_shear ? x_first : 0.0;
            out.shift1[k] = sh_k;
            out.s1[k] = sc;
            const double inv_sc = 1.0 / sc;
            const double scale_adj = need_ldexp
                ? (1.0 / (valid_sh ? peak_diff_s : std::ldexp(sc, -exp_sc)))
                : inv_sc;

            // Assigned blocks: shift by first row x0 in block (with ldexp guard for >1e300).
            for (size_t b = 0; b < p2s; ++b) {
                const int32_t s_idx = out.blk_starts[b];
                const int32_t e_idx = out.blk_starts[b + 1u];
                const int32_t i0 = out.blk_rows[static_cast<size_t>(s_idx)];
                const double raw_x0 = col_val(static_cast<size_t>(i0));
                if (need_ldexp) {
                    const double x0_s = std::ldexp(raw_x0, -exp_sc);
                    const double sh_s = std::ldexp(sh_k, -exp_sc);
                    double sum_diff_s = 0.0;
                    for (int32_t t = s_idx; t < e_idx; ++t) {
                        const int32_t row = out.blk_rows[static_cast<size_t>(t)];
                        sum_diff_s += std::ldexp(col_val(static_cast<size_t>(row)), -exp_sc) - x0_s;
                    }
                    const double mean_diff_s = sum_diff_s * out.inv_nb[b];
                    out.block_means[b * p1s + k] = std::ldexp((x0_s - sh_s) + mean_diff_s, exp_sc);
                    for (int32_t t = s_idx; t < e_idx; ++t) {
                        const int32_t row = out.blk_rows[static_cast<size_t>(t)];
                        const double diff_s =
                            (std::ldexp(col_val(static_cast<size_t>(row)), -exp_sc) - x0_s) - mean_diff_s;
                        x1p_sc[k][static_cast<size_t>(row)] = diff_s * scale_adj;
                    }
                } else {
                    const double x0 = raw_x0 - sh_k;
                    double sum_diff = 0.0;
                    for (int32_t t = s_idx; t < e_idx; ++t) {
                        const int32_t row = out.blk_rows[static_cast<size_t>(t)];
                        sum_diff += (col_val(static_cast<size_t>(row)) - raw_x0);
                    }
                    const double mean_diff = sum_diff * out.inv_nb[b];
                    out.block_means[b * p1s + k] = x0 + mean_diff;
                    for (int32_t t = s_idx; t < e_idx; ++t) {
                        const int32_t row = out.blk_rows[static_cast<size_t>(t)];
                        const double diff = (col_val(static_cast<size_t>(row)) - raw_x0) - mean_diff;
                        x1p_sc[k][static_cast<size_t>(row)] = diff * inv_sc;
                    }
                }
            }
            // Unassigned reference rows (b_of_i[i] == -1): shifted by sh_k (zero if no shear).
            for (int32_t t = out.blk_starts[p2s]; t < n_in; ++t) {
                const int32_t row = out.blk_rows[static_cast<size_t>(t)];
                const double val = col_val(static_cast<size_t>(row));
                if (need_ldexp) {
                    const double diff_s = std::ldexp(val, -exp_sc) - std::ldexp(sh_k, -exp_sc);
                    x1p_sc[k][static_cast<size_t>(row)] = diff_s * scale_adj;
                } else {
                    x1p_sc[k][static_cast<size_t>(row)] = (val - sh_k) * inv_sc;
                }
            }
        }

        auto demean_q2 = [&](std::vector<double>& v) {
            for (size_t b = 0; b < p2s; ++b) {
                const int32_t s_idx = out.blk_starts[b];
                const int32_t e_idx = out.blk_starts[b + 1u];
                double sum = 0.0;
                for (int32_t t = s_idx; t < e_idx; ++t) {
                    sum += v[static_cast<size_t>(out.blk_rows[static_cast<size_t>(t)])];
                }
                const double mean = sum * out.inv_nb[b];
                for (int32_t t = s_idx; t < e_idx; ++t) {
                    v[static_cast<size_t>(out.blk_rows[static_cast<size_t>(t)])] -= mean;
                }
            }
        };

        // Step 4: Rank-revealing column-pivoted 2-pass MGS on x1p_sc (mirrors observed_basis).
        std::vector<std::vector<double>> residuals = x1p_sc;
        std::vector<size_t> remaining(p1s);
        std::iota(remaining.begin(), remaining.end(), 0);
        std::vector<std::vector<double>> columns;
        std::vector<std::vector<double>> coefficients;
        columns.reserve(p1s);
        coefficients.reserve(p1s);

        const double sqrt_n = std::sqrt(nd);
        const double eps_mgs = 1024.0 * std::numeric_limits<double>::epsilon() * sqrt_n;
        const double rank_tol =
            std::numeric_limits<double>::epsilon() * static_cast<double>(std::max(n_in, f_in)) * sqrt_n;

        while (!remaining.empty()) {
            auto energy = [&](size_t j) {
                double e = 0.0;
                for (double val : residuals[j]) e += val * val;
                return e;
            };
            auto pivot_it = std::max_element(remaining.begin(), remaining.end(),
                [&](size_t a, size_t b) { return energy(a) < energy(b); });
            const size_t j = *pivot_it;
            remaining.erase(pivot_it);

            std::vector<double> v = x1p_sc[j];
            std::vector<double> b_coef(p1s, 0.0);
            std::vector<double> err_b(p1s, 0.0);
            b_coef[j] = 1.0;

            for (int pass = 0; pass < 2; ++pass) {
                for (size_t k = 0; k < columns.size(); ++k) {
                    double v_norm2 = 0.0;
                    double dot = 0.0;
                    for (size_t i = 0; i < ns; ++i) {
                        v_norm2 += v[i] * v[i];
                        dot += v[i] * columns[k][i];
                    }
                    const double step_err = eps_mgs * std::sqrt(v_norm2);
                    for (size_t i = 0; i < ns; ++i) v[i] -= dot * columns[k][i];
                    for (size_t h = 0; h < p1s; ++h) {
                        const double ck = std::abs(coefficients[k][h]);
                        err_b[h] += step_err * ck + eps_mgs * std::abs(dot) * ck;
                        b_coef[h] -= dot * coefficients[k][h];
                    }
                }
                demean_q2(v);
            }

            double norm2 = 0.0;
            for (double val : v) norm2 += val * val;
            const double norm = std::sqrt(norm2);

            if (norm > rank_tol) {
                const double inv_norm = 1.0 / norm;
                for (double& val : v) val *= inv_norm;
                for (double& val : b_coef) val *= inv_norm;
                for (size_t other : remaining) {
                    auto& rvec = residuals[other];
                    double proj = 0.0;
                    for (size_t i = 0; i < ns; ++i) proj += v[i] * rvec[i];
                    for (size_t i = 0; i < ns; ++i) rvec[i] -= proj * v[i];
                }
                columns.push_back(std::move(v));
                coefficients.push_back(std::move(b_coef));
            } else {
                out.dropped_j1.push_back(static_cast<int>(j));
                out.raw_null_b.push_back(b_coef);
                out.raw_null_err.push_back(err_b);

                // Lift dropped null direction v1_sh[h] = b_coef[h] / s1[h] across ALL f columns:
                //   v1 = E_sh * v1_sh,  v_null[J2[b]] = -(1 / alpha_b) * M_sh[b, :] * v1_sh.
                std::vector<double> v_null(fs, 0.0);
                std::vector<double> v1_sh(p1s, 0.0);
                for (size_t h = 0; h < p1s; ++h) {
                    v1_sh[h] = b_coef[h] / out.s1[h];
                    v_null[static_cast<size_t>(out.j1_cols[h])] = v1_sh[h];
                }
                if (!has_full_partition && out.const_j1 >= 0) {
                    const size_t cj = static_cast<size_t>(out.const_j1);
                    double corr = 0.0;
                    for (size_t h = 0; h < p1s; ++h) {
                        if (h != cj && out.shift1[h] != 0.0) corr += out.shift1[h] * v1_sh[h];
                    }
                    v_null[static_cast<size_t>(out.j1_cols[cj])] -= corr * out.inv_const_val;
                }
                for (size_t b = 0; b < p2s; ++b) {
                    double mv = 0.0;
                    const double* mb = out.block_means.data() + b * p1s;
                    for (size_t h = 0; h < p1s; ++h) mv += mb[h] * v1_sh[h];
                    v_null[static_cast<size_t>(out.j2_cols[b])] = -mv * out.inv_alpha2[b];
                }
                if (!out.imp_u.empty()) {
                    const size_t js = static_cast<size_t>(out.j1_cols[static_cast<size_t>(out.const_j1)]);
                    const double lv = v_null[js];
                    if (lv != 0.0) {
                        v_null[js] = 0.0;
                        for (size_t h = 0; h < fs; ++h) v_null[h] += lv * out.imp_u[h];
                    }
                }
                // Orthonormalize v_null against existing out.nulls (2-pass MGS in R^f).
                for (int pass = 0; pass < 2; ++pass) {
                    for (const auto& nv : out.nulls) {
                        double dot = 0.0;
                        for (size_t h = 0; h < fs; ++h) dot += nv[h] * v_null[h];
                        for (size_t h = 0; h < fs; ++h) v_null[h] -= dot * nv[h];
                    }
                }
                double n_norm = 0.0;
                for (double val : v_null) n_norm = std::hypot(n_norm, val);
                if (n_norm > 0.0) {
                    for (double& val : v_null) val /= n_norm;
                    out.nulls.push_back(std::move(v_null));
                }
            }
        }

        // Assemble Q_1 (row-major N x r1, Q_1[:, m] = sqrt(N) * columns[m])
        // and T_1 (t1[m * p1 + h] = sqrt(N) * coefficients[m][h] / s1[h]) so Q_1 = X_{1,perp} * T_1.
        out.r1 = static_cast<int>(columns.size());
        out.rank = out.r1 + out.p2;
        const size_t r1s = static_cast<size_t>(out.r1);
        out.q1.assign(ns * r1s, 0.0);
        for (size_t i = 0; i < ns; ++i) {
            double* qi = out.q1.data() + i * r1s;
            for (size_t m = 0; m < r1s; ++m) {
                qi[m] = sqrt_n * columns[m][i];
            }
        }
        out.t1.assign(r1s * p1s, 0.0);
        for (size_t m = 0; m < r1s; ++m) {
            double* tm = out.t1.data() + m * p1s;
            for (size_t h = 0; h < p1s; ++h) {
                tm[h] = sqrt_n * coefficients[m][h] / out.s1[h];
            }
        }

        out.active = true;
        return true;
    }

    // Exact contrast map: c_in (length f) -> (c_q1 (length r1), c_q2 (length p2), estimable).
    // Satisfies c_q1^T beta_q1 + c_q2^T beta_q2 == c_in^T beta_in for every estimable contrast.
    // Never assumes c_q2 == 0.
    void map_contrast(const double* c_in, double* c_q1, double* c_q2, bool& estimable) const {
        estimable = true;
        double c_max = 0.0;
        for (int j = 0; j < f; ++j) {
            const double v = std::abs(c_in[j]);
            if (!std::isfinite(v)) {
                estimable = false;
                if (c_q1 && r1 > 0) std::fill(c_q1, c_q1 + r1, 0.0);
                if (c_q2 && p2 > 0) std::fill(c_q2, c_q2 + p2, 0.0);
                return;
            }
            if (v > c_max) c_max = v;
        }

        const size_t p1s = static_cast<size_t>(p1);
        const size_t p2s = static_cast<size_t>(p2);
        const size_t r1s = static_cast<size_t>(r1);

        if (c_q2) {
            for (size_t b = 0; b < p2s; ++b) {
                const double c2b = c_in[j2_cols[b]];
                c_q2[b] = gamma_b[b] * inv_alpha2[b] * c2b;
            }
        }

        if (p1 == 0) return;

        double tilde_c1[MAX_P1];
        double tilde_c1_abs[MAX_P1];
        const bool has_imp = !imp_u.empty();
        double c_jstar = 0.0;
        double c_jstar_abs = 0.0;
        if (has_imp) {
            const size_t fs = static_cast<size_t>(f);
            for (size_t j = 0; j < fs; ++j) {
                if (imp_u[j] == 0.0) continue;
                const double prod = c_in[j] * imp_u[j];
                c_jstar += prod;
                c_jstar_abs += std::abs(prod);
            }
            if (!std::isfinite(c_jstar) || !std::isfinite(c_jstar_abs)) {
                estimable = false;
                if (c_q1 && r1 > 0) std::fill(c_q1, c_q1 + r1, 0.0);
                if (c_q2 && p2 > 0) std::fill(c_q2, c_q2 + p2, 0.0);
                return;
            }
        }
        const double c_const = (const_j1 >= 0 && blk_starts[p2s] < n)
            ? ((has_imp ? c_jstar : c_in[j1_cols[static_cast<size_t>(const_j1)]]) * inv_const_val)
            : 0.0;
        for (size_t h = 0; h < p1s; ++h) {
            const bool is_js = (has_imp && static_cast<int>(h) == const_j1);
            const double c1h = is_js ? c_jstar : c_in[j1_cols[h]];
            const double c1h_abs = is_js ? c_jstar_abs : std::abs(c1h);
            const double sh_term = (shift1[h] != 0.0) ? (shift1[h] * c_const) : 0.0;
            tilde_c1[h] = c1h - sh_term;
            tilde_c1_abs[h] = c1h_abs + std::abs(sh_term);
        }
        for (size_t b = 0; b < p2s; ++b) {
            const double c2b = c_in[j2_cols[b]];
            if (c2b == 0.0) continue;
            const double fac = c2b * inv_alpha2[b];
            const double abs_fac = std::abs(fac);
            const double* mb = block_means.data() + b * p1s;
            for (size_t h = 0; h < p1s; ++h) {
                tilde_c1[h] -= fac * mb[h];
                tilde_c1_abs[h] += abs_fac * std::abs(mb[h]);
            }
        }

        if (c_max > 0.0 && !raw_null_b.empty()) {
            for (size_t d = 0; d < raw_null_b.size(); ++d) {
                const auto& rb = raw_null_b[d];
                const auto& eb = raw_null_err[d];
                double err = 0.0;
                double bound = 0.0;
                for (size_t h = 0; h < p1s; ++h) {
                    const double inv_s = 1.0 / s1[h];
                    err += rb[h] * (tilde_c1[h] * inv_s);
                    bound += (1e-8 * std::abs(rb[h]) + eb[h]) * (tilde_c1_abs[h] * inv_s);
                }
                if (std::abs(err) > bound) {
                    estimable = false;
                }
            }
        }

        if (c_q1 && r1 > 0) {
            for (size_t m = 0; m < r1s; ++m) {
                const double* tm = t1.data() + m * p1s;
                double s = 0.0;
                for (size_t h = 0; h < p1s; ++h) s += tm[h] * tilde_c1[h];
                c_q1[m] = s;
            }
        }
    }

    void map_contrast(
        const std::vector<double>& c_in,
        std::vector<double>& c_q1, std::vector<double>& c_q2, bool& estimable
    ) const {
        c_q1.assign(static_cast<size_t>(r1), 0.0);
        c_q2.assign(static_cast<size_t>(p2), 0.0);
        map_contrast(c_in.data(), r1 > 0 ? c_q1.data() : nullptr, p2 > 0 ? c_q2.data() : nullptr, estimable);
    }

    // Exact minimum-norm coefficient restoration: (beta_q1, beta_q2) -> beta_in (length f).
    // Guarantees X_in * beta_in == Q_1 * beta_q1 + Q_2 * beta_q2 AND beta_in perp ker(X_in).
    void restore_beta(const double* beta_q1, const double* beta_q2, double* beta_in) const {
        const size_t p1s = static_cast<size_t>(p1);
        const size_t p2s = static_cast<size_t>(p2);
        const size_t r1s = static_cast<size_t>(r1);
        const size_t fs = static_cast<size_t>(f);

        double beta1[MAX_P1];
        for (size_t h = 0; h < p1s; ++h) beta1[h] = 0.0;
        if (beta_q1 && r1 > 0) {
            for (size_t m = 0; m < r1s; ++m) {
                const double bqm = beta_q1[m];
                const double* tm = t1.data() + m * p1s;
                for (size_t h = 0; h < p1s; ++h) beta1[h] += tm[h] * bqm;
            }
        }
        for (size_t h = 0; h < p1s; ++h) {
            beta_in[j1_cols[h]] = beta1[h];
        }
        if (const_j1 >= 0 && blk_starts[p2s] < n) {
            const size_t cj = static_cast<size_t>(const_j1);
            double corr = 0.0;
            for (size_t h = 0; h < p1s; ++h) {
                if (h != cj && shift1[h] != 0.0) corr += shift1[h] * beta1[h];
            }
            beta_in[j1_cols[cj]] -= corr * inv_const_val;
        }

        for (size_t b = 0; b < p2s; ++b) {
            double mb_dot = 0.0;
            if (p1 > 0) {
                const double* mb = block_means.data() + b * p1s;
                for (size_t h = 0; h < p1s; ++h) mb_dot += mb[h] * beta1[h];
            }
            const double bq2b = beta_q2 ? beta_q2[b] : 0.0;
            beta_in[j2_cols[b]] = (gamma_b[b] * bq2b - mb_dot) * inv_alpha2[b];
        }

        if (!imp_u.empty()) {
            const size_t js = static_cast<size_t>(j1_cols[static_cast<size_t>(const_j1)]);
            const double lv = beta_in[js];
            if (lv != 0.0) {
                beta_in[js] = 0.0;
                for (size_t j = 0; j < fs; ++j) beta_in[j] += lv * imp_u[j];
            }
        }

        if (!nulls.empty()) {
            for (int pass = 0; pass < 2; ++pass) {
                for (const auto& nv : nulls) {
                    double dot = 0.0;
                    for (size_t j = 0; j < fs; ++j) dot += nv[j] * beta_in[j];
                    for (size_t j = 0; j < fs; ++j) beta_in[j] -= dot * nv[j];
                }
            }
        }
    }

    // Evaluate linear predictor eta[i] = offset[i] + q1[i,:] . b1 + 1[b(i)>=0] * gamma_{b(i)} * b2[b(i)].
    void linear_predictor(const double* b1, const double* b2, const double* offset, double* eta_out) const {
        const size_t r1s = static_cast<size_t>(r1);
        for (int i = 0; i < n; ++i) {
            double eta = offset ? offset[i] : 0.0;
            if (r1 > 0 && b1) {
                const double* qi = q1.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) eta += qi[r] * b1[r];
            }
            const int32_t b = b_of_i[static_cast<size_t>(i)];
            if (b >= 0 && b2) {
                eta += gamma_b[static_cast<size_t>(b)] * b2[b];
            }
            eta_out[i] = eta;
        }
    }

    // Evaluate max_i |q1[i,:] . d1 + 1[b(i)>=0] * gamma_{b(i)} * d2[b(i)]|.
    double predictor_step(const double* d1, const double* d2) const {
        const size_t r1s = static_cast<size_t>(r1);
        double peak = 0.0;
        for (int i = 0; i < n; ++i) {
            double v = 0.0;
            if (r1 > 0 && d1) {
                const double* qi = q1.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) v += qi[r] * d1[r];
            }
            const int32_t b = b_of_i[static_cast<size_t>(i)];
            if (b >= 0 && d2) {
                v += gamma_b[static_cast<size_t>(b)] * d2[b];
            }
            const double av = std::abs(v);
            if (av > peak) peak = av;
        }
        return peak;
    }

    // Accumulate gradient g = Q^T g_sc into (g1_out (r1), g2_out (p2)) in O(N r1) via CSR blocks.
    void accumulate_grad(const double* g_sc, double* g1_out, double* g2_out) const {
        const size_t r1s = static_cast<size_t>(r1);
        const size_t p2s = static_cast<size_t>(p2);
        if (g1_out && r1 > 0) std::fill(g1_out, g1_out + r1s, 0.0);
        for (size_t b = 0; b < p2s; ++b) {
            const int32_t s_idx = blk_starts[b];
            const int32_t e_idx = blk_starts[b + 1u];
            double sg = 0.0;
            for (int32_t t = s_idx; t < e_idx; ++t) {
                const int32_t i = blk_rows[static_cast<size_t>(t)];
                const double gi = g_sc[i];
                sg += gi;
                if (g1_out && r1 > 0) {
                    const double* qi = q1.data() + static_cast<size_t>(i) * r1s;
                    for (size_t r = 0; r < r1s; ++r) g1_out[r] += gi * qi[r];
                }
            }
            if (g2_out) g2_out[b] = gamma_b[b] * sg;
        }
        if (g1_out && r1 > 0) {
            for (int32_t t = blk_starts[p2s]; t < n; ++t) {
                const int32_t i = blk_rows[static_cast<size_t>(t)];
                const double gi = g_sc[i];
                const double* qi = q1.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) g1_out[r] += gi * qi[r];
            }
        }
    }
};

struct SchurFeWorkspace {
    const SchurFeDesign* design = nullptr;
    int n = 0;
    int r1 = 0;
    int p2 = 0;
    int rank = 0;

    // --- Active lambda >= 0 Cholesky Schur factorization buffers ---
    bool factor_ok = false;
    bool u_ready = false;
    double factored_reg = 0.0;
    std::vector<double> w_sum_b;    // size p2: sum_{i in B_b} w_i
    std::vector<double> d0_b;       // size p2: gamma_b^2 * w_sum_b
    std::vector<double> d_b;        // size p2: d0_b + reg
    std::vector<double> inv_d;      // size p2: 1 / d_b
    std::vector<double> tau_b;      // size p2: gamma_b^2 / d_b
    std::vector<double> qbar_b;     // size p2 * r1: weighted within-block mean of q1
    std::vector<double> A0;         // size r1 * r1: Q_1^T W Q_1
    std::vector<double> A;          // size r1 * r1: A0 + reg * I
    std::vector<double> B;          // size p2 * r1: B[b, r] = gamma_b * sum_{i in B_b} w_i q1[i, r]
    std::vector<double> S0;         // size r1 * r1: centered zero-cancellation Schur complement
    std::vector<double> S;          // size r1 * r1: A - B D^{-1} B^T
    std::vector<double> L_S;        // size r1 * r1: lower Cholesky factor of S
    std::vector<double> u_mat;      // size n * r1: u_i = L_S^{-1} q_tilde_i
    std::vector<double> solve_rhs1; // size r1
    std::vector<double> solve_y1;   // size r1

    // --- Empty-arm exact projection scratch buffers (zero alloc per gene) ---
    std::vector<int32_t> ea_pos_cnt;    // size p2
    std::vector<double> ea_q1_pos_mean; // size p2 * r1 (in Q_unit = Q / sqrt(N) coords)
    std::vector<double> ea_basis;       // size r1 * r1
    std::vector<double> ea_E;           // size r1 * r1
    std::vector<double> ea_G1;          // size r1 * r1
    std::vector<double> ea_EG;          // size r1 * r1
    std::vector<double> ea_EGE;         // size r1 * r1
    std::vector<double> ea_L;           // size r1 * r1
    std::vector<double> ea_rhs1;        // size r1
    std::vector<double> ea_rhsE;        // size r1
    std::vector<double> ea_zE;          // size r1
    std::vector<double> ea_d1;          // size r1
    std::vector<double> ea_tmp;         // size r1

    // --- Stefanski-Boos hat_grad & Woodbury scratch buffers ---
    std::vector<double> sb_M;   // size r1 * r1
    std::vector<double> sb_xi;  // size p2 * r1
    std::vector<double> sb_sig; // size p2
    int sb_cap = 0;
    int sb_n_active = 0;
    bool sb_factor_ok = false;
    std::vector<double> sb_WU;  // size sb_cap * rank
    std::vector<double> sb_MW;  // size sb_cap * sb_cap (LU factored in-place)
    std::vector<int> sb_piv;    // size sb_cap
    std::vector<double> sb_rhs; // size sb_cap
    std::vector<double> sb_y;   // size sb_cap
    std::vector<double> sb_vg1; // size r1
    std::vector<double> sb_vg2; // size p2

    // --- HC2 tr((H^{-1} G)^2) scratch buffers ---
    std::vector<double> hc2_M;  // size r1 * r1
    std::vector<double> hc2_vb; // size r1

    // --- Exact lambda == 0 Moore-Penrose pseudoinverse buffers (disjoint from factor()!) ---
    bool pinv_ready = false;
    bool pinv_used_dense_fallback = false;
    int pinv_rank = 0;
    std::vector<uint8_t> pinv_active_b; // size p2 (non-deflated active blocks)
    std::vector<double> pinv_d_b;       // size p2
    std::vector<double> pinv_inv_d;     // size p2
    std::vector<double> pinv_tau_b;     // size p2
    std::vector<double> pinv_B;         // size p2 * r1
    std::vector<double> pinv_A;         // size r1 * r1
    std::vector<double> pinv_S;         // size r1 * r1
    std::vector<double> pinv_work;      // size r1 * r1
    std::vector<double> pinv_eig;       // size r1
    std::vector<double> pinv_U;         // size r1 * r1
    std::vector<double> pinv_inv_eig;   // size r1 (1 / lambda_j for certified SPD S)
    std::vector<double> pinv_tmp1;      // size r1
    std::vector<double> pinv_tmp2;      // size r1
    std::vector<double> pinv_v1;        // size r1
    std::vector<double> pinv_v2;        // size p2

    // Zero-block-deflated spectral fallback buffers (allocated lazily ONLY when triggered).
    int pinv_sub_m = 0;                     // r1 + p2_nonzero
    double pinv_dense_cutoff = 0.0;         // 1e-12 * max_k |eig_k(H_+)|
    std::vector<int> pinv_b_to_sub;         // size p2: index in [r1, pinv_sub_m) or -1 if zero-deflated
    std::vector<int> pinv_sub_to_b;         // size p2: original block index for each non-zero block
    std::vector<double> pinv_dense_H;       // size pinv_sub_m * pinv_sub_m
    std::vector<double> pinv_dense_work;    // size pinv_sub_m * pinv_sub_m
    std::vector<double> pinv_dense_eig;     // size pinv_sub_m
    std::vector<double> pinv_dense_U;       // size pinv_sub_m * pinv_sub_m
    std::vector<double> pinv_dense_vec;     // size pinv_sub_m
    std::vector<double> pinv_dense_out;     // size pinv_sub_m

    SchurFeWorkspace() = default;
    explicit SchurFeWorkspace(const SchurFeDesign& d, int max_sb_groups = 16) {
        init(d, max_sb_groups);
    }

    void init(const SchurFeDesign& d, int max_sb_groups = 16) {
        design = &d;
        n = d.n;
        r1 = d.r1;
        p2 = d.p2;
        rank = d.rank;
        factor_ok = false;
        u_ready = false;
        pinv_ready = false;
        pinv_used_dense_fallback = false;

        const size_t ns = static_cast<size_t>(n);
        const size_t r1s = static_cast<size_t>(r1);
        const size_t p2s = static_cast<size_t>(p2);

        w_sum_b.assign(p2s, 0.0);
        d0_b.assign(p2s, 0.0);
        d_b.assign(p2s, 0.0);
        inv_d.assign(p2s, 0.0);
        tau_b.assign(p2s, 0.0);
        qbar_b.assign(p2s * r1s, 0.0);
        A0.assign(r1s * r1s, 0.0);
        A.assign(r1s * r1s, 0.0);
        B.assign(p2s * r1s, 0.0);
        S0.assign(r1s * r1s, 0.0);
        S.assign(r1s * r1s, 0.0);
        L_S.assign(r1s * r1s, 0.0);
        u_mat.assign(ns * r1s, 0.0);
        solve_rhs1.assign(r1s, 0.0);
        solve_y1.assign(r1s, 0.0);

        ea_pos_cnt.assign(p2s, 0);
        ea_q1_pos_mean.assign(p2s * r1s, 0.0);
        ea_basis.assign(r1s * r1s, 0.0);
        ea_E.assign(r1s * r1s, 0.0);
        ea_G1.assign(r1s * r1s, 0.0);
        ea_EG.assign(r1s * r1s, 0.0);
        ea_EGE.assign(r1s * r1s, 0.0);
        ea_L.assign(r1s * r1s, 0.0);
        ea_rhs1.assign(r1s, 0.0);
        ea_rhsE.assign(r1s, 0.0);
        ea_zE.assign(r1s, 0.0);
        ea_d1.assign(r1s, 0.0);
        ea_tmp.assign(r1s, 0.0);

        sb_M.assign(r1s * r1s, 0.0);
        sb_xi.assign(p2s * r1s, 0.0);
        sb_sig.assign(p2s, 0.0);
        sb_vg1.assign(r1s, 0.0);
        sb_vg2.assign(p2s, 0.0);
        reserve_sb(max_sb_groups);

        hc2_M.assign(r1s * r1s, 0.0);
        hc2_vb.assign(r1s, 0.0);

        pinv_active_b.assign(p2s, 0);
        pinv_d_b.assign(p2s, 0.0);
        pinv_inv_d.assign(p2s, 0.0);
        pinv_tau_b.assign(p2s, 0.0);
        pinv_B.assign(p2s * r1s, 0.0);
        pinv_A.assign(r1s * r1s, 0.0);
        pinv_S.assign(r1s * r1s, 0.0);
        pinv_work.assign(r1s * r1s, 0.0);
        pinv_eig.assign(r1s, 0.0);
        pinv_U.assign(r1s * r1s, 0.0);
        pinv_inv_eig.assign(r1s, 0.0);
        pinv_tmp1.assign(r1s, 0.0);
        pinv_tmp2.assign(r1s, 0.0);
        pinv_v1.assign(r1s, 0.0);
        pinv_v2.assign(p2s, 0.0);
        pinv_b_to_sub.assign(p2s, -1);
        pinv_sub_to_b.assign(p2s, -1);
    }

    void reserve_sb(int max_groups) {
        if (max_groups <= sb_cap) return;
        sb_cap = max_groups;
        const size_t cs = static_cast<size_t>(sb_cap);
        const size_t rs = static_cast<size_t>(rank);
        sb_WU.assign(cs * rs, 0.0);
        sb_MW.assign(cs * cs, 0.0);
        sb_piv.assign(cs, 0);
        sb_rhs.assign(cs, 0.0);
        sb_y.assign(cs, 0.0);
    }

    // -------------------------------------------------------------------------
    // 1. Exact OLS Leverages (O(N r1)): h_ols[i] = ||q1_i||^2 / N + 1[b(i)>=0] / n_{b(i)}.
    //    Outputs raw unclamped leverages in [0, 1].
    // -------------------------------------------------------------------------
    void ols_leverages(double* h_ols) const {
        const double inv_n = 1.0 / static_cast<double>(n);
        const size_t r1s = static_cast<size_t>(r1);
        for (int i = 0; i < n; ++i) {
            double q1_sq = 0.0;
            if (r1 > 0) {
                const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) q1_sq += qi[r] * qi[r];
            }
            const int32_t b = design->b_of_i[static_cast<size_t>(i)];
            h_ols[i] = q1_sq * inv_n + (b >= 0 ? design->inv_nb[static_cast<size_t>(b)] : 0.0);
        }
    }

    // Exact Mallows leverage weights matching mallows_leverage_weights in quickmaffs_core.cpp.
    void mallows_weights(double* h_w_out) const {
        const double thresh = std::min(
            0.5,
            std::max(3.0 * static_cast<double>(rank) / static_cast<double>(std::max(n, 1)), 0.025));
        const double inv_n = 1.0 / static_cast<double>(n);
        const size_t r1s = static_cast<size_t>(r1);
        for (int i = 0; i < n; ++i) {
            double q1_sq = 0.0;
            if (r1 > 0) {
                const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) q1_sq += qi[r] * qi[r];
            }
            const int32_t b = design->b_of_i[static_cast<size_t>(i)];
            const double hii = q1_sq * inv_n + (b >= 0 ? design->inv_nb[static_cast<size_t>(b)] : 0.0);
            h_w_out[i] = (hii > thresh) ? std::sqrt(thresh / std::max(hii, 1e-12)) : 1.0;
        }
    }

    // -------------------------------------------------------------------------
    // 2. Exact O(N r1^2 + r1^3) Metric-Projected empty_arm_direction (zero heap allocs).
    //    Matches quickmaffs_design.hpp:198-233 identically on ALL designs (including
    //    all-zero blocks, continuous sign-changing directions, and b_of_i == -1 rows;
    //    NO unsound empty-block shortcut).
    //    If pos_mask != nullptr, row i is positive iff pos_mask[i] != 0;
    //    otherwise row i is positive iff y[i] != 0.0.
    // -------------------------------------------------------------------------
    bool empty_arm_short_circuit(const double* y, const uint8_t* pos_mask = nullptr) {
        if (rank <= 0 || n <= 0) return false;
        const size_t r1s = static_cast<size_t>(r1);
        const size_t p2s = static_cast<size_t>(p2);

        auto is_zero = [&](int i) -> bool {
            return pos_mask ? (pos_mask[i] == 0) : (y[i] == 0.0);
        };

        // Pass 1 (O(N)): count zeros, per-block positive counts, and positive-row means of q_{1,u}.
        int n_zero = 0;
        bool any_empty_block = false;
        const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(n));
        if (r1 > 0) std::fill(ea_rhs1.begin(), ea_rhs1.end(), 0.0);

        for (size_t b = 0; b < p2s; ++b) {
            const int32_t s_idx = design->blk_starts[b];
            const int32_t e_idx = design->blk_starts[b + 1u];
            int32_t mb = 0;
            double* qm = (r1 > 0) ? (ea_q1_pos_mean.data() + b * r1s) : nullptr;
            if (qm) std::fill(qm, qm + r1s, 0.0);
            for (int32_t t = s_idx; t < e_idx; ++t) {
                const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                if (is_zero(i)) {
                    ++n_zero;
                    if (r1 > 0) {
                        const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                        for (size_t r = 0; r < r1s; ++r) ea_rhs1[r] += qi[r] * inv_sqrt_n;
                    }
                } else {
                    ++mb;
                    if (qm) {
                        const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                        for (size_t r = 0; r < r1s; ++r) qm[r] += qi[r] * inv_sqrt_n;
                    }
                }
            }
            ea_pos_cnt[b] = mb;
            if (mb == 0) {
                any_empty_block = true;
            } else if (qm) {
                const double inv_mb = 1.0 / static_cast<double>(mb);
                for (size_t r = 0; r < r1s; ++r) qm[r] *= inv_mb;
            }
        }
        for (int32_t t = design->blk_starts[p2s]; t < n; ++t) {
            const int32_t i = design->blk_rows[static_cast<size_t>(t)];
            if (is_zero(i)) {
                ++n_zero;
                if (r1 > 0) {
                    const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                    for (size_t r = 0; r < r1s; ++r) ea_rhs1[r] += qi[r] * inv_sqrt_n;
                }
            }
        }

        if (n_zero == 0) return false;
        if (r1 == 0) return any_empty_block;

        // Pass 2: Orthonormal basis B_1 of U_1 = V_+ cap (R^{r1} x {0}) via 2-pass MGS
        // on {q_{1,u,i} : i in P, b(i)==-1} union {q_{1,u,i} - qbar^+_{1,b} : i in P, m_b >= 2}.
        int basis_sz = 0;
        auto try_add_u1 = [&](const double* vec) -> bool {
            for (size_t r = 0; r < r1s; ++r) ea_tmp[r] = vec[r];
            for (int pass = 0; pass < 2; ++pass) {
                for (int k = 0; k < basis_sz; ++k) {
                    const double* bk = ea_basis.data() + static_cast<size_t>(k) * r1s;
                    double dot = 0.0;
                    for (size_t r = 0; r < r1s; ++r) dot += ea_tmp[r] * bk[r];
                    for (size_t r = 0; r < r1s; ++r) ea_tmp[r] -= dot * bk[r];
                }
            }
            double n2 = 0.0;
            for (size_t r = 0; r < r1s; ++r) n2 += ea_tmp[r] * ea_tmp[r];
            const double nm = std::sqrt(n2);
            if (nm > 1e-10) {
                const double inv_nm = 1.0 / nm;
                double* dst = ea_basis.data() + static_cast<size_t>(basis_sz) * r1s;
                for (size_t r = 0; r < r1s; ++r) dst[r] = ea_tmp[r] * inv_nm;
                ++basis_sz;
            }
            return basis_sz == r1;
        };

        for (int32_t t = design->blk_starts[p2s]; t < n && basis_sz < r1; ++t) {
            const int32_t i = design->blk_rows[static_cast<size_t>(t)];
            if (is_zero(i)) continue;
            const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
            for (size_t r = 0; r < r1s; ++r) ea_d1[r] = qi[r] * inv_sqrt_n;
            if (try_add_u1(ea_d1.data())) break;
        }
        for (size_t b = 0; b < p2s && basis_sz < r1; ++b) {
            if (ea_pos_cnt[b] < 2) continue;
            const double* qm = ea_q1_pos_mean.data() + b * r1s;
            const int32_t s_idx = design->blk_starts[b];
            const int32_t e_idx = design->blk_starts[b + 1u];
            for (int32_t t = s_idx; t < e_idx && basis_sz < r1; ++t) {
                const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                if (is_zero(i)) continue;
                const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) ea_d1[r] = qi[r] * inv_sqrt_n - qm[r];
                if (try_add_u1(ea_d1.data())) break;
            }
        }

        // Exact mathematical consequence: when dim(U_1) == r1, d_1 == 0 identically,
        // so eta_i == 1 on all-zero blocks and 0 elsewhere!
        if (basis_sz == r1) return any_empty_block;

        // Pass 3: Exact orthogonal projection d = P_{V_+^perp} d_0 via k1 x k1 SPD metric.
        const int k1 = r1 - basis_sz;
        int e_sz = 0;
        for (int j = 0; j < r1 && e_sz < k1; ++j) {
            std::fill(ea_tmp.begin(), ea_tmp.end(), 0.0);
            ea_tmp[static_cast<size_t>(j)] = 1.0;
            for (int pass = 0; pass < 2; ++pass) {
                for (int k = 0; k < basis_sz; ++k) {
                    const double* bk = ea_basis.data() + static_cast<size_t>(k) * r1s;
                    double dot = 0.0;
                    for (size_t r = 0; r < r1s; ++r) dot += ea_tmp[r] * bk[r];
                    for (size_t r = 0; r < r1s; ++r) ea_tmp[r] -= dot * bk[r];
                }
                for (int k = 0; k < e_sz; ++k) {
                    const double* ek = ea_E.data() + static_cast<size_t>(k) * r1s;
                    double dot = 0.0;
                    for (size_t r = 0; r < r1s; ++r) dot += ea_tmp[r] * ek[r];
                    for (size_t r = 0; r < r1s; ++r) ea_tmp[r] -= dot * ek[r];
                }
            }
            double n2 = 0.0;
            for (size_t r = 0; r < r1s; ++r) n2 += ea_tmp[r] * ea_tmp[r];
            const double nm = std::sqrt(n2);
            if (nm > 1e-10) {
                const double inv_nm = 1.0 / nm;
                double* dst = ea_E.data() + static_cast<size_t>(e_sz) * r1s;
                for (size_t r = 0; r < r1s; ++r) dst[r] = ea_tmp[r] * inv_nm;
                ++e_sz;
            }
        }
        if (e_sz == 0) return any_empty_block;

        std::fill(ea_G1.begin(), ea_G1.end(), 0.0);
        for (size_t r = 0; r < r1s; ++r) ea_G1[r * r1s + r] = 1.0;
        for (size_t b = 0; b < p2s; ++b) {
            const int32_t mb = ea_pos_cnt[b];
            if (mb <= 0) continue;
            const double nb = static_cast<double>(design->n_b[b]);
            const double nz_b = static_cast<double>(design->n_b[b] - mb);
            const double* qm = ea_q1_pos_mean.data() + b * r1s;
            for (size_t r = 0; r < r1s; ++r) {
                ea_rhs1[r] -= nz_b * qm[r];
                const double nr = nb * qm[r];
                double* grow = ea_G1.data() + r * r1s;
                for (size_t c = r; c < r1s; ++c) grow[c] += nr * qm[c];
            }
        }
        for (size_t r = 0; r < r1s; ++r) {
            for (size_t c = 0; c < r; ++c) ea_G1[r * r1s + c] = ea_G1[c * r1s + r];
        }

        const size_t es = static_cast<size_t>(e_sz);
        for (size_t a = 0; a < es; ++a) {
            const double* ea = ea_E.data() + a * r1s;
            double rs = 0.0;
            for (size_t r = 0; r < r1s; ++r) {
                rs += ea[r] * ea_rhs1[r];
                double gr = 0.0;
                const double* grow = ea_G1.data() + r * r1s;
                for (size_t c = 0; c < r1s; ++c) gr += grow[c] * ea[c];
                ea_EG[a * r1s + r] = gr;
            }
            ea_rhsE[a] = rs;
        }
        for (size_t a = 0; a < es; ++a) {
            const double* ea = ea_E.data() + a * r1s;
            for (size_t c = a; c < es; ++c) {
                const double* egc = ea_EG.data() + c * r1s;
                double s = 0.0;
                for (size_t r = 0; r < r1s; ++r) s += ea[r] * egc[r];
                ea_EGE[a * es + c] = s;
                ea_EGE[c * es + a] = s;
            }
        }
        if (!schur_detail::cholesky_lower(ea_EGE.data(), e_sz, ea_L.data(), 1e-15)) {
            return any_empty_block;
        }
        schur_detail::cholesky_forward(ea_L.data(), e_sz, ea_rhsE.data(), ea_tmp.data());
        schur_detail::cholesky_backward(ea_L.data(), e_sz, ea_tmp.data(), ea_zE.data());

        std::fill(ea_d1.begin(), ea_d1.end(), 0.0);
        for (size_t a = 0; a < es; ++a) {
            const double za = ea_zE[a];
            const double* ea = ea_E.data() + a * r1s;
            for (size_t r = 0; r < r1s; ++r) ea_d1[r] += za * ea[r];
        }

        double lo = 0.0, hi = 0.0;
        for (size_t b = 0; b < p2s; ++b) {
            const int32_t mb = ea_pos_cnt[b];
            double q2_term = 1.0;
            if (mb > 0) {
                const double* qm = ea_q1_pos_mean.data() + b * r1s;
                double dot = 0.0;
                for (size_t r = 0; r < r1s; ++r) dot += qm[r] * ea_d1[r];
                q2_term = -dot;
            }
            const int32_t s_idx = design->blk_starts[b];
            const int32_t e_idx = design->blk_starts[b + 1u];
            for (int32_t t = s_idx; t < e_idx; ++t) {
                const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                double eta = q2_term;
                for (size_t r = 0; r < r1s; ++r) eta += (qi[r] * inv_sqrt_n) * ea_d1[r];
                if (eta < lo) lo = eta;
                if (eta > hi) hi = eta;
            }
        }
        for (int32_t t = design->blk_starts[p2s]; t < n; ++t) {
            const int32_t i = design->blk_rows[static_cast<size_t>(t)];
            const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
            double eta = 0.0;
            for (size_t r = 0; r < r1s; ++r) eta += (qi[r] * inv_sqrt_n) * ea_d1[r];
            if (eta < lo) lo = eta;
            if (eta > hi) hi = eta;
        }
        return hi > 1e-9 && lo >= -1e-8 * hi;
    }

    // -------------------------------------------------------------------------
    // 3. Exact O(N r1^2 + r1^3) Schur Factorization of H_lambda = Q^T W Q + lambda I_r.
    //    Uses centered zero-cancellation accumulation for S (exact PSD even at high kappa),
    //    with 8-step ridge escalation matching solve_spd_with_ridge / invert_spd_with_ridge.
    // -------------------------------------------------------------------------
    bool factor(const double* w, double ridge, bool compute_u = true) {
        const size_t r1s = static_cast<size_t>(r1);
        const size_t p2s = static_cast<size_t>(p2);
        factor_ok = false;
        u_ready = false;

        if (r1 > 0) {
            std::fill(A0.begin(), A0.end(), 0.0);
            std::fill(S0.begin(), S0.end(), 0.0);
        }

        bool any_neg_w = false;
        for (size_t b = 0; b < p2s; ++b) {
            const int32_t s_idx = design->blk_starts[b];
            const int32_t e_idx = design->blk_starts[b + 1u];
            const double gb = design->gamma_b[b];
            double ws = 0.0;
            double* br = (r1 > 0) ? (B.data() + b * r1s) : nullptr;
            double* qb = (r1 > 0) ? (qbar_b.data() + b * r1s) : nullptr;
            if (br) std::fill(br, br + r1s, 0.0);

            for (int32_t t = s_idx; t < e_idx; ++t) {
                const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                const double wi = w[i];
                if (wi < 0.0) any_neg_w = true;
                ws += wi;
                if (r1 > 0 && wi != 0.0) {
                    const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                    for (size_t r = 0; r < r1s; ++r) {
                        const double wqr = wi * qi[r];
                        br[r] += wqr;
                        double* arow = A0.data() + r * r1s;
                        for (size_t c = r; c < r1s; ++c) arow[c] += wqr * qi[c];
                    }
                }
            }
            w_sum_b[b] = ws;
            d0_b[b] = (gb * gb) * ws;
            if (r1 > 0) {
                if (ws > 0.0 && !any_neg_w) {
                    const double inv_ws = 1.0 / ws;
                    for (size_t r = 0; r < r1s; ++r) qb[r] = br[r] * inv_ws;
                    if (e_idx - s_idx > 1) {
                        for (int32_t t = s_idx; t < e_idx; ++t) {
                            const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                            const double wi = w[i];
                            if (wi == 0.0) continue;
                            const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                            for (size_t r = 0; r < r1s; ++r) solve_rhs1[r] = qi[r] - qb[r];
                            for (size_t r = 0; r < r1s; ++r) {
                                const double wdr = wi * solve_rhs1[r];
                                double* srow = S0.data() + r * r1s;
                                for (size_t c = r; c < r1s; ++c) srow[c] += wdr * solve_rhs1[c];
                            }
                        }
                    }
                } else {
                    std::fill(qb, qb + r1s, 0.0);
                }
                for (size_t r = 0; r < r1s; ++r) br[r] *= gb;
            }
        }
        if (r1 > 0) {
            for (int32_t t = design->blk_starts[p2s]; t < n; ++t) {
                const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                const double wi = w[i];
                if (wi < 0.0) any_neg_w = true;
                if (wi == 0.0) continue;
                const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) {
                    const double wqr = wi * qi[r];
                    double* arow = A0.data() + r * r1s;
                    double* srow = S0.data() + r * r1s;
                    for (size_t c = r; c < r1s; ++c) {
                        const double prod = wqr * qi[c];
                        arow[c] += prod;
                        srow[c] += prod;
                    }
                }
            }
            for (size_t r = 0; r < r1s; ++r) {
                for (size_t c = 0; c < r; ++c) {
                    A0[r * r1s + c] = A0[c * r1s + r];
                    S0[r * r1s + c] = S0[c * r1s + r];
                }
            }
        }

        double reg = ridge;
        for (int attempt = 0; attempt < 8; ++attempt) {
            bool ok = true;
            for (size_t b = 0; b < p2s; ++b) {
                const double db = d0_b[b] + reg;
                if (!(db > 1e-15) || !std::isfinite(db)) {
                    ok = false;
                    break;
                }
                d_b[b] = db;
                inv_d[b] = 1.0 / db;
                tau_b[b] = (design->gamma_b[b] * design->gamma_b[b]) * inv_d[b];
            }
            if (ok) {
                if (r1 == 0) {
                    factored_reg = reg;
                    factor_ok = true;
                    u_ready = true;
                    return true;
                }
                A = A0;
                for (size_t r = 0; r < r1s; ++r) A[r * r1s + r] += reg;

                if (!any_neg_w) {
                    S = S0;
                    for (size_t r = 0; r < r1s; ++r) S[r * r1s + r] += reg;
                    if (reg > 0.0) {
                        for (size_t b = 0; b < p2s; ++b) {
                            const double ws = w_sum_b[b];
                            if (!(ws > 0.0)) continue;
                            const double fac = (reg * ws) * inv_d[b];
                            const double* qb = qbar_b.data() + b * r1s;
                            for (size_t r = 0; r < r1s; ++r) {
                                const double fqr = fac * qb[r];
                                double* srow = S.data() + r * r1s;
                                for (size_t c = r; c < r1s; ++c) srow[c] += fqr * qb[c];
                            }
                        }
                    }
                    for (size_t r = 0; r < r1s; ++r) {
                        for (size_t c = 0; c < r; ++c) S[r * r1s + c] = S[c * r1s + r];
                    }
                } else {
                    S = A;
                    for (size_t b = 0; b < p2s; ++b) {
                        const double idb = inv_d[b];
                        const double* br = B.data() + b * r1s;
                        for (size_t r = 0; r < r1s; ++r) {
                            const double t = idb * br[r];
                            double* srow = S.data() + r * r1s;
                            for (size_t c = r; c < r1s; ++c) srow[c] -= t * br[c];
                        }
                    }
                    for (size_t r = 0; r < r1s; ++r) {
                        for (size_t c = 0; c < r; ++c) S[r * r1s + c] = S[c * r1s + r];
                    }
                }

                if (schur_detail::cholesky_lower(S.data(), r1, L_S.data(), 1e-15)) {
                    factored_reg = reg;
                    factor_ok = true;
                    if (compute_u) compute_u_matrix();
                    return true;
                }
            }
            reg = (reg <= 0.0) ? 1e-8 : reg * 100.0;
        }

        std::fill(d_b.begin(), d_b.end(), 1.0);
        std::fill(inv_d.begin(), inv_d.end(), 1.0);
        std::fill(tau_b.begin(), tau_b.end(), 0.0);
        if (r1 > 0) {
            std::fill(L_S.begin(), L_S.end(), 0.0);
            for (size_t r = 0; r < r1s; ++r) L_S[r * r1s + r] = 1.0;
            std::fill(u_mat.begin(), u_mat.end(), 0.0);
        }
        return false;
    }

    // Compute u_i = L_S^{-1} q_tilde_i for all i = 0..n-1 (O(N r1^2)).
    void compute_u_matrix() {
        if (r1 == 0 || !factor_ok) {
            u_ready = true;
            return;
        }
        const size_t r1s = static_cast<size_t>(r1);
        const size_t p2s = static_cast<size_t>(p2);

        for (size_t b = 0; b < p2s; ++b) {
            const double fac = design->gamma_b[b] * inv_d[b];
            const double* br = B.data() + b * r1s;
            for (size_t r = 0; r < r1s; ++r) solve_rhs1[r] = fac * br[r];
            const int32_t s_idx = design->blk_starts[b];
            const int32_t e_idx = design->blk_starts[b + 1u];
            for (int32_t t = s_idx; t < e_idx; ++t) {
                const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                double* ui = u_mat.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) {
                    double s = qi[r] - solve_rhs1[r];
                    const double* lr = L_S.data() + r * r1s;
                    for (size_t c = 0; c < r; ++c) s -= lr[c] * ui[c];
                    ui[r] = s / lr[r];
                }
            }
        }
        for (int32_t t = design->blk_starts[p2s]; t < n; ++t) {
            const int32_t i = design->blk_rows[static_cast<size_t>(t)];
            const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
            double* ui = u_mat.data() + static_cast<size_t>(i) * r1s;
            for (size_t r = 0; r < r1s; ++r) {
                double s = qi[r];
                const double* lr = L_S.data() + r * r1s;
                for (size_t c = 0; c < r; ++c) s -= lr[c] * ui[c];
                ui[r] = s / lr[r];
            }
        }
        u_ready = true;
    }

    // -------------------------------------------------------------------------
    // 4. Exact Schur Solve: H_lambda * (d1, d2) = (g1, g2).
    //    Either g1 or g2 may be nullptr (treated as zero vector).
    // -------------------------------------------------------------------------
    void solve(const double* g1, const double* g2, double* d1, double* d2) {
        const size_t r1s = static_cast<size_t>(r1);
        const size_t p2s = static_cast<size_t>(p2);
        if (!factor_ok) {
            if (d1 && r1 > 0) std::fill(d1, d1 + r1s, 0.0);
            if (d2 && p2 > 0) std::fill(d2, d2 + p2s, 0.0);
            return;
        }
        if (r1 == 0) {
            if (d2) {
                if (g2) {
                    for (size_t b = 0; b < p2s; ++b) d2[b] = inv_d[b] * g2[b];
                } else {
                    std::fill(d2, d2 + p2s, 0.0);
                }
            }
            return;
        }

        for (size_t r = 0; r < r1s; ++r) solve_rhs1[r] = g1 ? g1[r] : 0.0;
        if (g2) {
            for (size_t b = 0; b < p2s; ++b) {
                const double g2b = g2[b];
                if (g2b == 0.0) continue;
                const double t = inv_d[b] * g2b;
                const double* br = B.data() + b * r1s;
                for (size_t r = 0; r < r1s; ++r) solve_rhs1[r] -= br[r] * t;
            }
        }
        schur_detail::cholesky_forward(L_S.data(), r1, solve_rhs1.data(), solve_y1.data());
        double* d1_dst = d1 ? d1 : solve_rhs1.data();
        schur_detail::cholesky_backward(L_S.data(), r1, solve_y1.data(), d1_dst);

        if (d2) {
            for (size_t b = 0; b < p2s; ++b) {
                const double* br = B.data() + b * r1s;
                double bt_d1 = 0.0;
                for (size_t r = 0; r < r1s; ++r) bt_d1 += br[r] * d1_dst[r];
                const double g2b = g2 ? g2[b] : 0.0;
                d2[b] = inv_d[b] * (g2b - bt_d1);
            }
        }
    }

    // Exact kernel entry Q_{i,:} H_lambda^{-1} Q_{j,:}^T (O(r1)).
    // Never adds shared-block tau when b_of_i == -1.
    double kernel_entry(int i, int j) {
        if (!u_ready) compute_u_matrix();
        double val = 0.0;
        if (r1 > 0) {
            const size_t r1s = static_cast<size_t>(r1);
            const double* ui = u_mat.data() + static_cast<size_t>(i) * r1s;
            const double* uj = u_mat.data() + static_cast<size_t>(j) * r1s;
            for (size_t r = 0; r < r1s; ++r) val += ui[r] * uj[r];
        }
        const int32_t bi = design->b_of_i[static_cast<size_t>(i)];
        if (bi >= 0 && bi == design->b_of_i[static_cast<size_t>(j)]) {
            val += tau_b[static_cast<size_t>(bi)];
        }
        return val;
    }

    // -------------------------------------------------------------------------
    // 5. Exact Leverages & Quadratic Forms:
    //    q_i = ||u_i||_2^2 + 1[b(i)>=0] * tau_{b(i)},  h_i = clamp(w_i * q_i, 0, h_max).
    // -------------------------------------------------------------------------
    void leverages_and_qform(
        const double* w, double* h_out, double* qform_out, double h_max = 1.0
    ) {
        if (!u_ready) compute_u_matrix();
        const size_t r1s = static_cast<size_t>(r1);
        for (int i = 0; i < n; ++i) {
            double qi = 0.0;
            if (r1 > 0) {
                const double* ui = u_mat.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) qi += ui[r] * ui[r];
            }
            const int32_t b = design->b_of_i[static_cast<size_t>(i)];
            if (b >= 0) qi += tau_b[static_cast<size_t>(b)];
            if (qform_out) qform_out[i] = qi;
            if (h_out) {
                const double wi = w ? w[i] : 1.0;
                h_out[i] = std::clamp(wi * qi, 0.0, h_max);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 6a. Exact Stefanski-Boos Leverage Gradient Quadratic Form (O(N r1^2)):
    //     grad_out[i] = sum_{j in grp_indices} w_alpha[j] * (Q_{i,:} H_lambda^{-1} Q_{j,:}^T)^2.
    // -------------------------------------------------------------------------
    void sb_hat_grad(
        const double* w_alpha, const int* grp_indices, int n_grp, double* grad_out
    ) {
        if (!u_ready) compute_u_matrix();
        const size_t r1s = static_cast<size_t>(r1);

        if (r1 > 0) {
            std::fill(sb_M.begin(), sb_M.end(), 0.0);
            std::fill(sb_xi.begin(), sb_xi.end(), 0.0);
        }
        std::fill(sb_sig.begin(), sb_sig.end(), 0.0);

        for (int t = 0; t < n_grp; ++t) {
            const int j = grp_indices[t];
            const double aj = w_alpha[j];
            if (aj == 0.0) continue;
            const int32_t bj = design->b_of_i[static_cast<size_t>(j)];
            if (bj >= 0) sb_sig[static_cast<size_t>(bj)] += aj;
            if (r1 > 0) {
                const double* uj = u_mat.data() + static_cast<size_t>(j) * r1s;
                double* xib = (bj >= 0) ? (sb_xi.data() + static_cast<size_t>(bj) * r1s) : nullptr;
                for (size_t r = 0; r < r1s; ++r) {
                    const double aur = aj * uj[r];
                    if (xib) xib[r] += aur;
                    double* mrow = sb_M.data() + r * r1s;
                    for (size_t c = r; c < r1s; ++c) mrow[c] += aur * uj[c];
                }
            }
        }

        for (int i = 0; i < n; ++i) {
            double qval = 0.0;
            const int32_t bi = design->b_of_i[static_cast<size_t>(i)];
            if (r1 > 0) {
                const double* ui = u_mat.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) {
                    const double uir = ui[r];
                    const double* mrow = sb_M.data() + r * r1s;
                    qval += mrow[r] * uir * uir;
                    double off = 0.0;
                    for (size_t c = r + 1; c < r1s; ++c) off += mrow[c] * ui[c];
                    qval += 2.0 * uir * off;
                }
                if (bi >= 0) {
                    const size_t bs = static_cast<size_t>(bi);
                    const double tb = tau_b[bs];
                    const double* xib = sb_xi.data() + bs * r1s;
                    double xi_u = 0.0;
                    for (size_t r = 0; r < r1s; ++r) xi_u += xib[r] * ui[r];
                    qval += 2.0 * tb * xi_u + (tb * tb) * sb_sig[bs];
                }
            } else if (bi >= 0) {
                const size_t bs = static_cast<size_t>(bi);
                const double tb = tau_b[bs];
                qval = (tb * tb) * sb_sig[bs];
            }
            grad_out[i] = qval;
        }
    }

    void sb_hat_grad(
        const double* w_alpha, const std::vector<size_t>& grp_indices, double* grad_out
    ) {
        if (!u_ready) compute_u_matrix();
        const size_t r1s = static_cast<size_t>(r1);

        if (r1 > 0) {
            std::fill(sb_M.begin(), sb_M.end(), 0.0);
            std::fill(sb_xi.begin(), sb_xi.end(), 0.0);
        }
        std::fill(sb_sig.begin(), sb_sig.end(), 0.0);

        for (size_t j : grp_indices) {
            const double aj = w_alpha[j];
            if (aj == 0.0) continue;
            const int32_t bj = design->b_of_i[j];
            if (bj >= 0) sb_sig[static_cast<size_t>(bj)] += aj;
            if (r1 > 0) {
                const double* uj = u_mat.data() + j * r1s;
                double* xib = (bj >= 0) ? (sb_xi.data() + static_cast<size_t>(bj) * r1s) : nullptr;
                for (size_t r = 0; r < r1s; ++r) {
                    const double aur = aj * uj[r];
                    if (xib) xib[r] += aur;
                    double* mrow = sb_M.data() + r * r1s;
                    for (size_t c = r; c < r1s; ++c) mrow[c] += aur * uj[c];
                }
            }
        }

        for (int i = 0; i < n; ++i) {
            double qval = 0.0;
            const int32_t bi = design->b_of_i[static_cast<size_t>(i)];
            if (r1 > 0) {
                const double* ui = u_mat.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) {
                    const double uir = ui[r];
                    const double* mrow = sb_M.data() + r * r1s;
                    qval += mrow[r] * uir * uir;
                    double off = 0.0;
                    for (size_t c = r + 1; c < r1s; ++c) off += mrow[c] * ui[c];
                    qval += 2.0 * uir * off;
                }
                if (bi >= 0) {
                    const size_t bs = static_cast<size_t>(bi);
                    const double tb = tau_b[bs];
                    const double* xib = sb_xi.data() + bs * r1s;
                    double xi_u = 0.0;
                    for (size_t r = 0; r < r1s; ++r) xi_u += xib[r] * ui[r];
                    qval += 2.0 * tb * xi_u + (tb * tb) * sb_sig[bs];
                }
            } else if (bi >= 0) {
                const size_t bs = static_cast<size_t>(bi);
                const double tb = tau_b[bs];
                qval = (tb * tb) * sb_sig[bs];
            }
            grad_out[i] = qval;
        }
    }

    // -------------------------------------------------------------------------
    // 6b. Exact n_a x n_a Woodbury Solve of A_tilde^T * v_tilde = c_Q, where:
    //       A_tilde^T = H_lambda - U_sb * V_sb^T
    //     In quickmaffs_core.cpp:
    //       A_tilde = H_lambda - sum_q (s_k * a_bp_k) * direct_beta_k^T
    //       => row q of u_sb (u_sb + q*rank) = direct_beta_k   (packed [Q1 (r1), Q2 (p2)])
    //       => row q of v_sb (v_sb + q*rank) = s_k * a_bp_k    (packed [Q1 (r1), Q2 (p2)]).
    //     Preserves singular-system rejection and ||v_tilde||^2 > 100 * max(||v_g||^2, 1e-24).
    // -------------------------------------------------------------------------
    bool sb_woodbury_factor(const double* u_sb, const double* v_sb, int n_active) {
        sb_n_active = n_active;
        sb_factor_ok = false;
        if (!factor_ok) return false;
        if (n_active <= 0) {
            sb_factor_ok = true;
            return true;
        }
        reserve_sb(n_active);
        const size_t na = static_cast<size_t>(n_active);
        const size_t rs = static_cast<size_t>(rank);
        const size_t r1s = static_cast<size_t>(r1);

        for (size_t q = 0; q < na; ++q) {
            const double* uq = u_sb + q * rs;
            double* wq = sb_WU.data() + q * rs;
            solve(
                r1 > 0 ? uq : nullptr,
                p2 > 0 ? (uq + r1s) : nullptr,
                r1 > 0 ? wq : nullptr,
                p2 > 0 ? (wq + r1s) : nullptr);
        }

        for (size_t a = 0; a < na; ++a) {
            const double* va = v_sb + a * rs;
            for (size_t b = 0; b < na; ++b) {
                const double* wb = sb_WU.data() + b * rs;
                double dot = 0.0;
                for (size_t k = 0; k < rs; ++k) dot += va[k] * wb[k];
                sb_MW[a * na + b] = (a == b ? 1.0 : 0.0) - dot;
            }
        }
        sb_factor_ok = schur_detail::lu_factor_pp(sb_MW.data(), sb_piv.data(), n_active);
        return sb_factor_ok;
    }

    bool sb_woodbury_apply(
        const double* v_sb,
        const double* v_g1, const double* v_g2,
        double* v_tilde1, double* v_tilde2,
        bool check_norm_guard = true
    ) {
        if (!sb_factor_ok) return false;
        const size_t r1s = static_cast<size_t>(r1);
        const size_t p2s = static_cast<size_t>(p2);
        const size_t rs = static_cast<size_t>(rank);

        if (r1 > 0 && v_tilde1) {
            if (v_g1) std::memcpy(v_tilde1, v_g1, r1s * sizeof(double));
            else std::fill(v_tilde1, v_tilde1 + r1s, 0.0);
        }
        if (p2 > 0 && v_tilde2) {
            if (v_g2) std::memcpy(v_tilde2, v_g2, p2s * sizeof(double));
            else std::fill(v_tilde2, v_tilde2 + p2s, 0.0);
        }
        if (sb_n_active <= 0) return true;

        const size_t na = static_cast<size_t>(sb_n_active);
        for (size_t a = 0; a < na; ++a) {
            const double* va = v_sb + a * rs;
            double dot = 0.0;
            if (r1 > 0 && v_g1) {
                for (size_t r = 0; r < r1s; ++r) dot += va[r] * v_g1[r];
            }
            if (p2 > 0 && v_g2) {
                const double* va2 = va + r1s;
                for (size_t b = 0; b < p2s; ++b) dot += va2[b] * v_g2[b];
            }
            sb_rhs[a] = dot;
        }
        if (!schur_detail::lu_solve_pp(sb_MW.data(), sb_piv.data(), sb_n_active, sb_rhs.data(), sb_y.data())) {
            return false;
        }

        for (size_t q = 0; q < na; ++q) {
            const double yq = sb_y[q];
            const double* wq = sb_WU.data() + q * rs;
            if (r1 > 0 && v_tilde1) {
                for (size_t r = 0; r < r1s; ++r) v_tilde1[r] += wq[r] * yq;
            }
            if (p2 > 0 && v_tilde2) {
                const double* wq2 = wq + r1s;
                for (size_t b = 0; b < p2s; ++b) v_tilde2[b] += wq2[b] * yq;
            }
        }

        if (check_norm_guard) {
            double nv_g = 0.0, nv_t = 0.0;
            if (r1 > 0) {
                for (size_t r = 0; r < r1s; ++r) {
                    const double vg = v_g1 ? v_g1[r] : 0.0;
                    const double vt = v_tilde1 ? v_tilde1[r] : 0.0;
                    nv_g += vg * vg;
                    nv_t += vt * vt;
                }
            }
            if (p2 > 0) {
                for (size_t b = 0; b < p2s; ++b) {
                    const double vg = v_g2 ? v_g2[b] : 0.0;
                    const double vt = v_tilde2 ? v_tilde2[b] : 0.0;
                    nv_g += vg * vg;
                    nv_t += vt * vt;
                }
            }
            if (!std::isfinite(nv_t) || nv_t > 100.0 * std::max(nv_g, 1e-24)) return false;
        }
        return true;
    }

    bool sb_woodbury_solve(
        const double* u_sb, const double* v_sb, int n_active,
        const double* c_q1, const double* c_q2,
        const double* v_g1, const double* v_g2,
        double* v_tilde1, double* v_tilde2,
        bool check_norm_guard = true
    ) {
        if (!factor_ok) return false;
        const double* vg1_use = v_g1;
        const double* vg2_use = v_g2;
        if ((r1 > 0 && !vg1_use) || (p2 > 0 && !vg2_use)) {
            solve(
                c_q1, c_q2,
                r1 > 0 ? sb_vg1.data() : nullptr,
                p2 > 0 ? sb_vg2.data() : nullptr);
            if (r1 > 0 && !vg1_use) vg1_use = sb_vg1.data();
            if (p2 > 0 && !vg2_use) vg2_use = sb_vg2.data();
        }
        if (!sb_woodbury_factor(u_sb, v_sb, n_active)) return false;
        return sb_woodbury_apply(v_sb, vg1_use, vg2_use, v_tilde1, v_tilde2, check_norm_guard);
    }

    // -------------------------------------------------------------------------
    // 7. Exact HC2 tr((H_lambda^{-1} G_sum)^2) in O(N r1^2) (zero F x F g_sum):
    //      G_sum = sum_i gamma_w[i] * Q_{i,:}^T Q_{i,:},
    //      gamma_w[i] = a_i^2 * bw_i^2 * (x_i^T v_g)^2 (caller retains diag_corr).
    // -------------------------------------------------------------------------
    double hc2_tr_bg2(const double* gamma_w) {
        if (!u_ready) compute_u_matrix();
        const size_t r1s = static_cast<size_t>(r1);
        const size_t p2s = static_cast<size_t>(p2);
        if (r1 > 0) std::fill(hc2_M.begin(), hc2_M.end(), 0.0);

        double block_terms = 0.0;
        for (size_t b = 0; b < p2s; ++b) {
            const int32_t s_idx = design->blk_starts[b];
            const int32_t e_idx = design->blk_starts[b + 1u];
            double sg = 0.0;
            if (r1 > 0) std::fill(hc2_vb.begin(), hc2_vb.end(), 0.0);
            for (int32_t t = s_idx; t < e_idx; ++t) {
                const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                const double gi = gamma_w[i];
                if (gi == 0.0) continue;
                sg += gi;
                if (r1 > 0) {
                    const double* ui = u_mat.data() + static_cast<size_t>(i) * r1s;
                    for (size_t r = 0; r < r1s; ++r) {
                        const double gur = gi * ui[r];
                        hc2_vb[r] += gur;
                        double* mrow = hc2_M.data() + r * r1s;
                        for (size_t c = r; c < r1s; ++c) mrow[c] += gur * ui[c];
                    }
                }
            }
            const double tb = tau_b[b];
            if (tb != 0.0) {
                double vb2 = 0.0;
                for (size_t r = 0; r < r1s; ++r) vb2 += hc2_vb[r] * hc2_vb[r];
                block_terms += 2.0 * tb * vb2 + (tb * tb) * (sg * sg);
            }
        }
        if (r1 > 0) {
            for (int32_t t = design->blk_starts[p2s]; t < n; ++t) {
                const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                const double gi = gamma_w[i];
                if (gi == 0.0) continue;
                const double* ui = u_mat.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) {
                    const double gur = gi * ui[r];
                    double* mrow = hc2_M.data() + r * r1s;
                    for (size_t c = r; c < r1s; ++c) mrow[c] += gur * ui[c];
                }
            }
            double frob2 = 0.0;
            for (size_t r = 0; r < r1s; ++r) {
                const double d = hc2_M[r * r1s + r];
                frob2 += d * d;
                for (size_t c = r + 1; c < r1s; ++c) {
                    const double off = hc2_M[r * r1s + c];
                    frob2 += 2.0 * off * off;
                }
            }
            return frob2 + block_terms;
        }
        return block_terms;
    }

    // -------------------------------------------------------------------------
    // 8 & 9. Exact lambda == 0 Moore-Penrose Pseudoinverse H_0^+ = (Q^T W Q)^+
    //        with 1e-12 * max_eig(H_0) spectral cutoff (exact parity with dense eigh!).
    //
    //        Certified Fast Schur Criterion (A1):
    //        1. Deflate exact zero blocks B_0 = {b : d_b == 0 && ||B_{:,b}||_inf == 0}
    //           (exact orthogonal null vectors e_{r1 + b}).
    //        2. On remaining H_+ = [[A, B_+], [B_+^T, D_+]] (size r1 + p2^+):
    //           If r1 == 0, H_+ is already diagonal -> exact in O(p2).
    //           Else if w_i >= 0, d_min^+ > 0, s_min = min_eig(S) > 0, and
    //             lb_min := ((1 + ||B_+ D_+^{-1}||_F^2) / s_min + 1 / d_min^+)^{-1}
    //                     > 1e-12 * (tr(A) + d_max^+ + 2 * ||B_+||_F) =: 1e-12 * ub_max,
    //           then lambda_min(H_+) > 1e-12 * lambda_max(H_+) is mathematically
    //           CERTIFIED -> zero eigenmodes of H_+ are truncated and H_+^+ == H_+^{-1}
    //           exactly in O(N r1^2 + r1^3)!
    //        3. Otherwise (singular S, cutoff-sensitive boundary like w = [1, 5e-13],
    //           or negative weights): fall back to full spectral symmetric_eigh on the
    //           zero-block-deflated (r1 + p2^+) x (r1 + p2^+) submatrix H_+.
    //        Uses disjoint pinv_* buffers so factor(w, ridge) state is never clobbered.
    // -------------------------------------------------------------------------
    void fisher_pinv_factor(const double* w) {
        const size_t r1s = static_cast<size_t>(r1);
        const size_t p2s = static_cast<size_t>(p2);
        pinv_ready = true;
        pinv_used_dense_fallback = false;
        pinv_rank = 0;

        if (r1 > 0) {
            std::fill(pinv_A.begin(), pinv_A.end(), 0.0);
            std::fill(pinv_S.begin(), pinv_S.end(), 0.0);
        }

        bool any_nonfinite = false;
        bool any_neg_w = false;
        int n_nz_b = 0;
        double d_min_nz = std::numeric_limits<double>::infinity();
        double d_max_nz = 0.0;
        double b_frob2 = 0.0;
        double bdinv_frob2 = 0.0;

        for (size_t b = 0; b < p2s; ++b) {
            const int32_t s_idx = design->blk_starts[b];
            const int32_t e_idx = design->blk_starts[b + 1u];
            const double gb = design->gamma_b[b];
            double ws = 0.0;
            double* br = (r1 > 0) ? (pinv_B.data() + b * r1s) : nullptr;
            if (br) std::fill(br, br + r1s, 0.0);

            for (int32_t t = s_idx; t < e_idx; ++t) {
                const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                const double wi = w[i];
                if (!std::isfinite(wi)) any_nonfinite = true;
                if (wi < 0.0) any_neg_w = true;
                ws += wi;
                if (r1 > 0 && wi != 0.0) {
                    const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                    for (size_t r = 0; r < r1s; ++r) {
                        const double wqr = wi * qi[r];
                        br[r] += wqr;
                        double* arow = pinv_A.data() + r * r1s;
                        for (size_t c = r; c < r1s; ++c) arow[c] += wqr * qi[c];
                    }
                }
            }
            const double db = (gb * gb) * ws;
            pinv_d_b[b] = db;
            double b_inf = 0.0;
            double b_sq = 0.0;
            if (br) {
                for (size_t r = 0; r < r1s; ++r) {
                    br[r] *= gb;
                    const double av = std::abs(br[r]);
                    if (av > b_inf) b_inf = av;
                    b_sq += br[r] * br[r];
                }
            }
            if (db == 0.0 && b_inf == 0.0) {
                // Exact zero block: decouples orthogonally as null vector e_{r1 + b}.
                pinv_active_b[b] = 0;
                pinv_inv_d[b] = 0.0;
                pinv_tau_b[b] = 0.0;
                pinv_b_to_sub[b] = -1;
            } else {
                pinv_active_b[b] = 1;
                pinv_b_to_sub[b] = r1 + n_nz_b;
                pinv_sub_to_b[static_cast<size_t>(n_nz_b)] = static_cast<int>(b);
                ++n_nz_b;
                if (db > 1e-150) {
                    const double id = 1.0 / db;
                    pinv_inv_d[b] = id;
                    pinv_tau_b[b] = (gb * gb) * id;
                    if (db < d_min_nz) d_min_nz = db;
                    if (db > d_max_nz) d_max_nz = db;
                    b_frob2 += b_sq;
                    bdinv_frob2 += b_sq * (id * id);
                } else {
                    pinv_inv_d[b] = 0.0;
                    pinv_tau_b[b] = 0.0;
                    d_min_nz = 0.0;
                    if (std::abs(db) > d_max_nz) d_max_nz = std::abs(db);
                    b_frob2 += b_sq;
                }
            }
        }

        double tr_a = 0.0;
        if (r1 > 0) {
            for (int32_t t = design->blk_starts[p2s]; t < n; ++t) {
                const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                const double wi = w[i];
                if (!std::isfinite(wi)) any_nonfinite = true;
                if (wi < 0.0) any_neg_w = true;
                if (wi == 0.0) continue;
                const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) {
                    const double wqr = wi * qi[r];
                    double* arow = pinv_A.data() + r * r1s;
                    for (size_t c = r; c < r1s; ++c) arow[c] += wqr * qi[c];
                }
            }
            for (size_t r = 0; r < r1s; ++r) {
                tr_a += pinv_A[r * r1s + r];
                for (size_t c = 0; c < r; ++c) pinv_A[r * r1s + c] = pinv_A[c * r1s + r];
            }
        }

        if (any_nonfinite || (n_nz_b == 0 && tr_a == 0.0 && !any_neg_w)) {
            std::fill(pinv_active_b.begin(), pinv_active_b.end(), 0);
            std::fill(pinv_inv_d.begin(), pinv_inv_d.end(), 0.0);
            std::fill(pinv_tau_b.begin(), pinv_tau_b.end(), 0.0);
            pinv_rank = 0;
            return;
        }

        // Case 1: Pure diagonal (r1 == 0) — exact magnitude spectral cutoff with zero fallback!
        if (r1 == 0) {
            double max_eig = 0.0;
            for (size_t b = 0; b < p2s; ++b) {
                const double av = std::abs(pinv_d_b[b]);
                if (av > max_eig) max_eig = av;
            }
            const double cutoff = 1e-12 * max_eig;
            int rk = 0;
            if (max_eig > 0.0 && std::isfinite(max_eig)) {
                for (size_t b = 0; b < p2s; ++b) {
                    if (std::abs(pinv_d_b[b]) > cutoff) {
                        pinv_active_b[b] = 1;
                        pinv_inv_d[b] = 1.0 / pinv_d_b[b];
                        pinv_tau_b[b] = (design->gamma_b[b] * design->gamma_b[b]) * pinv_inv_d[b];
                        ++rk;
                    } else {
                        pinv_active_b[b] = 0;
                        pinv_inv_d[b] = 0.0;
                        pinv_tau_b[b] = 0.0;
                    }
                }
            } else {
                std::fill(pinv_active_b.begin(), pinv_active_b.end(), 0);
                std::fill(pinv_inv_d.begin(), pinv_inv_d.end(), 0.0);
                std::fill(pinv_tau_b.begin(), pinv_tau_b.end(), 0.0);
            }
            pinv_rank = rk;
            return;
        }

        // Case 2: Try airtight Cauchy-Schwarz Schur certificate on non-negative weights.
        if (!any_neg_w && (n_nz_b == 0 || d_min_nz > 1e-150)
            && std::isfinite(bdinv_frob2) && std::isfinite(b_frob2)) {
            // Centered zero-cancellation accumulation of S = A - B_+ D_+^{-1} B_+^T.
            std::fill(pinv_S.begin(), pinv_S.end(), 0.0);
            for (size_t b = 0; b < p2s; ++b) {
                if (!pinv_active_b[b]) continue;
                const int32_t s_idx = design->blk_starts[b];
                const int32_t e_idx = design->blk_starts[b + 1u];
                if (e_idx - s_idx <= 1) continue; // Singletons contribute identically zero to S!
                const double scale_qb = design->gamma_b[b] * pinv_inv_d[b];
                const double* br = pinv_B.data() + b * r1s;
                for (size_t r = 0; r < r1s; ++r) pinv_tmp1[r] = br[r] * scale_qb;
                for (int32_t t = s_idx; t < e_idx; ++t) {
                    const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                    const double wi = w[i];
                    if (wi == 0.0) continue;
                    const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                    for (size_t r = 0; r < r1s; ++r) pinv_tmp2[r] = qi[r] - pinv_tmp1[r];
                    for (size_t r = 0; r < r1s; ++r) {
                        const double wdr = wi * pinv_tmp2[r];
                        double* srow = pinv_S.data() + r * r1s;
                        for (size_t c = r; c < r1s; ++c) srow[c] += wdr * pinv_tmp2[c];
                    }
                }
            }
            for (int32_t t = design->blk_starts[p2s]; t < n; ++t) {
                const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                const double wi = w[i];
                if (wi == 0.0) continue;
                const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) {
                    const double wqr = wi * qi[r];
                    double* srow = pinv_S.data() + r * r1s;
                    for (size_t c = r; c < r1s; ++c) srow[c] += wqr * qi[c];
                }
            }
            for (size_t r = 0; r < r1s; ++r) {
                for (size_t c = 0; c < r; ++c) pinv_S[r * r1s + c] = pinv_S[c * r1s + r];
            }

            schur_detail::symmetric_eigh(pinv_S.data(), r1, pinv_work.data(), pinv_eig.data(), pinv_U.data());
            double s_min = pinv_eig[0];
            for (size_t j = 1; j < r1s; ++j) {
                if (pinv_eig[j] < s_min) s_min = pinv_eig[j];
            }

            if (s_min > 0.0) {
                const double inv_lb = (1.0 + bdinv_frob2) / s_min
                                    + (n_nz_b > 0 ? (1.0 / d_min_nz) : 0.0);
                const double lb_min = 1.0 / inv_lb;
                const double ub_max = tr_a + d_max_nz + 2.0 * std::sqrt(b_frob2);
                if (ub_max > 0.0 && lb_min > 1e-12 * ub_max) {
                    // CERTIFIED EXACT: lambda_min(H_+) > 1e-12 * lambda_max(H_+)!
                    // Zero eigenmodes of H_+ are truncated; H_+^+ == H_+^{-1} identically!
                    for (size_t j = 0; j < r1s; ++j) pinv_inv_eig[j] = 1.0 / pinv_eig[j];
                    pinv_rank = n_nz_b + r1;
                    pinv_used_dense_fallback = false;
                    return;
                }
            }
        }

        // Case 3: Zero-block-deflated exact spectral fallback on (r1 + n_nz_b) x (r1 + n_nz_b) H_+.
        pinv_used_dense_fallback = true;
        const size_t sms = static_cast<size_t>(r1) + static_cast<size_t>(n_nz_b);
        if (sms > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            (sms > 0 && sms > std::numeric_limits<size_t>::max() / sms)) {
            pinv_rank = 0;
            pinv_sub_m = 0;
            return;
        }
        const int sub_m = static_cast<int>(sms);
        pinv_sub_m = sub_m;

        if (pinv_dense_H.size() < sms * sms) {
            pinv_dense_H.resize(sms * sms);
            pinv_dense_work.resize(sms * sms);
            pinv_dense_eig.resize(sms);
            pinv_dense_U.resize(sms * sms);
            pinv_dense_vec.resize(sms);
            pinv_dense_out.resize(sms);
        }
        std::fill(pinv_dense_H.begin(), pinv_dense_H.begin() + sms * sms, 0.0);

        // Top-left r1 x r1 block: A.
        for (size_t r = 0; r < r1s; ++r) {
            for (size_t c = 0; c < r1s; ++c) {
                pinv_dense_H[r * sms + c] = pinv_A[r * r1s + c];
            }
        }
        // Off-diagonal B_+ and bottom-right diagonal D_+.
        for (int sb = 0; sb < n_nz_b; ++sb) {
            const size_t b = static_cast<size_t>(pinv_sub_to_b[static_cast<size_t>(sb)]);
            const size_t col = r1s + static_cast<size_t>(sb);
            pinv_dense_H[col * sms + col] = pinv_d_b[b];
            const double* br = pinv_B.data() + b * r1s;
            for (size_t r = 0; r < r1s; ++r) {
                pinv_dense_H[r * sms + col] = br[r];
                pinv_dense_H[col * sms + r] = br[r];
            }
        }

        schur_detail::symmetric_eigh(
            pinv_dense_H.data(), sub_m,
            pinv_dense_work.data(), pinv_dense_eig.data(), pinv_dense_U.data());

        double max_eig = 0.0;
        for (size_t k = 0; k < sms; ++k) {
            const double av = std::abs(pinv_dense_eig[k]);
            if (av > max_eig) max_eig = av;
        }
        const double cutoff = 1e-12 * max_eig;
        pinv_dense_cutoff = cutoff;

        int rk = 0;
        if (max_eig > 0.0 && std::isfinite(max_eig)) {
            for (size_t k = 0; k < sms; ++k) {
                if (std::abs(pinv_dense_eig[k]) > cutoff) ++rk;
            }
        }
        pinv_rank = rk;
    }

    // Exact Moore-Penrose pseudoinverse solve: (d1, d2) = H_0^+ * (g1, g2).
    // Either g1 or g2 may be nullptr (treated as zero).
    void fisher_pinv_solve(const double* g1, const double* g2, double* d1, double* d2) {
        const size_t r1s = static_cast<size_t>(r1);
        const size_t p2s = static_cast<size_t>(p2);
        if (!pinv_ready || pinv_rank == 0) {
            if (d1 && r1 > 0) std::fill(d1, d1 + r1s, 0.0);
            if (d2 && p2 > 0) std::fill(d2, d2 + p2s, 0.0);
            return;
        }

        if (pinv_used_dense_fallback) {
            const size_t sms = static_cast<size_t>(pinv_sub_m);
            const int n_nz_b = pinv_sub_m - r1;
            for (size_t r = 0; r < r1s; ++r) pinv_dense_vec[r] = g1 ? g1[r] : 0.0;
            for (int sb = 0; sb < n_nz_b; ++sb) {
                const size_t b = static_cast<size_t>(pinv_sub_to_b[static_cast<size_t>(sb)]);
                pinv_dense_vec[r1s + static_cast<size_t>(sb)] = g2 ? g2[b] : 0.0;
            }
            // Cancellation-free eigen-basis solve: x = U * diag(lam^+) * (U^T * g) (unit-stride over k).
            std::fill(pinv_dense_out.begin(), pinv_dense_out.begin() + sms, 0.0);
            for (size_t r = 0; r < sms; ++r) {
                const double gr = pinv_dense_vec[r];
                if (gr == 0.0) continue;
                const double* ur = pinv_dense_U.data() + r * sms;
                for (size_t k = 0; k < sms; ++k) pinv_dense_out[k] += gr * ur[k];
            }
            for (size_t k = 0; k < sms; ++k) {
                const double lam = pinv_dense_eig[k];
                pinv_dense_out[k] = (std::abs(lam) > pinv_dense_cutoff) ? (pinv_dense_out[k] / lam) : 0.0;
            }
            for (size_t r = 0; r < sms; ++r) {
                const double* ur = pinv_dense_U.data() + r * sms;
                double s = 0.0;
                for (size_t k = 0; k < sms; ++k) s += ur[k] * pinv_dense_out[k];
                pinv_dense_vec[r] = s;
            }
            if (d1 && r1 > 0) {
                std::memcpy(d1, pinv_dense_vec.data(), r1s * sizeof(double));
            }
            if (d2 && p2 > 0) {
                std::fill(d2, d2 + p2s, 0.0);
                for (int sb = 0; sb < n_nz_b; ++sb) {
                    const size_t b = static_cast<size_t>(pinv_sub_to_b[static_cast<size_t>(sb)]);
                    d2[b] = pinv_dense_vec[r1s + static_cast<size_t>(sb)];
                }
            }
            return;
        }

        // Certified fast Schur path (zero eigenmodes of H_+ truncated).
        if (r1 == 0) {
            if (d2) {
                for (size_t b = 0; b < p2s; ++b) {
                    d2[b] = (pinv_active_b[b] && g2) ? (pinv_inv_d[b] * g2[b]) : 0.0;
                }
            }
            return;
        }

        for (size_t r = 0; r < r1s; ++r) pinv_tmp1[r] = g1 ? g1[r] : 0.0;
        if (g2) {
            for (size_t b = 0; b < p2s; ++b) {
                if (!pinv_active_b[b] || g2[b] == 0.0) continue;
                const double t = pinv_inv_d[b] * g2[b];
                const double* br = pinv_B.data() + b * r1s;
                for (size_t r = 0; r < r1s; ++r) pinv_tmp1[r] -= br[r] * t;
            }
        }
        // x1 = S^{-1} rhs1 = U * diag(1/eig) * U^T * rhs1.
        std::fill(pinv_v1.begin(), pinv_v1.end(), 0.0);
        for (size_t k = 0; k < r1s; ++k) {
            double dot = 0.0;
            for (size_t r = 0; r < r1s; ++r) dot += pinv_U[r * r1s + k] * pinv_tmp1[r];
            const double coef = dot * pinv_inv_eig[k];
            for (size_t r = 0; r < r1s; ++r) pinv_v1[r] += coef * pinv_U[r * r1s + k];
        }
        if (d1) std::memcpy(d1, pinv_v1.data(), r1s * sizeof(double));
        if (d2) {
            for (size_t b = 0; b < p2s; ++b) {
                if (!pinv_active_b[b]) {
                    d2[b] = 0.0;
                    continue;
                }
                const double* br = pinv_B.data() + b * r1s;
                double bt_x1 = 0.0;
                for (size_t r = 0; r < r1s; ++r) bt_x1 += br[r] * pinv_v1[r];
                const double g2b = g2 ? g2[b] : 0.0;
                d2[b] = pinv_inv_d[b] * (g2b - bt_x1);
            }
        }
    }

    // Exact Moore-Penrose leverages h_i = clamp(w_i * Q_{i,:} H_0^+ Q_{i,:}^T, 0, h_max).
    void fisher_pinv_leverages(
        const double* w, double* h_out, double* qform_out = nullptr, double h_max = 1.0
    ) {
        if (!pinv_ready || pinv_rank == 0) {
            if (qform_out) std::fill(qform_out, qform_out + n, 0.0);
            if (h_out) std::fill(h_out, h_out + n, 0.0);
            return;
        }
        const size_t r1s = static_cast<size_t>(r1);

        if (pinv_used_dense_fallback) {
            // Cancellation-free eigenvector-projection leverages (P2-3):
            //   qf_i = sum_{|lam_k| > cutoff} (q_i . u_k)^2 / lam_k (unit-stride over k).
            // Avoids O(kappa * eps) subtractive cancellation on saturated rows (e.g. w=(1, 2e-12)).
            const size_t sms = static_cast<size_t>(pinv_sub_m);
            for (int i = 0; i < n; ++i) {
                const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                const int32_t b = design->b_of_i[static_cast<size_t>(i)];
                const int sub_b = (b >= 0) ? pinv_b_to_sub[static_cast<size_t>(b)] : -1;
                if (sub_b >= 0) {
                    const double gb = design->gamma_b[static_cast<size_t>(b)];
                    const double* ub = pinv_dense_U.data() + static_cast<size_t>(sub_b) * sms;
                    for (size_t k = 0; k < sms; ++k) pinv_dense_vec[k] = gb * ub[k];
                } else {
                    std::fill(pinv_dense_vec.begin(), pinv_dense_vec.begin() + sms, 0.0);
                }
                for (size_t r = 0; r < r1s; ++r) {
                    const double qir = qi[r];
                    if (qir == 0.0) continue;
                    const double* ur = pinv_dense_U.data() + r * sms;
                    for (size_t k = 0; k < sms; ++k) pinv_dense_vec[k] += qir * ur[k];
                }
                double qf = 0.0;
                for (size_t k = 0; k < sms; ++k) {
                    const double lam = pinv_dense_eig[k];
                    if (std::abs(lam) <= pinv_dense_cutoff) continue;
                    const double pk = pinv_dense_vec[k];
                    qf += (pk * pk) / lam;
                }
                if (qform_out) qform_out[i] = qf;
                if (h_out) {
                    const double wi = w ? w[i] : 1.0;
                    h_out[i] = std::clamp(wi * qf, 0.0, h_max);
                }
            }
            return;
        }

        // Certified fast O(N r1^2) Schur path.
        for (int i = 0; i < n; ++i) {
            const int32_t b = design->b_of_i[static_cast<size_t>(i)];
            const bool b_act = (b >= 0 && pinv_active_b[static_cast<size_t>(b)] != 0);
            double qf = b_act ? pinv_tau_b[static_cast<size_t>(b)] : 0.0;
            if (r1 > 0) {
                const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                if (b_act) {
                    const size_t bs = static_cast<size_t>(b);
                    const double fac = design->gamma_b[bs] * pinv_inv_d[bs];
                    const double* br = pinv_B.data() + bs * r1s;
                    for (size_t r = 0; r < r1s; ++r) pinv_tmp1[r] = qi[r] - fac * br[r];
                } else {
                    for (size_t r = 0; r < r1s; ++r) pinv_tmp1[r] = qi[r];
                }
                for (size_t k = 0; k < r1s; ++k) {
                    double dot = 0.0;
                    for (size_t r = 0; r < r1s; ++r) dot += pinv_U[r * r1s + k] * pinv_tmp1[r];
                    qf += dot * dot * pinv_inv_eig[k];
                }
            }
            if (qform_out) qform_out[i] = qf;
            if (h_out) {
                const double wi = w ? w[i] : 1.0;
                h_out[i] = std::clamp(wi * qf, 0.0, h_max);
            }
        }
    }

    // Exact Moore-Penrose kernel entry Q_{i,:} H_0^+ Q_{j,:}^T (useful for CR2).
    double pinv_kernel_entry(int i, int j) {
        if (!pinv_ready || pinv_rank == 0) return 0.0;
        const size_t r1s = static_cast<size_t>(r1);
        const int32_t bi = design->b_of_i[static_cast<size_t>(i)];
        const int32_t bj = design->b_of_i[static_cast<size_t>(j)];

        if (pinv_used_dense_fallback) {
            const size_t sms = static_cast<size_t>(pinv_sub_m);
            auto proj_row = [&](int row_idx, int32_t b, double* dst) {
                const double* qr = design->q1.data() + static_cast<size_t>(row_idx) * r1s;
                const int sb = (b >= 0) ? pinv_b_to_sub[static_cast<size_t>(b)] : -1;
                if (sb >= 0) {
                    const double gb = design->gamma_b[static_cast<size_t>(b)];
                    const double* ub = pinv_dense_U.data() + static_cast<size_t>(sb) * sms;
                    for (size_t k = 0; k < sms; ++k) dst[k] = gb * ub[k];
                } else {
                    std::fill(dst, dst + sms, 0.0);
                }
                for (size_t r = 0; r < r1s; ++r) {
                    const double qrr = qr[r];
                    if (qrr == 0.0) continue;
                    const double* ur = pinv_dense_U.data() + r * sms;
                    for (size_t k = 0; k < sms; ++k) dst[k] += qrr * ur[k];
                }
            };
            proj_row(i, bi, pinv_dense_vec.data());
            proj_row(j, bj, pinv_dense_out.data());
            double val = 0.0;
            for (size_t k = 0; k < sms; ++k) {
                const double lam = pinv_dense_eig[k];
                if (std::abs(lam) <= pinv_dense_cutoff) continue;
                val += (pinv_dense_vec[k] * pinv_dense_out[k]) / lam;
            }
            return val;
        }

        const bool bi_act = (bi >= 0 && pinv_active_b[static_cast<size_t>(bi)] != 0);
        const bool bj_act = (bj >= 0 && pinv_active_b[static_cast<size_t>(bj)] != 0);
        double val = (bi_act && bi == bj) ? pinv_tau_b[static_cast<size_t>(bi)] : 0.0;
        if (r1 == 0) return val;

        const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
        const double* qj = design->q1.data() + static_cast<size_t>(j) * r1s;
        if (bi_act) {
            const size_t bs = static_cast<size_t>(bi);
            const double fac = design->gamma_b[bs] * pinv_inv_d[bs];
            const double* br = pinv_B.data() + bs * r1s;
            for (size_t r = 0; r < r1s; ++r) pinv_tmp1[r] = qi[r] - fac * br[r];
        } else {
            for (size_t r = 0; r < r1s; ++r) pinv_tmp1[r] = qi[r];
        }
        if (bj_act) {
            const size_t bs = static_cast<size_t>(bj);
            const double fac = design->gamma_b[bs] * pinv_inv_d[bs];
            const double* br = pinv_B.data() + bs * r1s;
            for (size_t r = 0; r < r1s; ++r) pinv_tmp2[r] = qj[r] - fac * br[r];
        } else {
            for (size_t r = 0; r < r1s; ++r) pinv_tmp2[r] = qj[r];
        }
        for (size_t k = 0; k < r1s; ++k) {
            double di = 0.0, dj = 0.0;
            for (size_t r = 0; r < r1s; ++r) {
                const double urk = pinv_U[r * r1s + k];
                di += urk * pinv_tmp1[r];
                dj += urk * pinv_tmp2[r];
            }
            val += (di * dj) * pinv_inv_eig[k];
        }
        return val;
    }

    // Exact rank, null-space energy ||P_{ker(H_0)} c_Q||_2^2, and ||c_Q||_2^2 for H_0 = Q^T W Q.
    void rank_and_null_energy(
        const double* w, const double* c_q1, const double* c_q2,
        int& rank_out, double& null_e_out, double& c_norm2_out
    ) {
        fisher_pinv_factor(w);
        rank_and_null_energy_factored(c_q1, c_q2, rank_out, null_e_out, c_norm2_out);
    }

    void rank_and_null_energy_factored(
        const double* c_q1, const double* c_q2,
        int& rank_out, double& null_e_out, double& c_norm2_out
    ) {
        const size_t r1s = static_cast<size_t>(r1);
        const size_t p2s = static_cast<size_t>(p2);
        rank_out = pinv_rank;

        double cn2 = 0.0;
        if (c_q1 && r1 > 0) {
            for (size_t r = 0; r < r1s; ++r) cn2 += c_q1[r] * c_q1[r];
        }
        if (c_q2 && p2 > 0) {
            for (size_t b = 0; b < p2s; ++b) cn2 += c_q2[b] * c_q2[b];
        }
        c_norm2_out = cn2;

        if (!pinv_ready || pinv_rank == 0) {
            null_e_out = cn2;
            return;
        }

        double ne = 0.0;
        if (pinv_used_dense_fallback) {
            // Exact zero blocks contribute c_{Q2, b}^2 directly.
            if (c_q2) {
                for (size_t b = 0; b < p2s; ++b) {
                    if (pinv_b_to_sub[b] < 0) ne += c_q2[b] * c_q2[b];
                }
            }
            const size_t sms = static_cast<size_t>(pinv_sub_m);
            const int n_nz_b = pinv_sub_m - r1;
            for (size_t r = 0; r < r1s; ++r) pinv_dense_vec[r] = c_q1 ? c_q1[r] : 0.0;
            for (int sb = 0; sb < n_nz_b; ++sb) {
                const size_t b = static_cast<size_t>(pinv_sub_to_b[static_cast<size_t>(sb)]);
                pinv_dense_vec[r1s + static_cast<size_t>(sb)] = c_q2 ? c_q2[b] : 0.0;
            }
            for (size_t k = 0; k < sms; ++k) {
                if (std::abs(pinv_dense_eig[k]) <= pinv_dense_cutoff) {
                    double proj = 0.0;
                    for (size_t r = 0; r < sms; ++r) {
                        proj += pinv_dense_U[r * sms + k] * pinv_dense_vec[r];
                    }
                    ne += proj * proj;
                }
            }
            null_e_out = ne;
            return;
        }

        // Certified fast Schur path: ONLY deflated zero blocks (or dropped diagonal blocks when r1==0)
        // are in ker(H_0).
        if (c_q2) {
            for (size_t b = 0; b < p2s; ++b) {
                if (!pinv_active_b[b]) ne += c_q2[b] * c_q2[b];
            }
        }
        null_e_out = ne;
    }

    // Exact lambda == 0 Poisson variance floor c_Q^T (Q^T diag(mu) Q)^+ c_Q with
    // singular-value cutoff sv > 1e-14 * sv_max (lambda > 1e-28 * lambda_max, P1-4):
    //   1. r1 == 0: exact O(N + p2) diagonal sum over d_b > 1e-28 * max_d.
    //   2. r1 > 0 && mu_max <= 1e8 * max(mu_min, 1e-12) && n >= rank: fast certified Schur path.
    //   3. r1 > 0 && extreme dynamic range (e.g. 1e14 third arm) or n < rank:
    //      exact orthogonal block compression into (m_perp + p2_nz) x (r1 + p2_nz) M_tilde
    //      followed by column-pivoted QR + scale-free one-sided Jacobi SVD (sv > 1e-14 * sv_max).
    double poisson_quadform(const double* mu, const double* c_q1, const double* c_q2) {
        const size_t p2s = static_cast<size_t>(p2);
        const size_t r1s = static_cast<size_t>(r1);

        // Case A: Pure disjoint block design (r1 == 0) — exact 1e-28 * max_d diagonal sum!
        if (r1 == 0) {
            pinv_ready = false;
            double max_d = 0.0;
            for (size_t b = 0; b < p2s; ++b) {
                const int32_t s_idx = design->blk_starts[b];
                const int32_t e_idx = design->blk_starts[b + 1u];
                double ws = 0.0;
                for (int32_t t = s_idx; t < e_idx; ++t) {
                    const double mi = mu[design->blk_rows[static_cast<size_t>(t)]];
                    if (!std::isfinite(mi)) return 0.0;
                    if (mi > 0.0) ws += mi;
                }
                const double gb = design->gamma_b[b];
                const double db = (gb * gb) * ws;
                pinv_d_b[b] = db;
                if (db > max_d) max_d = db;
            }
            if (!(max_d > 0.0) || !std::isfinite(max_d) || !c_q2) return 0.0;
            const double tol_d = 1e-28 * max_d;
            double qf = 0.0;
            for (size_t b = 0; b < p2s; ++b) {
                if (pinv_d_b[b] > tol_d && c_q2[b] != 0.0) {
                    qf += (c_q2[b] * c_q2[b]) / pinv_d_b[b];
                }
            }
            return std::max(0.0, qf);
        }

        // Check dynamic range of mu on [0..n).
        double mu_min = std::numeric_limits<double>::infinity();
        double mu_max = 0.0;
        for (int i = 0; i < n; ++i) {
            const double mi = mu[i];
            if (!std::isfinite(mi)) return 0.0;
            if (mi < mu_min) mu_min = mi;
            if (mi > mu_max) mu_max = mi;
        }
        if (!(mu_max > 0.0)) return 0.0;

        // Case B: Moderate dynamic range -> fast certified Schur path.
        const bool ext_pois = (mu_min < 0.0) || (n < rank)
                           || (mu_max > 1e8 * std::max(mu_min, 1e-12));
        if (!ext_pois) {
            fisher_pinv_factor(mu);
            return poisson_quadform_factored(c_q1, c_q2);
        }

        // Case C: Extreme dynamic range or n < rank (r1 > 0).
        // First try fast certified 1e-26 subtraction-free Schur complement when S_0 is well-conditioned
        // and all active blocks satisfy the 1e-26 Cauchy-Schwarz lower bound (zero SVD!).
        pinv_ready = false;
        int n_nz_b = 0;
        double d_min_nz = std::numeric_limits<double>::infinity();
        double d_max_nz = 0.0;
        double b_frob2 = 0.0;
        double bdinv_frob2 = 0.0;
        double tr_a = 0.0;
        std::fill(pinv_A.begin(), pinv_A.end(), 0.0);
        for (size_t b = 0; b < p2s; ++b) {
            const int32_t s_idx = design->blk_starts[b];
            const int32_t e_idx = design->blk_starts[b + 1u];
            const double gb = design->gamma_b[b];
            double ws = 0.0;
            double* br = pinv_B.data() + b * r1s;
            std::fill(br, br + r1s, 0.0);
            for (int32_t t = s_idx; t < e_idx; ++t) {
                const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                const double mi = (mu[i] > 0.0) ? mu[i] : 0.0;
                ws += mi;
                if (mi > 0.0) {
                    const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                    for (size_t r = 0; r < r1s; ++r) {
                        const double wqr = mi * qi[r];
                        br[r] += wqr;
                        double* arow = pinv_A.data() + r * r1s;
                        for (size_t c = r; c < r1s; ++c) arow[c] += wqr * qi[c];
                    }
                }
            }
            const double db = (gb * gb) * ws;
            pinv_d_b[b] = db;
            double b_sq = 0.0;
            for (size_t r = 0; r < r1s; ++r) {
                br[r] *= gb;
                b_sq += br[r] * br[r];
            }
            if (ws > 0.0) {
                pinv_active_b[b] = 1;
                pinv_sub_to_b[static_cast<size_t>(n_nz_b)] = static_cast<int>(b);
                ++n_nz_b;
                if (db > 1e-280) {
                    const double id = 1.0 / db;
                    pinv_inv_d[b] = id;
                    if (db < d_min_nz) d_min_nz = db;
                    if (db > d_max_nz) d_max_nz = db;
                    b_frob2 += b_sq;
                    bdinv_frob2 += b_sq * (id * id);
                } else {
                    pinv_inv_d[b] = 0.0;
                    d_min_nz = 0.0;
                    if (db > d_max_nz) d_max_nz = db;
                    b_frob2 += b_sq;
                }
            } else {
                pinv_active_b[b] = 0;
                pinv_inv_d[b] = 0.0;
            }
        }
        for (int32_t t = design->blk_starts[p2s]; t < n; ++t) {
            const int32_t i = design->blk_rows[static_cast<size_t>(t)];
            const double mi = (mu[i] > 0.0) ? mu[i] : 0.0;
            if (mi == 0.0) continue;
            const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
            for (size_t r = 0; r < r1s; ++r) {
                const double wqr = mi * qi[r];
                double* arow = pinv_A.data() + r * r1s;
                for (size_t c = r; c < r1s; ++c) arow[c] += wqr * qi[c];
            }
        }
        for (size_t r = 0; r < r1s; ++r) tr_a += pinv_A[r * r1s + r];

        if ((n_nz_b == 0 || d_min_nz > 1e-280) && std::isfinite(bdinv_frob2) && std::isfinite(b_frob2)) {
            std::fill(pinv_S.begin(), pinv_S.end(), 0.0);
            for (size_t b = 0; b < p2s; ++b) {
                if (!pinv_active_b[b]) continue;
                const int32_t s_idx = design->blk_starts[b];
                const int32_t e_idx = design->blk_starts[b + 1u];
                if (e_idx - s_idx <= 1) continue;
                const double scale_qb = design->gamma_b[b] * pinv_inv_d[b];
                const double* br = pinv_B.data() + b * r1s;
                for (size_t r = 0; r < r1s; ++r) pinv_tmp1[r] = br[r] * scale_qb;
                for (int32_t t = s_idx; t < e_idx; ++t) {
                    const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                    const double mi = (mu[i] > 0.0) ? mu[i] : 0.0;
                    if (mi == 0.0) continue;
                    const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                    for (size_t r = 0; r < r1s; ++r) pinv_tmp2[r] = qi[r] - pinv_tmp1[r];
                    for (size_t r = 0; r < r1s; ++r) {
                        const double wdr = mi * pinv_tmp2[r];
                        double* srow = pinv_S.data() + r * r1s;
                        for (size_t c = r; c < r1s; ++c) srow[c] += wdr * pinv_tmp2[c];
                    }
                }
            }
            for (int32_t t = design->blk_starts[p2s]; t < n; ++t) {
                const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                const double mi = (mu[i] > 0.0) ? mu[i] : 0.0;
                if (mi == 0.0) continue;
                const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) {
                    const double wqr = mi * qi[r];
                    double* srow = pinv_S.data() + r * r1s;
                    for (size_t c = r; c < r1s; ++c) srow[c] += wqr * qi[c];
                }
            }
            for (size_t r = 0; r < r1s; ++r) {
                for (size_t c = 0; c < r; ++c) pinv_S[r * r1s + c] = pinv_S[c * r1s + r];
            }
            schur_detail::symmetric_eigh(pinv_S.data(), r1, pinv_work.data(), pinv_eig.data(), pinv_U.data());
            double s_min = pinv_eig[0], s_max = pinv_eig[0];
            for (size_t j = 1; j < r1s; ++j) {
                if (pinv_eig[j] < s_min) s_min = pinv_eig[j];
                if (pinv_eig[j] > s_max) s_max = pinv_eig[j];
            }
            if (s_min > 0.0 && s_min > 1e-10 * s_max) {
                const double inv_lb = (1.0 + bdinv_frob2) / s_min
                                    + (n_nz_b > 0 ? (1.0 / d_min_nz) : 0.0);
                const double lb_min = 1.0 / inv_lb;
                const double ub_max = tr_a + d_max_nz + 2.0 * std::sqrt(b_frob2);
                if (ub_max > 0.0 && lb_min > 1e-26 * ub_max) {
                    // Certified: sigma_min(M_+) > 1e-13 * sigma_max(M_+) > 1e-14 * sigma_max!
                    // Exact subtraction-free Schur solve in O(p2 r1 + r1^2).
                    for (size_t r = 0; r < r1s; ++r) pinv_tmp1[r] = c_q1 ? c_q1[r] : 0.0;
                    double qf_blk = 0.0;
                    if (c_q2) {
                        for (size_t b = 0; b < p2s; ++b) {
                            if (!pinv_active_b[b] || c_q2[b] == 0.0) continue;
                            const double t = pinv_inv_d[b] * c_q2[b];
                            qf_blk += c_q2[b] * t;
                            const double* br = pinv_B.data() + b * r1s;
                            for (size_t r = 0; r < r1s; ++r) pinv_tmp1[r] -= br[r] * t;
                        }
                    }
                    double qf_s = 0.0;
                    for (size_t k = 0; k < r1s; ++k) {
                        double dot = 0.0;
                        for (size_t r = 0; r < r1s; ++r) dot += pinv_U[r * r1s + k] * pinv_tmp1[r];
                        qf_s += (dot * dot) / pinv_eig[k];
                    }
                    return std::max(0.0, qf_s + qf_blk);
                }
            }
        }

        // Exact unsquared thin SVD fallback via orthogonal block compression:
        //   M_tilde = [[R_perp, 0], [R_blk, diag(sqrt(d_b))]]  (size (m_perp + n_nz_b) x (r1 + n_nz_b))
        // satisfies M_tilde = U_orth^T M_+ exactly without squaring!
        const int m_cols = r1 + n_nz_b;
        if (m_cols <= 0) return 0.0;

        // Collect pure-Q_1 orthogonal rows (within-block demeaned for n_b >= 2 + unassigned rows).
        std::vector<double> perp_rows; // row-major n_perp x r1
        int n_perp = 0;
        for (size_t b = 0; b < p2s; ++b) {
            if (!pinv_active_b[b]) continue;
            const int32_t s_idx = design->blk_starts[b];
            const int32_t e_idx = design->blk_starts[b + 1u];
            if (e_idx - s_idx <= 1) continue;
            double ws = 0.0;
            for (int32_t t = s_idx; t < e_idx; ++t) {
                const double mi = mu[design->blk_rows[static_cast<size_t>(t)]];
                if (mi > 0.0) ws += mi;
            }
            if (!(ws > 0.0)) continue;
            const double inv_ws = 1.0 / ws;
            std::fill(pinv_tmp1.begin(), pinv_tmp1.end(), 0.0);
            for (int32_t t = s_idx; t < e_idx; ++t) {
                const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                const double mi = mu[i];
                if (!(mi > 0.0)) continue;
                const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) pinv_tmp1[r] += mi * qi[r];
            }
            for (size_t r = 0; r < r1s; ++r) pinv_tmp1[r] *= inv_ws;
            for (int32_t t = s_idx; t < e_idx; ++t) {
                const int32_t i = design->blk_rows[static_cast<size_t>(t)];
                const double mi = mu[i];
                if (!(mi > 0.0)) continue;
                const double sm = std::sqrt(mi);
                const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
                for (size_t r = 0; r < r1s; ++r) perp_rows.push_back(sm * (qi[r] - pinv_tmp1[r]));
                ++n_perp;
            }
        }
        for (int32_t t = design->blk_starts[p2s]; t < n; ++t) {
            const int32_t i = design->blk_rows[static_cast<size_t>(t)];
            const double mi = mu[i];
            if (!(mi > 0.0)) continue;
            const double sm = std::sqrt(mi);
            const double* qi = design->q1.data() + static_cast<size_t>(i) * r1s;
            for (size_t r = 0; r < r1s; ++r) perp_rows.push_back(sm * qi[r]);
            ++n_perp;
        }

        // Compress n_perp x r1 into m_perp x r1 via Householder QR (when n_perp > r1).
        int m_perp = n_perp;
        std::vector<double> r_perp; // column-major m_perp x r1
        if (n_perp > 0) {
            const size_t nps = static_cast<size_t>(n_perp);
            std::vector<double> p_col(nps * r1s, 0.0);
            for (int i = 0; i < n_perp; ++i) {
                for (size_t r = 0; r < r1s; ++r) {
                    p_col[r * nps + static_cast<size_t>(i)] = perp_rows[static_cast<size_t>(i) * r1s + r];
                }
            }
            if (n_perp > r1) {
                std::vector<double> v_h(nps, 0.0);
                for (int k = 0; k < r1; ++k) {
                    const size_t ks = static_cast<size_t>(k);
                    double* col_k = p_col.data() + ks * nps;
                    const double nx = schur_detail::safe_norm2(col_k + ks, n_perp - k);
                    if (!(nx > 0.0) || !std::isfinite(nx)) continue;
                    const double x0 = col_k[ks];
                    const double alpha = (x0 >= 0.0) ? -nx : nx;
                    const double v0 = x0 - alpha;
                    const double inv_v0 = 1.0 / v0;
                    const double beta = -v0 / alpha;
                    v_h[ks] = 1.0;
                    for (size_t i = ks + 1u; i < nps; ++i) v_h[i] = col_k[i] * inv_v0;
                    col_k[ks] = alpha;
                    for (size_t i = ks + 1u; i < nps; ++i) col_k[i] = 0.0;
                    for (size_t j = ks + 1u; j < r1s; ++j) {
                        double* col_j = p_col.data() + j * nps;
                        double dot = col_j[ks];
                        for (size_t i = ks + 1u; i < nps; ++i) dot += v_h[i] * col_j[i];
                        const double bd = beta * dot;
                        col_j[ks] -= bd;
                        for (size_t i = ks + 1u; i < nps; ++i) col_j[i] -= bd * v_h[i];
                    }
                }
                m_perp = r1;
                r_perp.assign(r1s * r1s, 0.0);
                for (size_t j = 0; j < r1s; ++j) {
                    for (size_t i = 0; i <= j; ++i) r_perp[j * r1s + i] = p_col[j * nps + i];
                }
            } else {
                r_perp.swap(p_col);
            }
        }

        // Assemble column-major M_tilde of shape (m_rows x m_cols), m_rows = m_perp + n_nz_b.
        const int m_rows = m_perp + n_nz_b;
        const size_t mrs = static_cast<size_t>(m_rows);
        const size_t mcs = static_cast<size_t>(m_cols);
        const size_t mps = static_cast<size_t>(m_perp);
        std::vector<double> m_tilde_col(mrs * mcs, 0.0);
        // Top-left m_perp x r1: R_perp.
        for (size_t r = 0; r < r1s; ++r) {
            for (size_t i = 0; i < mps; ++i) {
                m_tilde_col[r * mrs + i] = r_perp[r * mps + i];
            }
        }
        // Bottom n_nz_b rows: R_blk (cols 0..r1-1) and diag(sqrt(d_b)) (cols r1..m_cols-1).
        std::vector<double> c_sub(mcs, 0.0);
        for (size_t r = 0; r < r1s; ++r) c_sub[r] = c_q1 ? c_q1[r] : 0.0;
        for (int sb = 0; sb < n_nz_b; ++sb) {
            const size_t sbs = static_cast<size_t>(sb);
            const size_t b = static_cast<size_t>(pinv_sub_to_b[sbs]);
            const double sq_d = std::sqrt(pinv_d_b[b]);
            const size_t row_idx = mps + sbs;
            m_tilde_col[(r1s + sbs) * mrs + row_idx] = sq_d;
            if (sq_d > 0.0) {
                const double inv_sq_d = 1.0 / sq_d;
                const double* br = pinv_B.data() + b * r1s;
                for (size_t r = 0; r < r1s; ++r) {
                    m_tilde_col[r * mrs + row_idx] = br[r] * inv_sq_d;
                }
            }
            c_sub[r1s + sbs] = c_q2 ? c_q2[b] : 0.0;
        }

        return schur_detail::thin_svd_pinv_quadform(
            m_tilde_col.data(), m_rows, m_cols, c_sub.data(), 1e-14);
    }

    double poisson_quadform_factored(const double* c_q1, const double* c_q2) {
        if (!pinv_ready || pinv_rank == 0) return 0.0;
        const size_t r1s = static_cast<size_t>(r1);
        const size_t p2s = static_cast<size_t>(p2);
        fisher_pinv_solve(
            c_q1, c_q2,
            r1 > 0 ? solve_rhs1.data() : nullptr,
            p2 > 0 ? sb_vg2.data() : nullptr);
        double qf = 0.0;
        if (c_q1 && r1 > 0) {
            for (size_t r = 0; r < r1s; ++r) qf += c_q1[r] * solve_rhs1[r];
        }
        if (c_q2 && p2 > 0) {
            for (size_t b = 0; b < p2s; ++b) qf += c_q2[b] * sb_vg2[b];
        }
        return std::max(0.0, qf);
    }
};
