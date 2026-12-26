/*
 * quickmaffs_continuous.c — Pure ISO C99 + OpenMP native port of the
 * QuickMAFFS v1.2 continuous engine hot paths (Lane 2):
 *
 *   1. Robinson-Oshlack (2010) TMM normalization factors.
 *   2. Half-Sample Mode log2 centering (mode_center_log2).
 *   3. Law et al. (2014) voom-class LOWESS precision weights.
 *   4. Unclustered per-gene WLS + adaptive Donoho-Johnstone Huber Proposal 2
 *      IRLS + local Huber-bread guard + exact (X^T W_g X)^{-1} + omnibus F.
 *   5. Clustered weighted Huber Proposal 2 IRLS + weighted-mean shift-invariant
 *      centering (Carbon Bug #1) producing W_tot_eff / Y_c for CR2.
 *
 * Every formula replicates quickmaffs/continuous.py (commit a531196) exactly,
 * including sorted-sum (S_N/S_G-invariant) reduction order, numpy pairwise
 * summation, and numpy SVD rank tolerance semantics (via one-sided Jacobi SVD,
 * validated to agree with LAPACK gesdd rank decisions on 7000 stress designs).
 *
 * Build: gcc -std=c99 -O3 -Wall -Wextra -Werror -fPIC -shared -fopenmp
 *        native/quickmaffs_continuous.c -lm -o native/libquickmaffs_continuous.so
 */
#include "qm_continuous.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define QM_EPS 2.220446049250313e-16
#define QM_PI 3.14159265358979323846264338327950288

/* ===========================================================================
 * Section 1: Scalar / array utilities replicating numpy semantics.
 * ========================================================================= */

int qm_continuous_set_threads(int n_threads) {
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#else
    (void)n_threads;
#endif
    return 0;
}

/* numpy pairwise summation (numpy/core/src/umath/loops.c.src, PW_BLOCKSIZE=128). */
static double qm_pairwise_sum(const double *a, int64_t n) {
    if (n < 8) {
        double res = 0.0;
        int64_t i;
        for (i = 0; i < n; i++) {
            res += a[i];
        }
        return res;
    } else if (n <= 128) {
        double r[8];
        double res;
        int64_t i;
        int64_t k;
        for (k = 0; k < 8; k++) {
            r[k] = a[k];
        }
        for (i = 8; i < n - (n % 8); i += 8) {
            r[0] += a[i + 0];
            r[1] += a[i + 1];
            r[2] += a[i + 2];
            r[3] += a[i + 3];
            r[4] += a[i + 4];
            r[5] += a[i + 5];
            r[6] += a[i + 6];
            r[7] += a[i + 7];
        }
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) {
            res += a[i];
        }
        return res;
    } else {
        int64_t n2 = n / 2;
        n2 -= n2 % 8;
        return qm_pairwise_sum(a, n2) + qm_pairwise_sum(a + n2, n - n2);
    }
}

static double qm_mean(const double *a, int64_t n) {
    if (n <= 0) {
        return NAN;
    }
    return qm_pairwise_sum(a, n) / (double)n;
}

static int qm_cmp_double(const void *pa, const void *pb) {
    double a = *(const double *)pa;
    double b = *(const double *)pb;
    if (isnan(a)) {
        return isnan(b) ? 0 : 1;
    }
    if (isnan(b)) {
        return -1;
    }
    return (a > b) - (a < b);
}

static void qm_sort(double *a, int64_t n) {
    if (n > 1) {
        qsort(a, (size_t)n, sizeof(double), qm_cmp_double);
    }
}

typedef struct {
    double v;
    int64_t i;
} QMIdxVal;

/* Stable argsort: ties broken by original index (matches mergesort stability). */
static int qm_cmp_idxval(const void *pa, const void *pb) {
    const QMIdxVal *a = (const QMIdxVal *)pa;
    const QMIdxVal *b = (const QMIdxVal *)pb;
    if (a->v < b->v) {
        return -1;
    }
    if (a->v > b->v) {
        return 1;
    }
    return (a->i > b->i) - (a->i < b->i);
}

static void qm_argsort_stable(const double *a, int64_t n, int64_t *order, QMIdxVal *tmp) {
    int64_t i;
    for (i = 0; i < n; i++) {
        tmp[i].v = a[i];
        tmp[i].i = i;
    }
    if (n > 1) {
        qsort(tmp, (size_t)n, sizeof(QMIdxVal), qm_cmp_idxval);
    }
    for (i = 0; i < n; i++) {
        order[i] = tmp[i].i;
    }
}

/* k-th smallest (0-based) of a[0..n), in-place quickselect, median-of-3 pivot.
 * Returns the exact order statistic (bitwise identical to sorted[k] for finite
 * inputs); average O(n). Falls back to a full sort past a recursion-depth cap. */
static double qm_kth_smallest(double *a, int64_t n, int64_t k, int depth) {
    int64_t lo = 0;
    int64_t hi = n - 1;
    while (lo < hi) {
        int64_t mid;
        int64_t i;
        int64_t j;
        double pivot;
        double t;
        if (depth <= 0) {
            qm_sort(a, n);
            return a[k];
        }
        depth--;
        mid = lo + (hi - lo) / 2;
        /* median-of-3 pivot selection */
        if (a[mid] < a[lo]) {
            t = a[lo]; a[lo] = a[mid]; a[mid] = t;
        }
        if (a[hi] < a[lo]) {
            t = a[lo]; a[lo] = a[hi]; a[hi] = t;
        }
        if (a[hi] < a[mid]) {
            t = a[mid]; a[mid] = a[hi]; a[hi] = t;
        }
        pivot = a[mid];
        /* Hoare partition around pivot */
        i = lo;
        j = hi;
        for (;;) {
            while (a[i] < pivot) {
                i++;
            }
            while (a[j] > pivot) {
                j--;
            }
            if (i >= j) {
                break;
            }
            t = a[i]; a[i] = a[j]; a[j] = t;
            i++;
            j--;
        }
        /* a[lo..j] <= pivot <= a[j+1..hi]; recurse into the side containing k */
        if (k <= j) {
            hi = j;
        } else {
            lo = j + 1;
        }
    }
    return a[lo];
}

/* Median of an already-sorted array (numpy semantics: mean of middle pair). */
static double qm_median_sorted(const double *s, int64_t n) {
    if (n <= 0) {
        return NAN;
    }
    if (n & 1) {
        return s[n / 2];
    }
    return 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

static double qm_median_copy(const double *a, int64_t n, double *scratch) {
    if (n <= 0) {
        return NAN;
    }
    memcpy(scratch, a, (size_t)n * sizeof(double));
    qm_sort(scratch, n);
    return qm_median_sorted(scratch, n);
}

/* numpy quantile, method='linear', on an ascending-sorted array. */
static double qm_quantile_sorted(const double *s, int64_t n, double q) {
    double pos;
    double gamma;
    double a;
    double b;
    int64_t i;
    if (n <= 0) {
        return NAN;
    }
    if (n == 1) {
        return s[0];
    }
    pos = q * (double)(n - 1);
    i = (int64_t)floor(pos);
    if (i < 0) {
        i = 0;
    }
    if (i >= n - 1) {
        return s[n - 1];
    }
    gamma = pos - (double)i;
    a = s[i];
    b = s[i + 1];
    /* numpy _lerp: t >= 0.5 -> b - (b - a) * (1 - t); else a + (b - a) * t */
    if (gamma >= 0.5) {
        return b - (b - a) * (1.0 - gamma);
    }
    return a + (b - a) * gamma;
}

/* numpy interp with clamping (xp ascending, no duplicates). */
static double qm_interp_clamped(double x, const double *xp, const double *fp,
                                int64_t n, double left, double right) {
    int64_t lo;
    int64_t hi;
    double slope;
    if (n == 0) {
        return NAN;
    }
    if (n == 1) {
        return fp[0];
    }
    if (x < xp[0]) {
        return left;
    }
    if (x > xp[n - 1]) {
        return right;
    }
    lo = 0;
    hi = n - 1;
    while (hi - lo > 1) {
        int64_t mid = (lo + hi) / 2;
        if (xp[mid] <= x) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if (x == xp[hi]) {
        return fp[hi];
    }
    slope = (fp[hi] - fp[lo]) / (xp[hi] - xp[lo]);
    return slope * (x - xp[lo]) + fp[lo];
}

/* Tie-aware 1-based average ranks matching R rank(ties.method='average'). */
static void qm_average_ranks_1based(const double *arr, int64_t n, double *rk,
                                    int64_t *order, QMIdxVal *tmp, double *sorted_vals) {
    int64_t i;
    int64_t a;
    qm_argsort_stable(arr, n, order, tmp);
    for (i = 0; i < n; i++) {
        sorted_vals[i] = arr[order[i]];
    }
    a = 0;
    while (a < n) {
        int64_t b = a + 1;
        double rank;
        while (b < n && sorted_vals[b] == sorted_vals[a]) {
            b++;
        }
        /* group occupies sorted positions [a, b); 1-based ranks a+1..b */
        rank = 0.5 * ((double)a + (double)b - 1.0) + 1.0;
        for (i = a; i < b; i++) {
            rk[order[i]] = rank;
        }
        a = b;
    }
}

/* ===========================================================================
 * Section 2: Small dense linear algebra (LU with partial pivoting, symmetric
 * Jacobi eigendecomposition for pinv fallbacks, one-sided Jacobi SVD).
 * ========================================================================= */

/* Factor n x n row-major A in place. piv[i] = row swapped with row i at step i.
 * Returns 0 on success, 1 when an exactly-zero pivot is encountered (matching
 * LAPACK dgetrf info > 0 semantics that numpy relies on for LinAlgError). */
static int qm_lu_factor(double *A, int64_t *piv, int64_t n) {
    int64_t k;
    for (k = 0; k < n; k++) {
        int64_t p = k;
        double best = fabs(A[k * n + k]);
        int64_t i;
        for (i = k + 1; i < n; i++) {
            double v = fabs(A[i * n + k]);
            if (v > best) {
                best = v;
                p = i;
            }
        }
        if (best == 0.0) {
            return 1;
        }
        piv[k] = p;
        if (p != k) {
            for (i = 0; i < n; i++) {
                double t = A[k * n + i];
                A[k * n + i] = A[p * n + i];
                A[p * n + i] = t;
            }
        }
        for (i = k + 1; i < n; i++) {
            int64_t j;
            A[i * n + k] /= A[k * n + k];
            for (j = k + 1; j < n; j++) {
                A[i * n + j] -= A[i * n + k] * A[k * n + j];
            }
        }
    }
    return 0;
}

/* Solve A x = b given the LU factorization (A destroyed by factor). */
static void qm_lu_solve_factored(const double *LU, const int64_t *piv,
                                 const double *b, double *x, int64_t n) {
    int64_t i;
    for (i = 0; i < n; i++) {
        x[i] = b[i];
    }
    for (i = 0; i < n; i++) {
        if (piv[i] != i) {
            double t = x[i];
            x[i] = x[piv[i]];
            x[piv[i]] = t;
        }
    }
    for (i = 1; i < n; i++) {
        int64_t j;
        double s = x[i];
        for (j = 0; j < i; j++) {
            s -= LU[i * n + j] * x[j];
        }
        x[i] = s;
    }
    for (i = n - 1; i >= 0; i--) {
        int64_t j;
        double s = x[i];
        for (j = i + 1; j < n; j++) {
            s -= LU[i * n + j] * x[j];
        }
        x[i] = s / LU[i * n + i];
    }
}

/* Invert A into A_inv. lu: n*n scratch (LU copy), rhs/sol: n scratch, piv: n.
 * Returns 0 on success, 1 when exactly singular (numpy LinAlgError semantics). */
static int qm_lu_inv(const double *A, double *A_inv, double *lu, double *rhs,
                      double *sol, int64_t *piv, int64_t n) {
    int64_t j;
    int64_t i;
    memcpy(lu, A, (size_t)(n * n) * sizeof(double));
    if (qm_lu_factor(lu, piv, n) != 0) {
        return 1;
    }
    for (j = 0; j < n; j++) {
        for (i = 0; i < n; i++) {
            rhs[i] = (i == j) ? 1.0 : 0.0;
        }
        qm_lu_solve_factored((const double *)lu, (const int64_t *)piv, rhs, sol, n);
        for (i = 0; i < n; i++) {
            A_inv[i * n + j] = sol[i];
        }
    }
    return 0;
}

/* Cyclic Jacobi eigendecomposition of a symmetric n x n matrix.
 * A (row-major) is destroyed; evals (n) ascending-ish; evecs (n x n row-major)
 * receives eigenvectors as COLUMNS (evecs[i*n + j] = component i of vector j). */
static void qm_sym_eigen_jacobi(const double *A, double *evals, double *evecs,
                                 double *work, int64_t n) {
    int64_t i;
    int sweep;
    memcpy(work, A, (size_t)(n * n) * sizeof(double));
    for (i = 0; i < n * n; i++) {
        evecs[i] = 0.0;
    }
    for (i = 0; i < n; i++) {
        evecs[i * n + i] = 1.0;
    }
    for (sweep = 0; sweep < 100; sweep++) {
        double off = 0.0;
        int64_t p;
        for (p = 0; p < n; p++) {
            int64_t q;
            for (q = p + 1; q < n; q++) {
                off += fabs(work[p * n + q]);
            }
        }
        if (off <= QM_EPS * (double)(n * n) * 1e-3) {
            break;
        }
        for (p = 0; p < n; p++) {
            int64_t q;
            for (q = p + 1; q < n; q++) {
                double apq = work[p * n + q];
                double app;
                double aqq;
                double tau;
                double t;
                double c;
                double s;
                if (apq == 0.0) {
                    continue;
                }
                app = work[p * n + p];
                aqq = work[q * n + q];
                tau = (aqq - app) / (2.0 * apq);
                t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                c = 1.0 / sqrt(1.0 + t * t);
                s = t * c;
                for (i = 0; i < n; i++) {
                    double wp = work[i * n + p];
                    double wq = work[i * n + q];
                    work[i * n + p] = c * wp - s * wq;
                    work[i * n + q] = s * wp + c * wq;
                }
                for (i = 0; i < n; i++) {
                    double wp = work[p * n + i];
                    double wq = work[q * n + i];
                    work[p * n + i] = c * wp - s * wq;
                    work[q * n + i] = s * wp + c * wq;
                }
                for (i = 0; i < n; i++) {
                    double vp = evecs[i * n + p];
                    double vq = evecs[i * n + q];
                    evecs[i * n + p] = c * vp - s * vq;
                    evecs[i * n + q] = s * vp + c * vq;
                }
            }
        }
    }
    for (i = 0; i < n; i++) {
        evals[i] = work[i * n + i];
    }
}

/* Moore-Penrose pseudoinverse of a symmetric n x n matrix via Jacobi eigen.
 * Matches numpy.linalg.pinv semantics (cutoff = rcond * max singular value,
 * rcond = 1e-15) for symmetric inputs. scratch: work n*n, evals n, evecs n*n,
 * minv n*n. */
static void qm_sym_pinv(const double *A, double *A_inv, double *work, double *evals,
                        double *evecs, double *minv, int64_t n) {
    int64_t i;
    int64_t j;
    int64_t k;
    double maxabs = 0.0;
    double cutoff;
    qm_sym_eigen_jacobi(A, evals, evecs, work, n);
    for (i = 0; i < n; i++) {
        double v = fabs(evals[i]);
        if (v > maxabs) {
            maxabs = v;
        }
    }
    cutoff = 1e-15 * maxabs;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            double s = 0.0;
            for (k = 0; k < n; k++) {
                double lam = evals[k];
                double inv = (fabs(lam) > cutoff) ? 1.0 / lam : 0.0;
                s += evecs[i * n + k] * inv * evecs[j * n + k];
            }
            minv[i * n + j] = s;
        }
    }
    memcpy(A_inv, minv, (size_t)(n * n) * sizeof(double));
}

/* One-sided (Hestenes) Jacobi SVD of A (m x n row-major).
 * U: m x n out (left vectors, columns normalized where s > 0), s: n out
 * (descending), V: n x n out (right vectors as columns). A is not modified.
 * scratch: work m*n. Validated to reproduce LAPACK gesdd rank decisions under
 * the numpy tolerance tol = max(m, n) * eps * s_max on 7000 stress designs. */
static void qm_jacobi_svd(const double *A, int64_t m, int64_t n, double *U,
                          double *s, double *V, double *work) {
    int64_t i;
    int64_t j;
    int sweep;
    memcpy(work, A, (size_t)(m * n) * sizeof(double));
    for (i = 0; i < n * n; i++) {
        V[i] = 0.0;
    }
    for (j = 0; j < n; j++) {
        V[j * n + j] = 1.0;
    }
    for (sweep = 0; sweep < 100; sweep++) {
        int off = 0;
        int64_t p;
        for (p = 0; p < n; p++) {
            int64_t q;
            for (q = p + 1; q < n; q++) {
                double app = 0.0;
                double aqq = 0.0;
                double apq = 0.0;
                double tau;
                double t;
                double c;
                double sn;
                for (i = 0; i < m; i++) {
                    double up = work[i * n + p];
                    double uq = work[i * n + q];
                    app += up * up;
                    aqq += uq * uq;
                    apq += up * uq;
                }
                if (app == 0.0 || aqq == 0.0) {
                    continue;
                }
                if (fabs(apq) <= QM_EPS * sqrt(app * aqq)) {
                    continue;
                }
                off = 1;
                tau = (aqq - app) / (2.0 * apq);
                t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                c = 1.0 / sqrt(1.0 + t * t);
                sn = t * c;
                for (i = 0; i < m; i++) {
                    double up = work[i * n + p];
                    double uq = work[i * n + q];
                    work[i * n + p] = c * up - sn * uq;
                    work[i * n + q] = sn * up + c * uq;
                }
                for (i = 0; i < n; i++) {
                    double vp = V[i * n + p];
                    double vq = V[i * n + q];
                    V[i * n + p] = c * vp - sn * vq;
                    V[i * n + q] = sn * vp + c * vq;
                }
            }
        }
        if (!off) {
            break;
        }
    }
    for (j = 0; j < n; j++) {
        double nrm = 0.0;
        for (i = 0; i < m; i++) {
            double u = work[i * n + j];
            nrm += u * u;
        }
        s[j] = sqrt(nrm);
    }
    /* sort singular values descending, permuting U and V columns */
    {
        int64_t *idx = (int64_t *)malloc((size_t)n * sizeof(int64_t));
        double *Us = (double *)malloc((size_t)(m * n) * sizeof(double));
        double *Vs = (double *)malloc((size_t)(n * n) * sizeof(double));
        double *ss = (double *)malloc((size_t)n * sizeof(double));
        if (idx == NULL || Us == NULL || Vs == NULL || ss == NULL) {
            free(idx);
            free(Us);
            free(Vs);
            free(ss);
            /* fall back: leave unsorted (caller treats as failure via s[0] check) */
            for (j = 0; j < n; j++) {
                s[j] = -1.0;
            }
            return;
        }
        for (j = 0; j < n; j++) {
            idx[j] = j;
        }
        for (i = 1; i < n; i++) {
            int64_t key = idx[i];
            double kv = s[key];
            int64_t b = i - 1;
            while (b >= 0 && s[idx[b]] < kv) {
                idx[b + 1] = idx[b];
                b--;
            }
            idx[b + 1] = key;
        }
        for (j = 0; j < n; j++) {
            ss[j] = s[idx[j]];
            for (i = 0; i < m; i++) {
                Us[i * n + j] = work[i * n + idx[j]];
            }
            for (i = 0; i < n; i++) {
                Vs[i * n + j] = V[i * n + idx[j]];
            }
        }
        memcpy(work, Us, (size_t)(m * n) * sizeof(double));
        memcpy(V, Vs, (size_t)(n * n) * sizeof(double));
        memcpy(s, ss, (size_t)n * sizeof(double));
        free(idx);
        free(Us);
        free(Vs);
        free(ss);
    }
    for (j = 0; j < n; j++) {
        if (s[j] > 0.0) {
            double inv = 1.0 / s[j];
            for (i = 0; i < m; i++) {
                work[i * n + j] *= inv;
            }
        }
    }
    memcpy(U, work, (size_t)(m * n) * sizeof(double));
}

/* ===========================================================================
 * Section 3: GL(P)-invariant design canonicalization (port of
 * _canonicalize_design_and_contrasts). Computes the orthonormal column-space
 * basis Q (m x r), contrasts in Q-coordinates C_q (Q_c x r), estimability mask,
 * min-norm back-projection (r x P), OLS leverage H_diag (m) and OLS contrast
 * variance factors v_c_ols (Q_c). Returns the effective rank r (0 on failure).
 *
 * Scratch requirements (caller-provided, all row-major):
 *   Xeq m*P, Usvd m*P, V P*P, sv P, colnorm P, Ceq Q_c*P, projc Q_c*r_max,
 *   recon Q_c*P, cnorms Q_c, rnorms Q_c, zerohit Q_c (int64 or double flags),
 *   svdwork m*P.
 * Outputs Q (m*r_max), C_q (Q_c*r_max), est (Q_c int8), back_proj (r_max*P),
 * H_diag (m), v_c_ols (Q_c) are written by the caller's buffers.
 * ========================================================================= */
typedef struct {
    double *Xeq;    /* m*P */
    double *Usvd;   /* m*P */
    double *V;      /* P*P */
    double *sv;     /* P */
    double *colnorm;/* P */
    double *Ceq;    /* Q_c*P */
    double *projc;  /* Q_c*r_max */
    double *recon;  /* Q_c*P */
    double *cnorms; /* Q_c */
    double *rnorms; /* Q_c */
    double *zerohit;/* Q_c */
    double *svdwork;/* m*P */
} QMCanonScratch;

static int64_t qm_canonicalize(const double *X, int64_t m, int64_t P,
                               const double *C, int64_t Q_c, int64_t r_max,
                               double *Q, double *C_q, int8_t *est,
                               double *back_proj, double *H_diag, double *v_c_ols,
                               QMCanonScratch *sc) {
    int64_t i;
    int64_t j;
    int64_t k;
    int64_t q;
    int64_t rank = 0;
    double s_max;
    double tol_sv;

    if (P <= 0 || m <= 0) {
        return 0;
    }
    /* column norms of X (numpy linalg.norm: sqrt(pairwise sum of squares)) */
    for (j = 0; j < P; j++) {
        double acc;
        double *col = sc->svdwork; /* reuse as column buffer (m <= m*P) */
        for (i = 0; i < m; i++) {
            double v = X[i * P + j];
            col[i] = v * v;
        }
        acc = qm_pairwise_sum(col, m);
        sc->colnorm[j] = sqrt(acc);
    }
    /* equilibrate */
    for (i = 0; i < m; i++) {
        for (j = 0; j < P; j++) {
            double cn = sc->colnorm[j];
            sc->Xeq[i * P + j] = (cn > 0.0) ? X[i * P + j] / cn : 0.0;
        }
    }
    if (Q_c > 0 && C != NULL) {
        for (q = 0; q < Q_c; q++) {
            double zhit = 0.0;
            for (j = 0; j < P; j++) {
                double cn = sc->colnorm[j];
                sc->Ceq[q * P + j] = (cn > 0.0) ? C[q * P + j] / cn : 0.0;
                if (!(cn > 0.0) && C[q * P + j] != 0.0) {
                    zhit = 1.0;
                }
            }
            sc->zerohit[q] = zhit;
        }
    }
    /* SVD of equilibrated design */
    qm_jacobi_svd((const double *)sc->Xeq, m, P, sc->Usvd, sc->sv, sc->V, sc->svdwork);
    s_max = sc->sv[0];
    if (!(s_max > 0.0)) {
        return 0;
    }
    tol_sv = (double)(m > P ? m : P) * QM_EPS * s_max;
    while (rank < P && sc->sv[rank] > tol_sv) {
        rank++;
    }
    if (rank > r_max) {
        rank = r_max;
    }
    if (rank == 0) {
        return 0;
    }
    /* Q = U[:, :rank] (compact rank-stride output) */
    for (i = 0; i < m; i++) {
        for (k = 0; k < rank; k++) {
            Q[i * rank + k] = sc->Usvd[i * P + k];
        }
    }
    /* contrasts in Q-coordinates */
    if (Q_c > 0 && C != NULL) {
        for (q = 0; q < Q_c; q++) {
            double cn2 = 0.0;
            double rn2 = 0.0;
            for (k = 0; k < rank; k++) {
                double acc = 0.0;
                for (j = 0; j < P; j++) {
                    acc += sc->Ceq[q * P + j] * sc->V[j * P + k];
                }
                sc->projc[q * r_max + k] = acc;
            }
            for (j = 0; j < P; j++) {
                double rec = 0.0;
                for (k = 0; k < rank; k++) {
                    rec += sc->projc[q * r_max + k] * sc->V[j * P + k];
                }
                sc->recon[q * P + j] = rec;
            }
            for (j = 0; j < P; j++) {
                double ce = sc->Ceq[q * P + j];
                double df = ce - sc->recon[q * P + j];
                cn2 += ce * ce;
                rn2 += df * df;
            }
            sc->cnorms[q] = sqrt(cn2);
            sc->rnorms[q] = sqrt(rn2);
            {
                int ok = (sc->zerohit[q] == 0.0) && (sc->cnorms[q] > 0.0) &&
                         (sc->rnorms[q] <= 1e-8 * (sc->cnorms[q] > 1e-30 ? sc->cnorms[q] : 1e-30));
                est[q] = ok ? 1 : 0;
            }
            for (k = 0; k < rank; k++) {
                C_q[q * rank + k] = est[q] ? sc->projc[q * r_max + k] / sc->sv[k] : 0.0;
            }
            {
                double vc = 0.0;
                for (k = 0; k < rank; k++) {
                    double v = C_q[q * rank + k];
                    vc += v * v;
                }
                v_c_ols[q] = vc;
            }
        }
    }
    /* back-projection: beta = beta_q @ back_proj (min-norm in X coordinates) */
    for (k = 0; k < rank; k++) {
        for (j = 0; j < P; j++) {
            double cn = sc->colnorm[j];
            back_proj[k * P + j] = (cn > 0.0) ? sc->V[j * P + k] / sc->sv[k] / cn : 0.0;
        }
    }
    /* OLS leverage diagonal */
    for (i = 0; i < m; i++) {
        double h = 0.0;
        for (k = 0; k < rank; k++) {
            double v = Q[i * rank + k];
            h += v * v;
        }
        H_diag[i] = h;
    }
    return rank;
}

/* ===========================================================================
 * Section 4: Huber consistency constant E[psi_c(Z)^2], Z ~ N(0,1).
 * ========================================================================= */
static double qm_huber_beta_consistency(double c) {
    double phi_c;
    double tail;
    if (!isfinite(c)) {
        return 1.0;
    }
    phi_c = exp(-0.5 * c * c) * (1.0 / sqrt(2.0 * QM_PI));
    tail = 0.5 * erfc(c * (1.0 / sqrt(2.0))); /* norm_sf(c) */
    return (1.0 - 2.0 * tail) - 2.0 * c * phi_c + 2.0 * c * c * tail;
}

/* ===========================================================================
 * Section 5: Robinson-Oshlack (2010) TMM normalization factors.
 * ========================================================================= */

/* Per-thread scratch for the per-(reference, target-column) TMM kernel. */
typedef struct {
    double *logR;
    double *absE;
    double *vvec;
    double *wkeep;
    double *prod;
    double *rL;
    double *rS;
    double *svals;
    int64_t *order;
    QMIdxVal *tmp;
    int8_t *fin;
    int8_t *okm;
    int8_t *keepm;
} QMTmmKernel;

static int qm_tmm_kernel_init(QMTmmKernel *k, int64_t Gc) {
    memset(k, 0, sizeof(*k));
    k->logR = (double *)malloc((size_t)Gc * sizeof(double));
    k->absE = (double *)malloc((size_t)Gc * sizeof(double));
    k->vvec = (double *)malloc((size_t)Gc * sizeof(double));
    k->wkeep = (double *)malloc((size_t)Gc * sizeof(double));
    k->prod = (double *)malloc((size_t)Gc * sizeof(double));
    k->rL = (double *)malloc((size_t)Gc * sizeof(double));
    k->rS = (double *)malloc((size_t)Gc * sizeof(double));
    k->svals = (double *)malloc((size_t)Gc * sizeof(double));
    k->order = (int64_t *)malloc((size_t)Gc * sizeof(int64_t));
    k->tmp = (QMIdxVal *)malloc((size_t)Gc * sizeof(QMIdxVal));
    k->fin = (int8_t *)malloc((size_t)Gc * sizeof(int8_t));
    k->okm = (int8_t *)malloc((size_t)Gc * sizeof(int8_t));
    k->keepm = (int8_t *)malloc((size_t)Gc * sizeof(int8_t));
    return (k->logR && k->absE && k->vvec && k->wkeep && k->prod && k->rL && k->rS &&
            k->svals && k->order && k->tmp && k->fin && k->okm && k->keepm)
               ? 0
               : 1;
}

static void qm_tmm_kernel_free(QMTmmKernel *k) {
    free(k->logR);
    free(k->absE);
    free(k->vvec);
    free(k->wkeep);
    free(k->prod);
    free(k->rL);
    free(k->rS);
    free(k->svals);
    free(k->order);
    free(k->tmp);
    free(k->fin);
    free(k->okm);
    free(k->keepm);
    memset(k, 0, sizeof(*k));
}

/* One (reference, target-column) TMM log-factor contribution. Writes
 * log_f_r[jj] (0.0 when the pair is skipped). Replicates the Python inner loop
 * exactly, including average-rank trimming and sorted weighted sums. */
static void qm_tmm_pair(const double *Yclean, int64_t Gc, int64_t N, int64_t jj,
                        int64_t ref, double n_j, double n_ref,
                        const int8_t *ref_pos, const double *log2_ref,
                        const double *v_ref, double logratio_trim, double sum_trim,
                        double a_cutoff, double *log_f_r, QMTmmKernel *k) {
    int64_t i;
    int64_t n_fin = 0;
    int64_t n_ok = 0;
    double max_abs_logR = 0.0;
    if (jj == ref) {
        return;
    }
    for (i = 0; i < Gc; i++) {
        double yj = Yclean[i * N + jj];
        int fp = ref_pos[i] && (yj > 0.0);
        k->fin[i] = fp ? 1 : 0;
        if (fp) {
            n_fin++;
        }
    }
    if (n_fin < 1) {
        return;
    }
    for (i = 0; i < Gc; i++) {
        if (k->fin[i]) {
            double yj = Yclean[i * N + jj];
            double l2j = log2(yj / n_j);
            double l2r = log2_ref[i];
            double lgR = l2j - l2r;
            double aE = 0.5 * (l2j + l2r);
            double vv = (n_j - yj) / (n_j * yj) + v_ref[i];
            int ok = isfinite(lgR) && isfinite(aE) && (aE > a_cutoff) && isfinite(vv) &&
                     (vv > 0.0);
            k->okm[i] = ok ? 1 : 0;
            if (ok) {
                k->logR[n_ok] = lgR;
                k->absE[n_ok] = aE;
                k->vvec[n_ok] = vv;
                if (fabs(lgR) > max_abs_logR) {
                    max_abs_logR = fabs(lgR);
                }
                n_ok++;
            }
        }
    }
    if (n_ok < 1 || max_abs_logR < 1e-6) {
        return;
    }
    {
        int64_t loL = (int64_t)floor((double)n_ok * logratio_trim) + 1;
        int64_t hiL = n_ok + 1 - loL;
        int64_t loS = (int64_t)floor((double)n_ok * sum_trim) + 1;
        int64_t hiS = n_ok + 1 - loS;
        int64_t n_keep = 0;
        int64_t c = 0;
        double num;
        double den;
        qm_average_ranks_1based(k->logR, n_ok, k->rL, k->order, k->tmp, k->svals);
        qm_average_ranks_1based(k->absE, n_ok, k->rS, k->order, k->tmp, k->svals);
        for (i = 0; i < n_ok; i++) {
            int kp = (k->rL[i] >= (double)loL) && (k->rL[i] <= (double)hiL) &&
                     (k->rS[i] >= (double)loS) && (k->rS[i] <= (double)hiS);
            k->keepm[i] = kp ? 1 : 0;
            if (kp) {
                n_keep++;
            }
        }
        if (n_keep == 0) {
            return;
        }
        for (i = 0; i < n_ok; i++) {
            if (k->keepm[i]) {
                double w = 1.0 / k->vvec[i];
                k->wkeep[c] = w;
                k->prod[c] = w * k->logR[i];
                c++;
            }
        }
        qm_sort(k->prod, n_keep);
        qm_sort(k->wkeep, n_keep);
        num = qm_pairwise_sum(k->prod, n_keep);
        den = qm_pairwise_sum(k->wkeep, n_keep);
        if (den > 0.0 && isfinite(num / den)) {
            log_f_r[jj] = num / den;
        }
    }
    (void)n_ref;
}

int qm_tmm_norm_factors_c(const double *counts, int64_t G, int64_t N,
                          double logratio_trim, double sum_trim, double a_cutoff,
                          double *out_f) {
    int64_t i;
    int64_t j;
    int64_t Gc = 0;
    int64_t Gnz = 0;
    int64_t n_pos_lib = 0;
    int64_t n_valid = 0;
    int64_t n_refs = 0;
    int64_t *clean_idx = NULL;
    int64_t *nz_idx = NULL;
    int64_t *valid_cols = NULL;
    int64_t *ref_list = NULL;
    double *Yclean = NULL;
    double *lib = NULL;
    double *lib_safe = NULL;
    double *f75 = NULL;
    double *dist = NULL;
    double *log_f_acc = NULL;
    double *log_f_r = NULL;
    double *log2_ref = NULL;
    double *v_ref = NULL;
    int8_t *ref_pos = NULL;
    double *colbuf = NULL;
    double target = 0.0;
    int status = 1;

    if (counts == NULL || out_f == NULL || G < 0 || N < 0) {
        return 1;
    }
    if (N == 0) {
        return 0;
    }
    if (N == 1 || G == 0) {
        for (j = 0; j < N; j++) {
            out_f[j] = 1.0;
        }
        return 0;
    }

    clean_idx = (int64_t *)malloc((size_t)(G > 0 ? G : 1) * sizeof(int64_t));
    nz_idx = (int64_t *)malloc((size_t)(G > 0 ? G : 1) * sizeof(int64_t));
    valid_cols = (int64_t *)malloc((size_t)N * sizeof(int64_t));
    ref_list = (int64_t *)malloc((size_t)N * sizeof(int64_t));
    Yclean = (double *)malloc((size_t)(G * N > 0 ? G * N : 1) * sizeof(double));
    lib = (double *)malloc((size_t)N * sizeof(double));
    lib_safe = (double *)malloc((size_t)N * sizeof(double));
    f75 = (double *)malloc((size_t)N * sizeof(double));
    dist = (double *)malloc((size_t)N * sizeof(double));
    log_f_acc = (double *)calloc((size_t)N, sizeof(double));
    log_f_r = (double *)malloc((size_t)N * sizeof(double));
    log2_ref = (double *)malloc((size_t)(G > 0 ? G : 1) * sizeof(double));
    v_ref = (double *)malloc((size_t)(G > 0 ? G : 1) * sizeof(double));
    ref_pos = (int8_t *)malloc((size_t)(G > 0 ? G : 1) * sizeof(int8_t));
    colbuf = (double *)malloc((size_t)(G > N ? G : (N > 0 ? N : 1)) * sizeof(double));
    if (clean_idx == NULL || nz_idx == NULL || valid_cols == NULL || ref_list == NULL ||
        Yclean == NULL || lib == NULL || lib_safe == NULL || f75 == NULL || dist == NULL ||
        log_f_acc == NULL || log_f_r == NULL || log2_ref == NULL || v_ref == NULL ||
        ref_pos == NULL || colbuf == NULL) {
        goto cleanup;
    }

    /* row_ok: all finite and >= 0; Yclean keeps only clean rows */
    for (i = 0; i < G; i++) {
        int ok = 1;
        for (j = 0; j < N; j++) {
            double v = counts[i * N + j];
            if (!isfinite(v) || v < 0.0) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            clean_idx[Gc] = i;
            Gc++;
        }
    }
    if (Gc == 0) {
        for (j = 0; j < N; j++) {
            out_f[j] = 1.0;
        }
        status = 0;
        goto cleanup;
    }
    for (i = 0; i < Gc; i++) {
        memcpy(Yclean + i * N, counts + clean_idx[i] * N, (size_t)N * sizeof(double));
    }

    /* lib[j] = pairwise sum of the sorted column (S_G-invariant library sizes) */
    for (j = 0; j < N; j++) {
        for (i = 0; i < Gc; i++) {
            colbuf[i] = Yclean[i * N + j];
        }
        qm_sort(colbuf, Gc);
        lib[j] = qm_pairwise_sum(colbuf, Gc);
        if (lib[j] > 0.0) {
            n_pos_lib++;
        }
    }
    if (n_pos_lib <= 1) {
        for (j = 0; j < N; j++) {
            out_f[j] = 1.0;
        }
        status = 0;
        goto cleanup;
    }
    for (j = 0; j < N; j++) {
        lib_safe[j] = (lib[j] > 0.0) ? lib[j] : 1.0;
        if (lib[j] > 0.0) {
            valid_cols[n_valid] = j;
            n_valid++;
        }
    }

    /* nz_rows: row sums > 0 (non-negative entries: zero test is order-independent) */
    for (i = 0; i < Gc; i++) {
        double rs = 0.0;
        for (j = 0; j < N; j++) {
            rs += Yclean[i * N + j];
        }
        if (rs > 0.0) {
            nz_idx[Gnz] = i;
            Gnz++;
        }
    }
    if (Gnz == 0) {
        for (j = 0; j < N; j++) {
            out_f[j] = 1.0;
        }
        status = 0;
        goto cleanup;
    }

    /* f75[j] = 0.75-quantile of Y_nz[:, j] / lib_safe[j] (positive-lib only) */
    for (j = 0; j < N; j++) {
        if (lib[j] > 0.0) {
            for (i = 0; i < Gnz; i++) {
                colbuf[i] = Yclean[nz_idx[i] * N + j] / lib_safe[j];
            }
            qm_sort(colbuf, Gnz);
            f75[j] = qm_quantile_sorted(colbuf, Gnz, 0.75);
        } else {
            f75[j] = NAN;
        }
    }

    /* reference column selection (S_N-invariant) */
    {
        int all_zero_f75 = 1;
        int64_t r;
        double min_d;
        double tol_tie;
        double at;
        int64_t n_tied = 0;
        for (r = 0; r < n_valid; r++) {
            if (f75[valid_cols[r]] != 0.0) {
                all_zero_f75 = 0;
                break;
            }
        }
        if (all_zero_f75) {
            for (r = 0; r < n_valid; r++) {
                colbuf[r] = lib[valid_cols[r]];
            }
            qm_sort(colbuf, n_valid);
            target = qm_mean(colbuf, n_valid);
            for (r = 0; r < n_valid; r++) {
                dist[r] = fabs(lib[valid_cols[r]] - target);
            }
        } else {
            for (r = 0; r < n_valid; r++) {
                colbuf[r] = f75[valid_cols[r]];
            }
            qm_sort(colbuf, n_valid);
            target = qm_mean(colbuf, n_valid);
            for (r = 0; r < n_valid; r++) {
                dist[r] = fabs(f75[valid_cols[r]] - target);
            }
        }
        min_d = dist[0];
        for (r = 1; r < n_valid; r++) {
            if (dist[r] < min_d) {
                min_d = dist[r];
            }
        }
        at = fabs(target);
        tol_tie = min_d + 1e-14 * (at > 1.0 ? at : 1.0);
        for (r = 0; r < n_valid; r++) {
            if (dist[r] <= tol_tie) {
                ref_list[n_tied] = valid_cols[r];
                n_tied++;
            }
        }
        if (n_tied == 1) {
            n_refs = 1;
        } else {
            /* S_N/S_G-invariant tie-break on sorted column fingerprints:
             * key = (lib[j], max(sorted col), pairwise_sum(sorted col^2)).
             * Python: best_key = min(keys) (lexicographic); keep tied columns whose
             * key matches best_key within 1e-13 * max(1, |a|, |b|) per component. */
            double *key_lib = (double *)malloc((size_t)n_tied * sizeof(double));
            double *key_max = (double *)malloc((size_t)n_tied * sizeof(double));
            double *key_ss = (double *)malloc((size_t)n_tied * sizeof(double));
            int64_t *tied_idx = (int64_t *)malloc((size_t)n_tied * sizeof(int64_t));
            int64_t best = 0;
            if (key_lib == NULL || key_max == NULL || key_ss == NULL || tied_idx == NULL) {
                free(key_lib);
                free(key_max);
                free(key_ss);
                free(tied_idx);
                goto cleanup;
            }
            for (r = 0; r < n_tied; r++) {
                int64_t jj = ref_list[r];
                tied_idx[r] = jj;
                key_lib[r] = lib[jj];
                for (i = 0; i < Gnz; i++) {
                    colbuf[i] = Yclean[nz_idx[i] * N + jj];
                }
                qm_sort(colbuf, Gnz);
                key_max[r] = colbuf[Gnz - 1];
                for (i = 0; i < Gnz; i++) {
                    double v = colbuf[i];
                    colbuf[i] = v * v;
                }
                key_ss[r] = qm_pairwise_sum(colbuf, Gnz);
            }
            for (r = 1; r < n_tied; r++) {
                if (key_lib[r] < key_lib[best] ||
                    (key_lib[r] == key_lib[best] &&
                     (key_max[r] < key_max[best] ||
                      (key_max[r] == key_max[best] && key_ss[r] < key_ss[best])))) {
                    best = r;
                }
            }
            n_refs = 0;
            for (r = 0; r < n_tied; r++) {
                double a1 = key_lib[r];
                double b1 = key_lib[best];
                double a2 = key_max[r];
                double b2 = key_max[best];
                double a3 = key_ss[r];
                double b3 = key_ss[best];
                double m1 = fabs(a1) > fabs(b1) ? fabs(a1) : fabs(b1);
                double m2 = fabs(a2) > fabs(b2) ? fabs(a2) : fabs(b2);
                double m3 = fabs(a3) > fabs(b3) ? fabs(a3) : fabs(b3);
                double t1 = 1e-13 * (m1 > 1.0 ? m1 : 1.0);
                double t2 = 1e-13 * (m2 > 1.0 ? m2 : 1.0);
                double t3 = 1e-13 * (m3 > 1.0 ? m3 : 1.0);
                if (fabs(a1 - b1) <= t1 && fabs(a2 - b2) <= t2 && fabs(a3 - b3) <= t3) {
                    ref_list[n_refs] = tied_idx[r];
                    n_refs++;
                }
            }
            free(key_lib);
            free(key_max);
            free(key_ss);
            free(tied_idx);
            if (n_refs == 0) {
                goto cleanup; /* cannot happen: best matches itself */
            }
        }
    }

    /* main TMM accumulation over reference columns */
    {
        int64_t r;
        for (r = 0; r < n_refs; r++) {
            int64_t ref = ref_list[r];
            double n_ref = lib[ref];
            int64_t rr;
            for (i = 0; i < Gc; i++) {
                double v = Yclean[i * N + ref];
                ref_pos[i] = (v > 0.0) ? 1 : 0;
                log2_ref[i] = (v > 0.0) ? log2(v / n_ref) : 0.0;
                v_ref[i] = (v > 0.0) ? (n_ref - v) / (n_ref * v) : 0.0;
            }
            for (j = 0; j < N; j++) {
                log_f_r[j] = 0.0;
            }
            {
                int alloc_err = 0;
#ifdef _OPENMP
#pragma omp parallel
                {
                    QMTmmKernel k;
                    int kok;
                    memset(&k, 0, sizeof(k));
                    kok = qm_tmm_kernel_init(&k, Gc);
                    if (kok != 0) {
#pragma omp atomic write
                        alloc_err = 1;
                    }
#pragma omp for schedule(dynamic, 1) nowait
                    for (rr = 0; rr < n_valid; rr++) {
                        int64_t jj = valid_cols[rr];
                        if (kok == 0) {
                            qm_tmm_pair((const double *)Yclean, Gc, N, jj, ref, lib[jj], n_ref,
                                        (const int8_t *)ref_pos, (const double *)log2_ref,
                                        (const double *)v_ref, logratio_trim, sum_trim, a_cutoff,
                                        log_f_r, &k);
                        }
                    }
                    qm_tmm_kernel_free(&k);
                }
#else
                {
                    QMTmmKernel k;
                    memset(&k, 0, sizeof(k));
                    if (qm_tmm_kernel_init(&k, Gc) == 0) {
                        for (rr = 0; rr < n_valid; rr++) {
                            int64_t jj = valid_cols[rr];
                            qm_tmm_pair((const double *)Yclean, Gc, N, jj, ref, lib[jj], n_ref,
                                        (const int8_t *)ref_pos, (const double *)log2_ref,
                                        (const double *)v_ref, logratio_trim, sum_trim, a_cutoff,
                                        log_f_r, &k);
                        }
                    } else {
                        alloc_err = 1;
                    }
                    qm_tmm_kernel_free(&k);
                }
#endif
                if (alloc_err != 0) {
                    goto cleanup;
                }
            }
            /* center this reference pass across positive-library samples */
            for (rr = 0; rr < n_valid; rr++) {
                colbuf[rr] = log_f_r[valid_cols[rr]];
            }
            qm_sort(colbuf, n_valid);
            {
                double m = qm_mean(colbuf, n_valid);
                for (rr = 0; rr < n_valid; rr++) {
                    log_f_r[valid_cols[rr]] -= m;
                }
            }
            for (j = 0; j < N; j++) {
                log_f_acc[j] += log_f_r[j];
            }
        }
    }

    /* final factors: f = 2^log_f, geometrically centered over positive-lib samples */
    for (j = 0; j < N; j++) {
        out_f[j] = pow(2.0, log_f_acc[j] / (double)n_refs);
    }
    {
        int64_t r;
        double mean_log_f;
        for (r = 0; r < n_valid; r++) {
            colbuf[r] = log(out_f[valid_cols[r]]);
        }
        qm_sort(colbuf, n_valid);
        mean_log_f = qm_mean(colbuf, n_valid);
        for (r = 0; r < n_valid; r++) {
            int64_t jj = valid_cols[r];
            out_f[jj] = exp(log(out_f[jj]) - mean_log_f);
        }
    }
    for (j = 0; j < N; j++) {
        if (!(lib[j] > 0.0)) {
            out_f[j] = 1.0;
        }
    }
    status = 0;

cleanup:
    free(clean_idx);
    free(nz_idx);
    free(valid_cols);
    free(ref_list);
    free(Yclean);
    free(lib);
    free(lib_safe);
    free(f75);
    free(dist);
    free(log_f_acc);
    free(log_f_r);
    free(log2_ref);
    free(v_ref);
    free(ref_pos);
    free(colbuf);
    return status;
}

/* ===========================================================================
 * Section 6: Half-Sample Mode (HSM) and mode_center_log2.
 * ========================================================================= */

/* Recursive Half-Sample Mode on a non-empty ascending finite array.
 * Exact port of quickmaffs.scale._hsm_sorted including the scale_half
 * (peak > 1e150) overflow-safe width evaluation and symmetric tie-breaking. */
static double qm_hsm_sorted(const double *s, int64_t n) {
    double peak;
    double tol_w;
    int scale_half;
    int64_t h;
    if (n == 1) {
        return s[0];
    }
    peak = fabs(s[0]) > fabs(s[n - 1]) ? fabs(s[0]) : fabs(s[n - 1]);
    scale_half = peak > 1e150;
    tol_w = 64.0 * QM_EPS * (scale_half ? 0.5 * peak : peak);
    if (n == 2) {
        return scale_half ? (0.5 * s[0] + 0.5 * s[1]) : (0.5 * (s[0] + s[1]));
    }
    if (n == 3) {
        double w1;
        double w2;
        if (scale_half) {
            w1 = 0.5 * s[1] - 0.5 * s[0];
            w2 = 0.5 * s[2] - 0.5 * s[1];
        } else {
            w1 = s[1] - s[0];
            w2 = s[2] - s[1];
        }
        if (w1 + tol_w < w2) {
            return scale_half ? (0.5 * s[0] + 0.5 * s[1]) : (0.5 * (s[0] + s[1]));
        }
        if (w2 + tol_w < w1) {
            return scale_half ? (0.5 * s[1] + 0.5 * s[2]) : (0.5 * (s[1] + s[2]));
        }
        return s[1];
    }
    h = (n + 1) / 2;
    {
        int64_t nw = n - h + 1; /* number of widths */
        double *widths;
        int64_t *ties;
        double min_w;
        int64_t k = 0;
        int64_t i;
        double result;
        if (nw <= 0) {
            return s[0]; /* unreachable for n >= 4 */
        }
        widths = (double *)malloc((size_t)nw * sizeof(double));
        ties = (int64_t *)malloc((size_t)nw * sizeof(int64_t));
        if (widths == NULL || ties == NULL) {
            free(widths);
            free(ties);
            return s[0]; /* allocation failure: degenerate fallback */
        }
        for (i = 0; i < nw; i++) {
            widths[i] = scale_half ? (0.5 * s[h - 1 + i] - 0.5 * s[i])
                                   : (s[h - 1 + i] - s[i]);
        }
        min_w = widths[0];
        for (i = 1; i < nw; i++) {
            if (widths[i] < min_w) {
                min_w = widths[i];
            }
        }
        for (i = 0; i < nw; i++) {
            if (widths[i] <= min_w + tol_w) {
                ties[k] = i;
                k++;
            }
        }
        if (k == 1) {
            int64_t idx = ties[0];
            result = qm_hsm_sorted(s + idx, h);
        } else if (k & 1) {
            int64_t idx = ties[k / 2];
            result = qm_hsm_sorted(s + idx, h);
        } else {
            int64_t idx_lo = ties[k / 2 - 1];
            int64_t idx_hi = ties[k / 2];
            double wlo = scale_half ? (0.5 * s[idx_lo + h - 1] - 0.5 * s[idx_lo])
                                    : (s[idx_lo + h - 1] - s[idx_lo]);
            double whi = scale_half ? (0.5 * s[idx_hi + h - 1] - 0.5 * s[idx_hi])
                                    : (s[idx_hi + h - 1] - s[idx_hi]);
            if (min_w <= tol_w && wlo <= tol_w && whi <= tol_w) {
                double a_v = s[idx_lo];
                double b_v = s[idx_hi];
                result = scale_half ? (0.5 * a_v + 0.5 * b_v) : (0.5 * (a_v + b_v));
            } else {
                double left_m = qm_hsm_sorted(s + idx_lo, h);
                double right_m = qm_hsm_sorted(s + idx_hi, h);
                result = scale_half ? (0.5 * left_m + 0.5 * right_m)
                                    : (0.5 * (left_m + right_m));
            }
        }
        free(widths);
        free(ties);
        return result;
    }
}

/* half_sample_mode(x): finite-filter, sort ascending, recursive HSM.
 * Returns NaN when no finite values remain. */
static double qm_half_sample_mode(const double *x, int64_t n, double *scratch) {
    int64_t m = 0;
    int64_t i;
    for (i = 0; i < n; i++) {
        if (isfinite(x[i])) {
            scratch[m] = x[i];
            m++;
        }
    }
    if (m == 0) {
        return NAN;
    }
    qm_sort(scratch, m);
    return qm_hsm_sorted(scratch, m);
}

int qm_mode_center_log2_c(const double *M, int64_t G, int64_t N, double min_obs_frac,
                          double *out_norm, double *out_shifts) {
    int64_t i;
    int64_t j;
    int64_t n_keep = 0;
    int64_t min_obs;
    int64_t *keep_idx = NULL;
    int8_t *fink = NULL;
    double *sample_med = NULL;
    double *Mpre = NULL;
    double *ref = NULL;
    double *raw_shifts = NULL;
    double *colbuf = NULL;
    double *hsm_buf = NULL;
    double *n_obs_k = NULL;
    int status = 1;

    if (M == NULL || out_norm == NULL || out_shifts == NULL || G < 0 || N < 0) {
        return 1;
    }
    if (G == 0 || N <= 1) {
        if (G > 0 && N > 0) {
            memcpy(out_norm, M, (size_t)(G * N) * sizeof(double));
        }
        for (j = 0; j < N; j++) {
            out_shifts[j] = 0.0;
        }
        return 0;
    }

    keep_idx = (int64_t *)malloc((size_t)G * sizeof(int64_t));
    fink = (int8_t *)malloc((size_t)(G * N) * sizeof(int8_t));
    sample_med = (double *)malloc((size_t)N * sizeof(double));
    Mpre = (double *)malloc((size_t)(G * N) * sizeof(double));
    ref = (double *)malloc((size_t)G * sizeof(double));
    raw_shifts = (double *)malloc((size_t)N * sizeof(double));
    colbuf = (double *)malloc((size_t)(G > N ? G : N) * sizeof(double));
    hsm_buf = (double *)malloc((size_t)(G > N ? G : N) * sizeof(double));
    n_obs_k = (double *)malloc((size_t)G * sizeof(double));
    if (keep_idx == NULL || fink == NULL || sample_med == NULL || Mpre == NULL ||
        ref == NULL || raw_shifts == NULL || colbuf == NULL || hsm_buf == NULL ||
        n_obs_k == NULL) {
        goto cleanup;
    }

    /* keep mask: n_obs >= min_obs (fallback >= 2 when fewer than 20 qualify) */
    min_obs = (int64_t)ceil(min_obs_frac * (double)N);
    if (min_obs < 2) {
        min_obs = 2;
    }
    if (min_obs > N) {
        min_obs = N;
    }
    for (i = 0; i < G; i++) {
        int64_t nobs = 0;
        for (j = 0; j < N; j++) {
            if (isfinite(M[i * N + j])) {
                nobs++;
            }
        }
        n_obs_k[i] = (double)nobs;
        if (nobs >= min_obs) {
            keep_idx[n_keep] = i;
            n_keep++;
        }
    }
    if (n_keep < 20) {
        n_keep = 0;
        for (i = 0; i < G; i++) {
            if (n_obs_k[i] >= 2.0) {
                keep_idx[n_keep] = i;
                n_keep++;
            }
        }
    }
    if (n_keep == 0) {
        memcpy(out_norm, M, (size_t)(G * N) * sizeof(double));
        for (j = 0; j < N; j++) {
            out_shifts[j] = 0.0;
        }
        status = 0;
        goto cleanup;
    }

    /* fink over retained rows */
    for (i = 0; i < n_keep; i++) {
        int64_t gi = keep_idx[i];
        for (j = 0; j < N; j++) {
            fink[i * N + j] = isfinite(M[gi * N + j]) ? 1 : 0;
        }
    }

    /* sample_med[j] = median of retained finite entries in column j */
    for (j = 0; j < N; j++) {
        int64_t c = 0;
        for (i = 0; i < n_keep; i++) {
            if (fink[i * N + j]) {
                colbuf[c] = M[keep_idx[i] * N + j];
                c++;
            }
        }
        sample_med[j] = (c > 0) ? qm_median_copy(colbuf, c, hsm_buf) : NAN;
    }

    /* M_pre and per-feature reference profile (mean of pre-centered values) */
    for (i = 0; i < n_keep; i++) {
        int64_t gi = keep_idx[i];
        double acc = 0.0;
        int64_t nobs = 0;
        for (j = 0; j < N; j++) {
            if (fink[i * N + j]) {
                double v = M[gi * N + j] - sample_med[j];
                Mpre[i * N + j] = v;
                colbuf[j] = v;
                nobs++;
            } else {
                Mpre[i * N + j] = NAN;
                colbuf[j] = 0.0;
            }
        }
        /* numpy: ref = sum(where(fink, M_pre, 0), axis=1) / n_obs_k (pairwise) */
        acc = qm_pairwise_sum(colbuf, N);
        ref[i] = acc / (double)nobs;
        n_obs_k[i] = (double)nobs;
    }

    /* raw_shifts[j] = sample_med[j] + HSM(M_pre[fj, j] - ref[fj]) */
    for (j = 0; j < N; j++) {
        raw_shifts[j] = NAN;
        if (isfinite(sample_med[j])) {
            int64_t c = 0;
            for (i = 0; i < n_keep; i++) {
                if (fink[i * N + j]) {
                    colbuf[c] = Mpre[i * N + j] - ref[i];
                    c++;
                }
            }
            if (c > 0) {
                double delta = qm_half_sample_mode(colbuf, c, hsm_buf);
                if (isfinite(delta)) {
                    raw_shifts[j] = sample_med[j] + delta;
                }
            }
        }
    }

    /* median-zero the shifts */
    {
        int64_t c = 0;
        for (j = 0; j < N; j++) {
            if (isfinite(raw_shifts[j])) {
                colbuf[c] = raw_shifts[j];
                c++;
            }
        }
        if (c > 0) {
            double med_s = qm_median_copy(colbuf, c, hsm_buf);
            for (j = 0; j < N; j++) {
                out_shifts[j] = isfinite(raw_shifts[j]) ? raw_shifts[j] - med_s : 0.0;
            }
        } else {
            for (j = 0; j < N; j++) {
                out_shifts[j] = 0.0;
            }
        }
    }

    /* out_norm = M - shifts (NaN propagates) */
    for (i = 0; i < G; i++) {
        for (j = 0; j < N; j++) {
            out_norm[i * N + j] = M[i * N + j] - out_shifts[j];
        }
    }
    status = 0;

cleanup:
    free(keep_idx);
    free(fink);
    free(sample_med);
    free(Mpre);
    free(ref);
    free(raw_shifts);
    free(colbuf);
    free(hsm_buf);
    free(n_obs_k);
    return status;
}

/* ===========================================================================
 * Section 7: LOWESS (_lowess_1d_trend port) and voom precision weights.
 * ========================================================================= */

typedef struct {
    double *xs;
    double *ys;
    double *d;
    double *u;
    double *tricube;
    double *w;
    double *dx;
    double *dxc;
    double *wy;
    double *rob_w;
    double *fit_s;
    double *res;
    double *g_pred;
    double *grid;
    double *qs;
    double *sortbuf;
    int64_t *order;
    QMIdxVal *tmp;
    int8_t *fin;
} QMLowessScratch;

/* Pure-C port of quickmaffs.plugins.cross_cohort._lowess_1d_trend:
 * tricube-weighted local linear regression with 1 bisquare robust pass,
 * quantile grid evaluation and linear interpolation. x/y may contain NaN
 * (masked exactly like the Python reference). */
static void qm_lowess_1d(const double *x, const double *y, int64_t n_tot,
                         double frac, int64_t n_grid, double *out,
                         QMLowessScratch *sc) {
    int64_t i;
    int64_t n_fin = 0;
    double med_y;
    int64_t n_pts;
    int64_t m;
    int64_t n_grid_u = 0;
    int64_t k;
    int r_iter;

    if (n_tot == 0) {
        return;
    }
    for (i = 0; i < n_tot; i++) {
        sc->fin[i] = (isfinite(x[i]) && isfinite(y[i])) ? 1 : 0;
        if (sc->fin[i]) {
            n_fin++;
        }
    }
    if (n_fin == 0) {
        for (i = 0; i < n_tot; i++) {
            out[i] = 0.0;
        }
        return;
    }
    {
        int64_t c = 0;
        for (i = 0; i < n_tot; i++) {
            if (sc->fin[i]) {
                sc->sortbuf[c] = y[i];
                c++;
            }
        }
        med_y = qm_median_copy(sc->sortbuf, c, sc->d);
    }
    if (n_fin < 20) {
        for (i = 0; i < n_tot; i++) {
            out[i] = med_y;
        }
        return;
    }
    /* stable argsort of finite x */
    {
        int64_t c = 0;
        for (i = 0; i < n_tot; i++) {
            if (sc->fin[i]) {
                sc->xs[c] = x[i];
                sc->ys[c] = y[i];
                c++;
            }
        }
        qm_argsort_stable(sc->xs, n_fin, sc->order, sc->tmp);
        for (i = 0; i < n_fin; i++) {
            sc->sortbuf[i] = sc->xs[sc->order[i]];
        }
        memcpy(sc->xs, sc->sortbuf, (size_t)n_fin * sizeof(double));
        for (i = 0; i < n_fin; i++) {
            sc->sortbuf[i] = sc->ys[sc->order[i]];
        }
        memcpy(sc->ys, sc->sortbuf, (size_t)n_fin * sizeof(double));
    }
    {
        double x0 = sc->xs[0];
        double xs_span = sc->xs[n_fin - 1] - x0;
        if (!(xs_span > 0.0) || !isfinite(xs_span)) {
            for (i = 0; i < n_tot; i++) {
                out[i] = med_y;
            }
            return;
        }
        for (i = 0; i < n_fin; i++) {
            sc->xs[i] = (sc->xs[i] - x0) / xs_span;
        }
    }
    /* quantile grid */
    n_pts = n_grid < (n_fin / 20 > 12 ? n_fin / 20 : 12) ? n_grid
                                                         : (n_fin / 20 > 12 ? n_fin / 20 : 12);
    m = n_pts > 2 ? n_pts : 2;
    {
        double step = 1.0 / (double)(m - 1);
        for (i = 0; i < m; i++) {
            sc->qs[i] = (double)i * step;
        }
        sc->qs[m - 1] = 1.0;
        for (i = 0; i < m; i++) {
            sc->sortbuf[i] = qm_quantile_sorted(sc->xs, n_fin, sc->qs[i]);
        }
        /* unique (sorted) */
        qm_sort(sc->sortbuf, m);
        n_grid_u = 0;
        for (i = 0; i < m; i++) {
            if (n_grid_u == 0 || sc->sortbuf[i] != sc->grid[n_grid_u - 1]) {
                sc->grid[n_grid_u] = sc->sortbuf[i];
                n_grid_u++;
            }
        }
    }
    if (n_grid_u < 2) {
        for (i = 0; i < n_tot; i++) {
            out[i] = med_y;
        }
        return;
    }
    k = n_fin < (int64_t)ceil(frac * (double)n_fin) ? n_fin : (int64_t)ceil(frac * (double)n_fin);
    if (k < 15) {
        k = 15;
    }
    if (k > n_fin) {
        k = n_fin;
    }
    for (i = 0; i < n_fin; i++) {
        sc->rob_w[i] = 1.0;
        sc->fit_s[i] = med_y;
    }
    for (r_iter = 0; r_iter < 2; r_iter++) {
        int64_t gi;
        for (gi = 0; gi < n_grid_u; gi++) {
            double x0 = sc->grid[gi];
            double h;
            double sw;
            double xbar;
            double ybar;
            double sxx_c;
            for (i = 0; i < n_fin; i++) {
                double dd = fabs(sc->xs[i] - x0);
                sc->d[i] = dd;
            }
            if (k < n_fin) {
                memcpy(sc->sortbuf, sc->d, (size_t)n_fin * sizeof(double));
                h = qm_kth_smallest(sc->sortbuf, n_fin, k - 1, 48);
            } else {
                h = sc->d[0];
                for (i = 1; i < n_fin; i++) {
                    if (sc->d[i] > h) {
                        h = sc->d[i];
                    }
                }
            }
            if (h < 1e-12) {
                h = 1e-12;
            }
            for (i = 0; i < n_fin; i++) {
                double uu = sc->d[i] / h;
                if (uu < 0.0) {
                    uu = 0.0;
                }
                if (uu > 1.0) {
                    uu = 1.0;
                }
                sc->u[i] = uu;
                {
                    double t = 1.0 - uu * uu * uu;
                    sc->tricube[i] = t * t * t;
                }
                sc->w[i] = sc->tricube[i] * sc->rob_w[i];
            }
            sw = qm_pairwise_sum(sc->w, n_fin);
            if (sw <= 1e-15) {
                memcpy(sc->w, sc->tricube, (size_t)n_fin * sizeof(double));
                sw = qm_pairwise_sum(sc->w, n_fin);
                if (sw <= 1e-15) {
                    sc->g_pred[gi] = med_y;
                    continue;
                }
            }
            for (i = 0; i < n_fin; i++) {
                sc->dx[i] = sc->xs[i] - x0;
                sc->wy[i] = sc->w[i] * sc->dx[i];
            }
            xbar = qm_pairwise_sum(sc->wy, n_fin) / sw;
            for (i = 0; i < n_fin; i++) {
                sc->wy[i] = sc->w[i] * sc->ys[i];
            }
            ybar = qm_pairwise_sum(sc->wy, n_fin) / sw;
            for (i = 0; i < n_fin; i++) {
                sc->dxc[i] = sc->dx[i] - xbar;
                sc->wy[i] = sc->w[i] * sc->dxc[i] * sc->dxc[i];
            }
            sxx_c = qm_pairwise_sum(sc->wy, n_fin);
            if (sxx_c > 1e-12 * sw * (h * h > 1e-12 ? h * h : 1e-12)) {
                double slope;
                for (i = 0; i < n_fin; i++) {
                    sc->wy[i] = sc->w[i] * sc->dxc[i] * (sc->ys[i] - ybar);
                }
                slope = qm_pairwise_sum(sc->wy, n_fin) / sxx_c;
                sc->g_pred[gi] = ybar - slope * xbar;
            } else {
                sc->g_pred[gi] = ybar;
            }
        }
        for (i = 0; i < n_fin; i++) {
            sc->fit_s[i] = qm_interp_clamped(sc->xs[i], sc->grid, sc->g_pred, n_grid_u,
                                             sc->g_pred[0], sc->g_pred[n_grid_u - 1]);
        }
        if (r_iter == 0) {
            double mad;
            for (i = 0; i < n_fin; i++) {
                sc->res[i] = fabs(sc->ys[i] - sc->fit_s[i]);
            }
            memcpy(sc->sortbuf, sc->res, (size_t)n_fin * sizeof(double));
            qm_sort(sc->sortbuf, n_fin);
            mad = qm_median_sorted(sc->sortbuf, n_fin);
            if (mad > 1e-12) {
                for (i = 0; i < n_fin; i++) {
                    double ru = sc->res[i] / (6.0 * mad);
                    if (ru < 0.0) {
                        ru = 0.0;
                    }
                    if (ru > 1.0) {
                        ru = 1.0;
                    }
                    {
                        double t = 1.0 - ru * ru;
                        sc->rob_w[i] = t * t;
                    }
                }
            }
        }
    }
    /* map back to original order: fit_fin[order[i]] = fit_s[i]; out[fin] = fit_fin */
    for (i = 0; i < n_tot; i++) {
        out[i] = med_y;
    }
    {
        int64_t c = 0;
        for (i = 0; i < n_fin; i++) {
            sc->d[sc->order[i]] = sc->fit_s[i];
        }
        for (i = 0; i < n_tot; i++) {
            if (sc->fin[i]) {
                out[i] = sc->d[c];
                c++;
            }
        }
    }
}

/* Per-thread scratch for the voom per-gene OLS pass. */
typedef struct {
    double *bq;  /* r */
    double *eh;  /* N */
    double *rs;  /* N */
    double *sb;  /* N */
    double *lp1; /* N (2-D offset case) */
} QMVoomGeneScratch;

int qm_voom_weights_c(const double *E, const int8_t *valid_e, int64_t G, int64_t N,
                      const double *Q_des, int64_t r, double df_v,
                      const double *L_eff_1d, const double *L_eff_2d,
                      double *out_W) {
    int64_t i;
    int64_t j;
    int64_t n_valid = 0;
    int64_t *vidx = NULL;
    double *sx = NULL;
    double *sy = NULL;
    double *sy_smooth = NULL;
    double *log2Lp1 = NULL; /* 1-D: (N,); 2-D: (n_valid, N) */
    double *r_hat = NULL;    /* (n_valid, N) */
    double *uniq_x = NULL;
    double *uniq_y = NULL;
    int64_t *cnt_u = NULL;
    int64_t *order = NULL;
    QMIdxVal *tmp = NULL;
    QMLowessScratch sc;
    double mean_log2_Lp1 = 0.0;
    double log2_1e6 = log2(1e6);
    int use_2d;
    int status = 1;

    memset(&sc, 0, sizeof(sc));
    if (E == NULL || valid_e == NULL || out_W == NULL || Q_des == NULL || G < 0 || N < 0 ||
        r < 0) {
        return 1;
    }
    use_2d = (L_eff_2d != NULL);
    if (!use_2d && L_eff_1d == NULL) {
        return 1;
    }
    for (i = 0; i < G * N; i++) {
        out_W[i] = 1.0;
    }
    for (i = 0; i < G; i++) {
        if (valid_e[i]) {
            n_valid++;
        }
    }
    if (r <= 0 || !(df_v >= 1.0) || n_valid < 20) {
        return 0; /* all-ones weights, matching the Python gate */
    }

    vidx = (int64_t *)malloc((size_t)n_valid * sizeof(int64_t));
    sx = (double *)malloc((size_t)n_valid * sizeof(double));
    sy = (double *)malloc((size_t)n_valid * sizeof(double));
    sy_smooth = (double *)malloc((size_t)n_valid * sizeof(double));
    log2Lp1 = (double *)malloc((size_t)(use_2d ? n_valid * N : N) * sizeof(double));
    r_hat = (double *)malloc((size_t)(n_valid * N) * sizeof(double));
    uniq_x = (double *)malloc((size_t)n_valid * sizeof(double));
    uniq_y = (double *)malloc((size_t)n_valid * sizeof(double));
    cnt_u = (int64_t *)malloc((size_t)n_valid * sizeof(int64_t));
    order = (int64_t *)malloc((size_t)n_valid * sizeof(int64_t));
    tmp = (QMIdxVal *)malloc((size_t)n_valid * sizeof(QMIdxVal));
    sc.xs = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.ys = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.d = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.u = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.tricube = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.w = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.dx = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.dxc = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.wy = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.rob_w = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.fit_s = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.res = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.g_pred = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.grid = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.qs = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.sortbuf = (double *)malloc((size_t)n_valid * sizeof(double));
    sc.order = (int64_t *)malloc((size_t)n_valid * sizeof(int64_t));
    sc.tmp = (QMIdxVal *)malloc((size_t)n_valid * sizeof(QMIdxVal));
    sc.fin = (int8_t *)malloc((size_t)n_valid * sizeof(int8_t));
    if (vidx == NULL || sx == NULL || sy == NULL || sy_smooth == NULL || log2Lp1 == NULL ||
        r_hat == NULL || uniq_x == NULL || uniq_y == NULL || cnt_u == NULL || order == NULL ||
        tmp == NULL || sc.xs == NULL || sc.ys == NULL || sc.d == NULL || sc.u == NULL ||
        sc.tricube == NULL || sc.w == NULL || sc.dx == NULL || sc.dxc == NULL ||
        sc.wy == NULL || sc.rob_w == NULL || sc.fit_s == NULL || sc.res == NULL ||
        sc.g_pred == NULL || sc.grid == NULL || sc.qs == NULL || sc.sortbuf == NULL ||
        sc.order == NULL || sc.tmp == NULL || sc.fin == NULL) {
        goto cleanup;
    }

    {
        int64_t c = 0;
        for (i = 0; i < G; i++) {
            if (valid_e[i]) {
                vidx[c] = i;
                c++;
            }
        }
    }

    /* 1-D offset case: log2(L_eff + 1) and its sorted mean, computed upfront */
    if (!use_2d) {
        double *sb = (double *)malloc((size_t)N * sizeof(double));
        if (sb == NULL) {
            goto cleanup;
        }
        for (j = 0; j < N; j++) {
            log2Lp1[j] = log2(L_eff_1d[j] + 1.0);
            sb[j] = log2Lp1[j];
        }
        qm_sort(sb, N);
        mean_log2_Lp1 = qm_mean(sb, N);
        free(sb);
    }

    /* per-gene OLS quantities in the Q basis (OpenMP over valid genes) */
    {
        int alloc_err = 0;
#ifdef _OPENMP
#pragma omp parallel private(j)
        {
            QMVoomGeneScratch gs;
            int gok = 0;
            gs.bq = (double *)malloc((size_t)r * sizeof(double));
            gs.eh = (double *)malloc((size_t)N * sizeof(double));
            gs.rs = (double *)malloc((size_t)N * sizeof(double));
            gs.sb = (double *)malloc((size_t)N * sizeof(double));
            gs.lp1 = use_2d ? (double *)malloc((size_t)N * sizeof(double)) : NULL;
            gok = (gs.bq && gs.eh && gs.rs && gs.sb && (!use_2d || gs.lp1)) ? 1 : 0;
            if (!gok) {
#pragma omp atomic write
                alloc_err = 1;
            }
#pragma omp for schedule(static) nowait
            for (i = 0; i < n_valid; i++) {
                int64_t g = vidx[i];
                int64_t k;
                double s2_0;
                if (!gok) {
                    continue;
                }
                for (k = 0; k < r; k++) {
                    double acc = 0.0;
                    for (j = 0; j < N; j++) {
                        acc += E[g * N + j] * Q_des[j * r + k];
                    }
                    gs.bq[k] = acc;
                }
                for (j = 0; j < N; j++) {
                    double acc = 0.0;
                    for (k = 0; k < r; k++) {
                        acc += gs.bq[k] * Q_des[j * r + k];
                    }
                    gs.eh[j] = acc;
                    gs.rs[j] = E[g * N + j] - acc;
                    gs.sb[j] = gs.rs[j] * gs.rs[j];
                }
                qm_sort(gs.sb, N);
                s2_0 = qm_pairwise_sum(gs.sb, N) / df_v;
                sy[i] = pow(s2_0 > 1e-12 ? s2_0 : 1e-12, 0.25);
                if (use_2d) {
                    for (j = 0; j < N; j++) {
                        gs.lp1[j] = log2(L_eff_2d[g * N + j] + 1.0);
                        gs.sb[j] = E[g * N + j] + gs.lp1[j];
                    }
                    qm_sort(gs.sb, N);
                    sx[i] = qm_mean(gs.sb, N) - log2_1e6;
                    for (j = 0; j < N; j++) {
                        r_hat[i * N + j] = gs.eh[j] + gs.lp1[j] - log2_1e6;
                        log2Lp1[i * N + j] = gs.lp1[j];
                    }
                } else {
                    for (j = 0; j < N; j++) {
                        gs.sb[j] = E[g * N + j];
                    }
                    qm_sort(gs.sb, N);
                    sx[i] = qm_mean(gs.sb, N) + mean_log2_Lp1 - log2_1e6;
                    for (j = 0; j < N; j++) {
                        r_hat[i * N + j] = gs.eh[j] + log2Lp1[j] - log2_1e6;
                    }
                }
            }
            free(gs.bq);
            free(gs.eh);
            free(gs.rs);
            free(gs.sb);
            free(gs.lp1);
        }
#else
        {
            QMVoomGeneScratch gs;
            gs.bq = (double *)malloc((size_t)r * sizeof(double));
            gs.eh = (double *)malloc((size_t)N * sizeof(double));
            gs.rs = (double *)malloc((size_t)N * sizeof(double));
            gs.sb = (double *)malloc((size_t)N * sizeof(double));
            gs.lp1 = use_2d ? (double *)malloc((size_t)N * sizeof(double)) : NULL;
            if (gs.bq && gs.eh && gs.rs && gs.sb && (!use_2d || gs.lp1)) {
                for (i = 0; i < n_valid; i++) {
                    int64_t g = vidx[i];
                    int64_t k;
                    double s2_0;
                    for (k = 0; k < r; k++) {
                        double acc = 0.0;
                        for (j = 0; j < N; j++) {
                            acc += E[g * N + j] * Q_des[j * r + k];
                        }
                        gs.bq[k] = acc;
                    }
                    for (j = 0; j < N; j++) {
                        double acc = 0.0;
                        for (k = 0; k < r; k++) {
                            acc += gs.bq[k] * Q_des[j * r + k];
                        }
                        gs.eh[j] = acc;
                        gs.rs[j] = E[g * N + j] - acc;
                        gs.sb[j] = gs.rs[j] * gs.rs[j];
                    }
                    qm_sort(gs.sb, N);
                    s2_0 = qm_pairwise_sum(gs.sb, N) / df_v;
                    sy[i] = pow(s2_0 > 1e-12 ? s2_0 : 1e-12, 0.25);
                    if (use_2d) {
                        for (j = 0; j < N; j++) {
                            gs.lp1[j] = log2(L_eff_2d[g * N + j] + 1.0);
                            gs.sb[j] = E[g * N + j] + gs.lp1[j];
                        }
                        qm_sort(gs.sb, N);
                        sx[i] = qm_mean(gs.sb, N) - log2_1e6;
                        for (j = 0; j < N; j++) {
                            r_hat[i * N + j] = gs.eh[j] + gs.lp1[j] - log2_1e6;
                            log2Lp1[i * N + j] = gs.lp1[j];
                        }
                    } else {
                        for (j = 0; j < N; j++) {
                            gs.sb[j] = E[g * N + j];
                        }
                        qm_sort(gs.sb, N);
                        sx[i] = qm_mean(gs.sb, N) + mean_log2_Lp1 - log2_1e6;
                        for (j = 0; j < N; j++) {
                            r_hat[i * N + j] = gs.eh[j] + log2Lp1[j] - log2_1e6;
                        }
                    }
                }
            } else {
                alloc_err = 1;
            }
            free(gs.bq);
            free(gs.eh);
            free(gs.rs);
            free(gs.sb);
            free(gs.lp1);
        }
#endif
        if (alloc_err != 0) {
            goto cleanup;
        }
    }

    /* LOWESS smooth of sy on sx (frac=0.50, n_grid=128, as in run_log_wls_de) */
    qm_lowess_1d((const double *)sx, (const double *)sy, n_valid, 0.50, 128, sy_smooth, &sc);

    /* unique sx with mean sy_smooth per unique value (bincount semantics) */
    qm_argsort_stable((const double *)sx, n_valid, order, tmp);
    {
        int64_t n_u = 0;
        for (i = 0; i < n_valid; i++) {
            double xv = sx[order[i]];
            double yv = sy_smooth[order[i]];
            if (n_u == 0 || xv != uniq_x[n_u - 1]) {
                uniq_x[n_u] = xv;
                uniq_y[n_u] = yv;
                cnt_u[n_u] = 1;
                n_u++;
            } else {
                uniq_y[n_u - 1] += yv;
                cnt_u[n_u - 1] += 1;
            }
        }
        for (i = 0; i < n_u; i++) {
            uniq_y[i] /= (double)cnt_u[i];
        }
        /* precision weights: W = 1 / max(interp(r_hat), 1e-4)^4 */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(j)
#endif
        for (i = 0; i < n_valid; i++) {
            int64_t g = vidx[i];
            for (j = 0; j < N; j++) {
                double sd = qm_interp_clamped(r_hat[i * N + j], uniq_x, uniq_y, n_u,
                                              uniq_y[0], uniq_y[n_u - 1]);
                double sdm = sd > 1e-4 ? sd : 1e-4;
                out_W[g * N + j] = 1.0 / pow(sdm, 4.0);
            }
        }
    }
    status = 0;

cleanup:
    free(vidx);
    free(sx);
    free(sy);
    free(sy_smooth);
    free(log2Lp1);
    free(r_hat);
    free(uniq_x);
    free(uniq_y);
    free(cnt_u);
    free(order);
    free(tmp);
    free(sc.xs);
    free(sc.ys);
    free(sc.d);
    free(sc.u);
    free(sc.tricube);
    free(sc.w);
    free(sc.dx);
    free(sc.dxc);
    free(sc.wy);
    free(sc.rob_w);
    free(sc.fit_s);
    free(sc.res);
    free(sc.g_pred);
    free(sc.grid);
    free(sc.qs);
    free(sc.sortbuf);
    free(sc.order);
    free(sc.tmp);
    free(sc.fin);
    return status;
}

/* ===========================================================================
 * Section 8: Unclustered per-gene WLS + adaptive Huber Proposal 2 IRLS batch.
 * ========================================================================= */

static double qm_sign(double x) {
    return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0);
}

static void qm_matmul(const double *A, const double *B, double *C, int64_t n) {
    int64_t i;
    int64_t j;
    int64_t k;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) {
            double acc = 0.0;
            for (k = 0; k < n; k++) {
                acc += A[i * n + k] * B[k * n + j];
            }
            C[i * n + j] = acc;
        }
    }
}

static void qm_lu_inv_factored(const double *lu, const int64_t *piv, double *A_inv,
                               double *rhs, double *sol, int64_t n) {
    int64_t i;
    int64_t j;
    for (j = 0; j < n; j++) {
        for (i = 0; i < n; i++) {
            rhs[i] = (i == j) ? 1.0 : 0.0;
        }
        qm_lu_solve_factored(lu, piv, rhs, sol, n);
        for (i = 0; i < n; i++) {
            A_inv[i * n + j] = sol[i];
        }
    }
}

/* Per-thread arena for the gene batch kernels. */
typedef struct {
    double *dbuf;
    size_t dcap;
    size_t dused;
    int64_t *ibuf;
    size_t icap;
    size_t iused;
    double *cbuf; /* canonicalization scratch (carved once per thread) */
    size_t ccap;
    size_t cused;
    int8_t *est_buf; /* Q_c */
    QMCanonScratch canon;
} QMGeneArena;

static double *qa_d(QMGeneArena *a, size_t n) {
    double *p;
    if (a->dused + n > a->dcap) {
        return NULL;
    }
    p = a->dbuf + a->dused;
    a->dused += n;
    return p;
}

static int64_t *qa_i(QMGeneArena *a, size_t n) {
    int64_t *p;
    if (a->iused + n > a->icap) {
        return NULL;
    }
    p = a->ibuf + a->iused;
    a->iused += n;
    return p;
}

static double *qa_c(QMGeneArena *a, size_t n) {
    double *p;
    if (a->cused + n > a->ccap) {
        return NULL;
    }
    p = a->cbuf + a->cused;
    a->cused += n;
    return p;
}

static int qm_arena_init(QMGeneArena *a, int64_t N, int64_t P, int64_t r, int64_t Q_c,
                         int64_t r_max) {
    size_t gene_cap;
    size_t canon_cap;
    size_t i_cap;
    memset(a, 0, sizeof(*a));
    /* Partial rows carve their scratch arrays at r_max before determining
       observed rank, even when the full design is rank deficient. */
    if (r < r_max) {
        r = r_max;
    }
    gene_cap = (size_t)(40 * N + N * P + N * r + r * P + 30 * r * r + 15 * r +
                        6 * Q_c + 2 * Q_c * r + Q_c * P + 256);
    gene_cap = gene_cap * 2 + 1024;
    canon_cap = (size_t)(3 * N * P + P * P + 2 * P + 2 * Q_c * P + Q_c * r_max + 3 * Q_c + 64);
    canon_cap = canon_cap * 2 + 1024;
    i_cap = (size_t)(2 * r + N + 64) * 2 + 256;
    a->dbuf = (double *)malloc(gene_cap * sizeof(double));
    a->cbuf = (double *)malloc(canon_cap * sizeof(double));
    a->ibuf = (int64_t *)malloc(i_cap * sizeof(int64_t));
    a->est_buf = (int8_t *)malloc((size_t)(Q_c > 0 ? Q_c : 1) * sizeof(int8_t));
    if (a->dbuf == NULL || a->cbuf == NULL || a->ibuf == NULL || a->est_buf == NULL) {
        return 1;
    }
    a->dcap = gene_cap;
    a->ccap = canon_cap;
    a->icap = i_cap;
    /* carve persistent canonicalization scratch */
    a->canon.Xeq = qa_c(a, (size_t)N * (size_t)P);
    a->canon.Usvd = qa_c(a, (size_t)N * (size_t)P);
    a->canon.V = qa_c(a, (size_t)P * (size_t)P);
    a->canon.sv = qa_c(a, (size_t)P);
    a->canon.colnorm = qa_c(a, (size_t)P);
    a->canon.Ceq = qa_c(a, (size_t)Q_c * (size_t)P);
    a->canon.projc = qa_c(a, (size_t)Q_c * (size_t)r_max);
    a->canon.recon = qa_c(a, (size_t)Q_c * (size_t)P);
    a->canon.cnorms = qa_c(a, (size_t)Q_c);
    a->canon.rnorms = qa_c(a, (size_t)Q_c);
    a->canon.zerohit = qa_c(a, (size_t)Q_c);
    a->canon.svdwork = qa_c(a, (size_t)N * (size_t)P);
    if (a->canon.Xeq == NULL || a->canon.Usvd == NULL || a->canon.V == NULL ||
        a->canon.sv == NULL || a->canon.colnorm == NULL || a->canon.Ceq == NULL ||
        a->canon.projc == NULL || a->canon.recon == NULL || a->canon.cnorms == NULL ||
        a->canon.rnorms == NULL || a->canon.zerohit == NULL || a->canon.svdwork == NULL) {
        return 1;
    }
    return 0;
}

static void qm_arena_free(QMGeneArena *a) {
    free(a->dbuf);
    free(a->cbuf);
    free(a->ibuf);
    free(a->est_buf);
    memset(a, 0, sizeof(*a));
}

/* Complete-row gene kernel. betaq/Ginv/vc alias the caller's output rows. */
static void qm_gene_complete(const double *Yrow, const double *Wrow, const double *Q,
                             const double *C_q, const int8_t *est_mask,
                             const double *back_proj, const double *H_ols,
                             const double *v_c_ols, int64_t N, int64_t P, int64_t r,
                             int64_t Q_c, double df_full, int huber_adaptive,
                             double ch_explicit, double *beta_out_row,
                             double *beta_q_out_row, double *s2_raw_g, double *df_res_g,
                             double *v_c_mat_row, int8_t *testable_row,
                             double *G_inv_out_row, QMGeneArena *ar) {
    int64_t j;
    int64_t k;
    int64_t a;
    int64_t b;
    int64_t q;
    int64_t p;
    int weighted = (Wrow != NULL);
    double *betaq = beta_q_out_row;
    double *Ginv = G_inv_out_row;
    double *vc = v_c_mat_row;
    double *rw = qa_d(ar, (size_t)N);
    double *w_h = qa_d(ar, (size_t)N);
    double *u = qa_d(ar, (size_t)N);
    double *psi = qa_d(ar, (size_t)N);
    double *psip = qa_d(ar, (size_t)N);
    double *linfl = qa_d(ar, (size_t)N);
    double *lnum = qa_d(ar, (size_t)N);
    double *e2 = qa_d(ar, (size_t)N);
    double *omh = qa_d(ar, (size_t)N);
    double *somh = qa_d(ar, (size_t)N);
    double *Hc = qa_d(ar, (size_t)N);
    double *sw = qa_d(ar, (size_t)N);
    double *wtot = qa_d(ar, (size_t)N);
    double *radj = qa_d(ar, (size_t)N);
    double *psiadj = qa_d(ar, (size_t)N);
    double *resid = qa_d(ar, (size_t)N);
    double *sortbuf = qa_d(ar, (size_t)N);
    double *betaq_ols = qa_d(ar, (size_t)r);
    double *rhs = qa_d(ar, (size_t)r);
    double *tvec = qa_d(ar, (size_t)r);
    double *Gm = qa_d(ar, (size_t)(r * r));
    double *Gbase = qa_d(ar, (size_t)(r * r));
    double *B = qa_d(ar, (size_t)(r * r));
    double *Breg = qa_d(ar, (size_t)(r * r));
    double *Binv = qa_d(ar, (size_t)(r * r));
    double *BG = qa_d(ar, (size_t)(r * r));
    double *M1 = qa_d(ar, (size_t)(r * r));
    double *M2 = qa_d(ar, (size_t)(r * r));
    double *lu = qa_d(ar, (size_t)(r * r));
    double *eigwork = qa_d(ar, (size_t)(r * r));
    double *evecs = qa_d(ar, (size_t)(r * r));
    double *minv = qa_d(ar, (size_t)(r * r));
    double *evals = qa_d(ar, (size_t)r);
    double *rhsl = qa_d(ar, (size_t)r);
    double *soll = qa_d(ar, (size_t)r);
    int64_t *piv = qa_i(ar, (size_t)r);
    double ch_eff;
    double s2;
    double y_scale;
    double w_scale;
    int zero_fit;

    if (rw == NULL || w_h == NULL || u == NULL || psi == NULL || psip == NULL ||
        linfl == NULL || lnum == NULL || e2 == NULL || omh == NULL || somh == NULL ||
        Hc == NULL || sw == NULL || wtot == NULL || radj == NULL || psiadj == NULL ||
        resid == NULL || sortbuf == NULL || betaq_ols == NULL || rhs == NULL ||
        tvec == NULL || Gm == NULL || Gbase == NULL || B == NULL || Breg == NULL ||
        Binv == NULL || BG == NULL || M1 == NULL || M2 == NULL || lu == NULL ||
        eigwork == NULL || evecs == NULL || minv == NULL || evals == NULL ||
        rhsl == NULL || soll == NULL || piv == NULL) {
        return; /* arena exhausted (defensive; sizing has 2x slack) */
    }

    /* ---- 1. initial WLS/OLS fit ---- */
    if (!weighted) {
        for (k = 0; k < r; k++) {
            double acc = 0.0;
            for (j = 0; j < N; j++) {
                acc += Yrow[j] * Q[j * r + k];
            }
            betaq[k] = acc;
        }
        for (a = 0; a < r * r; a++) {
            Ginv[a] = 0.0;
        }
        for (a = 0; a < r; a++) {
            Ginv[a * r + a] = 1.0;
        }
        for (j = 0; j < N; j++) {
            Hc[j] = H_ols[j];
        }
        for (q = 0; q < Q_c; q++) {
            vc[q] = v_c_ols[q];
        }
    } else {
        for (a = 0; a < r; a++) {
            for (b = 0; b < r; b++) {
                double acc = 0.0;
                for (j = 0; j < N; j++) {
                    acc += Wrow[j] * Q[j * r + a] * Q[j * r + b];
                }
                Gm[a * r + b] = acc;
            }
        }
        for (a = 0; a < r; a++) {
            for (b = a + 1; b < r; b++) {
                double v = 0.5 * (Gm[a * r + b] + Gm[b * r + a]);
                Gm[a * r + b] = v;
                Gm[b * r + a] = v;
            }
        }
        for (k = 0; k < r; k++) {
            double acc = 0.0;
            for (j = 0; j < N; j++) {
                acc += Wrow[j] * Yrow[j] * Q[j * r + k];
            }
            rhs[k] = acc;
        }
        memcpy(lu, Gm, (size_t)(r * r) * sizeof(double));
        if (qm_lu_factor(lu, piv, r) == 0) {
            qm_lu_solve_factored((const double *)lu, (const int64_t *)piv, rhs, betaq, r);
            qm_lu_inv_factored((const double *)lu, (const int64_t *)piv, Ginv, rhsl, soll, r);
        } else {
            /* numpy per-row pinv fallback */
            qm_sym_pinv((const double *)Gm, Ginv, eigwork, evals, evecs, minv, r);
            for (a = 0; a < r; a++) {
                double acc = 0.0;
                for (b = 0; b < r; b++) {
                    acc += Ginv[a * r + b] * rhs[b];
                }
                tvec[a] = acc;
            }
            memcpy(betaq, tvec, (size_t)r * sizeof(double));
        }
        for (j = 0; j < N; j++) {
            double acc = 0.0;
            for (a = 0; a < r; a++) {
                for (b = 0; b < r; b++) {
                    acc += Q[j * r + a] * Ginv[a * r + b] * Q[j * r + b];
                }
            }
            Hc[j] = acc * Wrow[j];
        }
        for (q = 0; q < Q_c; q++) {
            double acc = 0.0;
            for (a = 0; a < r; a++) {
                for (b = 0; b < r; b++) {
                    acc += C_q[q * r + a] * Ginv[a * r + b] * C_q[q * r + b];
                }
            }
            vc[q] = acc;
        }
    }

    /* ---- 2. residuals, s2, zero-fit snap ---- */
    for (j = 0; j < N; j++) {
        double acc = 0.0;
        for (k = 0; k < r; k++) {
            acc += betaq[k] * Q[j * r + k];
        }
        resid[j] = Yrow[j] - acc;
        sortbuf[j] = weighted ? Wrow[j] * resid[j] * resid[j] : resid[j] * resid[j];
    }
    qm_sort(sortbuf, N);
    s2 = qm_pairwise_sum(sortbuf, N) / df_full;
    y_scale = 1.0;
    for (j = 0; j < N; j++) {
        double av = fabs(Yrow[j]);
        if (av > y_scale) {
            y_scale = av;
        }
    }
    w_scale = 1.0;
    if (weighted) {
        w_scale = qm_mean(Wrow, N);
        if (w_scale < 1.0) {
            w_scale = 1.0;
        }
    }
    zero_fit = s2 <= (1e-12 * y_scale) * (1e-12 * y_scale) * w_scale;
    if (zero_fit) {
        s2 = 0.0;
    }
    memcpy(betaq_ols, betaq, (size_t)r * sizeof(double));

    /* ---- 3. adaptive Huber Proposal 2 IRLS + local bread guard ---- */
    if (huber_adaptive) {
        ch_eff = (df_full <= 8.0)
                     ? 2.8
                     : (2.5 > sqrt(2.0 * log((double)(N > 2 ? N : 2)))
                            ? 2.5
                            : sqrt(2.0 * log((double)(N > 2 ? N : 2))));
    } else {
        ch_eff = ch_explicit;
    }
    if (isfinite(ch_eff) && df_full >= 4.0 && !zero_fit) {
        double beta_h = qm_huber_beta_consistency(ch_eff);
        double sig;
        int64_t n_drop = (int64_t)floor(0.02 * (double)N);
        int64_t k_keep;
        int it;
        int clipped = 0;
        if (n_drop < 1) {
            n_drop = 1;
        }
        k_keep = N - n_drop;
        if (k_keep < (r > 2 ? r : 2)) {
            k_keep = (r > 2 ? r : 2);
        }
        for (j = 0; j < N; j++) {
            omh[j] = 1.0 - Hc[j];
            if (omh[j] < 0.20) {
                omh[j] = 0.20;
            }
            somh[j] = sqrt(omh[j]);
            sw[j] = weighted ? sqrt(Wrow[j]) : 1.0;
            rw[j] = sw[j] * resid[j];
            e2[j] = rw[j] * rw[j] / omh[j];
        }
        memcpy(sortbuf, e2, (size_t)N * sizeof(double));
        qm_sort(sortbuf, N);
        sig = sqrt(qm_mean(sortbuf, k_keep) > 1e-12 ? qm_mean(sortbuf, k_keep) : 1e-12);
        for (it = 0; it < 10; it++) {
            int changed = 0;
            for (j = 0; j < N; j++) {
                double denom = sig * somh[j];
                if (denom < 1e-12) {
                    denom = 1e-12;
                }
                u[j] = fabs(rw[j]) / denom;
                w_h[j] = (u[j] <= ch_eff) ? 1.0 : ch_eff / (u[j] > 1e-12 ? u[j] : 1e-12);
                if (w_h[j] < 1.0 - 1e-12) {
                    changed = 1;
                }
            }
            if (!changed) {
                break;
            }
            for (j = 0; j < N; j++) {
                wtot[j] = weighted ? Wrow[j] * w_h[j] : w_h[j];
            }
            for (a = 0; a < r; a++) {
                for (b = 0; b < r; b++) {
                    double acc = 0.0;
                    for (j = 0; j < N; j++) {
                        acc += wtot[j] * Q[j * r + a] * Q[j * r + b];
                    }
                    Gm[a * r + b] = acc;
                }
            }
            for (a = 0; a < r; a++) {
                for (b = a + 1; b < r; b++) {
                    double v = 0.5 * (Gm[a * r + b] + Gm[b * r + a]);
                    Gm[a * r + b] = v;
                    Gm[b * r + a] = v;
                }
            }
            for (k = 0; k < r; k++) {
                double acc = 0.0;
                for (j = 0; j < N; j++) {
                    acc += wtot[j] * Yrow[j] * Q[j * r + k];
                }
                rhs[k] = acc;
            }
            memcpy(lu, Gm, (size_t)(r * r) * sizeof(double));
            if (qm_lu_factor(lu, piv, r) == 0) {
                qm_lu_solve_factored((const double *)lu, (const int64_t *)piv, rhs, tvec, r);
                memcpy(betaq, tvec, (size_t)r * sizeof(double));
            } else {
                qm_sym_pinv((const double *)Gm, Binv, eigwork, evals, evecs, minv, r);
                for (a = 0; a < r; a++) {
                    double acc = 0.0;
                    for (b = 0; b < r; b++) {
                        acc += Binv[a * r + b] * rhs[b];
                    }
                    tvec[a] = acc;
                }
                memcpy(betaq, tvec, (size_t)r * sizeof(double));
            }
            for (j = 0; j < N; j++) {
                double acc = 0.0;
                double aa;
                double clip;
                for (k = 0; k < r; k++) {
                    acc += betaq[k] * Q[j * r + k];
                }
                resid[j] = Yrow[j] - acc;
                rw[j] = sw[j] * resid[j];
                radj[j] = rw[j] / somh[j];
                aa = fabs(radj[j]);
                clip = ch_eff * sig;
                psiadj[j] = qm_sign(radj[j]) * (aa < clip ? aa : clip);
                sortbuf[j] = psiadj[j] * psiadj[j];
            }
            qm_sort(sortbuf, N);
            sig = sqrt((qm_mean(sortbuf, N) / beta_h) > 1e-12 ? (qm_mean(sortbuf, N) / beta_h)
                                                              : 1e-12);
        }
        for (j = 0; j < N; j++) {
            double denom = sig * somh[j];
            if (denom < 1e-12) {
                denom = 1e-12;
            }
            u[j] = fabs(rw[j]) / denom;
            if (u[j] > ch_eff) {
                clipped = 1;
            }
        }
        if (!clipped) {
            memcpy(betaq, betaq_ols, (size_t)r * sizeof(double));
        } else {
            double m;
            double K;
            double s2_mod;
            double s2_local;
            double m2max;
            for (j = 0; j < N; j++) {
                double aa = fabs(rw[j]);
                double clip = ch_eff * sig * somh[j];
                psi[j] = qm_sign(rw[j]) * (aa < clip ? aa : clip);
                psip[j] = (u[j] <= ch_eff) ? 1.0 : 0.0;
            }
            m = qm_mean(psip, N);
            if (m < 0.35) {
                m = 0.35;
            }
            K = 1.0 + ((double)r / (double)N) * ((1.0 - m) / m);
            for (j = 0; j < N; j++) {
                sortbuf[j] = psi[j] * psi[j];
            }
            qm_sort(sortbuf, N);
            s2_mod = (K * K / (m * m)) * qm_pairwise_sum(sortbuf, N) / df_full;
            /* local Huber-bread variance guard */
            for (j = 0; j < N; j++) {
                wtot[j] = weighted ? Wrow[j] * psip[j] : psip[j];
            }
            for (a = 0; a < r; a++) {
                for (b = 0; b < r; b++) {
                    double acc = 0.0;
                    for (j = 0; j < N; j++) {
                        acc += wtot[j] * Q[j * r + a] * Q[j * r + b];
                    }
                    B[a * r + b] = acc;
                }
            }
            for (a = 0; a < r; a++) {
                for (b = a + 1; b < r; b++) {
                    double v = 0.5 * (B[a * r + b] + B[b * r + a]);
                    B[a * r + b] = v;
                    B[b * r + a] = v;
                }
            }
            if (weighted) {
                for (a = 0; a < r; a++) {
                    for (b = 0; b < r; b++) {
                        double acc = 0.0;
                        for (j = 0; j < N; j++) {
                            acc += Wrow[j] * Q[j * r + a] * Q[j * r + b];
                        }
                        Gbase[a * r + b] = acc;
                    }
                }
                for (a = 0; a < r; a++) {
                    for (b = a + 1; b < r; b++) {
                        double v = 0.5 * (Gbase[a * r + b] + Gbase[b * r + a]);
                        Gbase[a * r + b] = v;
                        Gbase[b * r + a] = v;
                    }
                }
            } else {
                for (a = 0; a < r * r; a++) {
                    Gbase[a] = 0.0;
                }
                for (a = 0; a < r; a++) {
                    Gbase[a * r + a] = 1.0;
                }
            }
            for (a = 0; a < r * r; a++) {
                Breg[a] = B[a] + 1e-6 * m * Gbase[a];
            }
            if (qm_lu_inv((const double *)Breg, Binv, lu, rhsl, soll, piv, r) != 0) {
                qm_sym_pinv((const double *)Breg, Binv, eigwork, evals, evecs, minv, r);
            }
            qm_matmul((const double *)Gbase, (const double *)Binv, M1, r);
            qm_matmul((const double *)M1, (const double *)M1, M2, r);
            {
                double tr = 0.0;
                double cond_ratio;
                for (a = 0; a < r; a++) {
                    tr += M2[a * r + a];
                }
                cond_ratio = tr / (double)r;
                m2max = (m * m > 1e-4) ? m * m : 1e-4;
                if (!isfinite(cond_ratio) || cond_ratio > 25.0 / m2max) {
                    for (a = 0; a < r * r; a++) {
                        Binv[a] = Ginv[a] / m;
                    }
                }
            }
            qm_matmul((const double *)Binv, (const double *)Gbase, M1, r);
            qm_matmul((const double *)M1, (const double *)Binv, BG, r);
            for (j = 0; j < N; j++) {
                double acc = 0.0;
                double li;
                double hi = 25.0 / m2max;
                for (a = 0; a < r; a++) {
                    for (b = 0; b < r; b++) {
                        acc += Q[j * r + a] * BG[a * r + b] * Q[j * r + b];
                    }
                }
                lnum[j] = weighted ? acc * Wrow[j] : acc;
                li = (Hc[j] > 1e-12) ? lnum[j] / (Hc[j] > 1e-12 ? Hc[j] : 1e-12)
                                     : 1.0 / (m * m);
                if (li < 1.0) {
                    li = 1.0;
                }
                if (li > hi) {
                    li = hi;
                }
                linfl[j] = li;
                sortbuf[j] = linfl[j] * psi[j] * psi[j];
            }
            qm_sort(sortbuf, N);
            s2_local = K * K * qm_pairwise_sum(sortbuf, N) / df_full;
            if (!isfinite(s2_local) || s2_local < 0.0) {
                s2_local = s2_mod;
            }
            s2 = s2_mod > s2_local ? s2_mod : s2_local;
        }
    }

    /* ---- 4. outputs ---- */
    for (p = 0; p < P; p++) {
        double acc = 0.0;
        for (k = 0; k < r; k++) {
            acc += betaq[k] * back_proj[k * P + p];
        }
        beta_out_row[p] = acc;
    }
    *s2_raw_g = s2;
    *df_res_g = df_full;
    {
        int row_ok = isfinite(s2) && s2 >= 0.0;
        for (q = 0; q < Q_c; q++) {
            testable_row[q] =
                (est_mask[q] && row_ok && isfinite(vc[q]) && vc[q] > 0.0) ? 1 : 0;
        }
    }
}

/* Partial-row (NaN / zero-weight) gene kernel with per-gene canonicalization. */
static void qm_gene_partial(const double *Yrow, const double *Wrow, const double *X_in,
                            const double *C_use, int64_t N, int64_t P, int64_t Q_c,
                            int huber_adaptive, double ch_explicit, int64_t g,
                            int64_t slot, int64_t r_max, double *beta_out,
                            double *s2_raw, double *df_res_g, double *v_c_mat,
                            int8_t *testable_g, double *part_Cqo, int8_t *part_est,
                            double *part_bq, double *part_Ginv, int64_t *part_r,
                            int8_t *part_ok, QMGeneArena *ar) {
    int64_t i;
    int64_t j;
    int64_t k;
    int64_t a;
    int64_t b;
    int64_t q;
    int64_t p;
    int weighted = (Wrow != NULL);
    int64_t n_o = 0;
    int64_t r_o;
    double df_o;
    int any_est = 0;
    int64_t *obs_idx = qa_i(ar, (size_t)N);
    double *y_o = qa_d(ar, (size_t)N);
    double *w_o = qa_d(ar, (size_t)N);
    double *X_o = qa_d(ar, (size_t)(N * P));
    double *Q_o = qa_d(ar, (size_t)(N * r_max));
    double *C_qo = qa_d(ar, (size_t)(Q_c * r_max));
    double *bp_o = qa_d(ar, (size_t)(r_max * P));
    double *H_o = qa_d(ar, (size_t)N);
    double *vc_o = qa_d(ar, (size_t)Q_c);
    double *vc_row = qa_d(ar, (size_t)Q_c);
    double *bq_o = qa_d(ar, (size_t)r_max);
    double *bq_ols_o = qa_d(ar, (size_t)r_max);
    double *rhs_o = qa_d(ar, (size_t)r_max);
    double *tvec_o = qa_d(ar, (size_t)r_max);
    double *Ginv_o = qa_d(ar, (size_t)(r_max * r_max));
    double *Gm_o = qa_d(ar, (size_t)(r_max * r_max));
    double *Gbase_o = qa_d(ar, (size_t)(r_max * r_max));
    double *B_o = qa_d(ar, (size_t)(r_max * r_max));
    double *Binv_o = qa_d(ar, (size_t)(r_max * r_max));
    double *BG_o = qa_d(ar, (size_t)(r_max * r_max));
    double *M1_o = qa_d(ar, (size_t)(r_max * r_max));
    double *M2_o = qa_d(ar, (size_t)(r_max * r_max));
    double *lu_o = qa_d(ar, (size_t)(r_max * r_max));
    double *eigwork_o = qa_d(ar, (size_t)(r_max * r_max));
    double *evecs_o = qa_d(ar, (size_t)(r_max * r_max));
    double *minv_o = qa_d(ar, (size_t)(r_max * r_max));
    double *evals_o = qa_d(ar, (size_t)r_max);
    double *rhsl_o = qa_d(ar, (size_t)r_max);
    double *soll_o = qa_d(ar, (size_t)r_max);
    int64_t *piv_o = qa_i(ar, (size_t)r_max);
    double *res_o = qa_d(ar, (size_t)N);
    double *rw_o = qa_d(ar, (size_t)N);
    double *wh_o = qa_d(ar, (size_t)N);
    double *u_o = qa_d(ar, (size_t)N);
    double *ra_o = qa_d(ar, (size_t)N);
    double *pa_o = qa_d(ar, (size_t)N);
    double *psi_o = qa_d(ar, (size_t)N);
    double *psip_o = qa_d(ar, (size_t)N);
    double *linfl_o = qa_d(ar, (size_t)N);
    double *lnum_o = qa_d(ar, (size_t)N);
    double *h_o = qa_d(ar, (size_t)N);
    double *omh_o = qa_d(ar, (size_t)N);
    double *somh_o = qa_d(ar, (size_t)N);
    double *sw_o = qa_d(ar, (size_t)N);
    double *e2_o = qa_d(ar, (size_t)N);
    double *wt_o = qa_d(ar, (size_t)N);
    double *sortbuf_o = qa_d(ar, (size_t)N);
    double s2_o;
    double y_sc;
    double w_sc;
    int zero_fit;
    double ch_o;

    if (obs_idx == NULL || y_o == NULL || w_o == NULL || X_o == NULL || Q_o == NULL ||
        C_qo == NULL || bp_o == NULL || H_o == NULL || vc_o == NULL || vc_row == NULL ||
        bq_o == NULL || bq_ols_o == NULL || rhs_o == NULL || tvec_o == NULL ||
        Ginv_o == NULL || Gm_o == NULL || Gbase_o == NULL || B_o == NULL ||
        Binv_o == NULL || BG_o == NULL || M1_o == NULL || M2_o == NULL || lu_o == NULL ||
        eigwork_o == NULL || evecs_o == NULL || minv_o == NULL || evals_o == NULL ||
        rhsl_o == NULL || soll_o == NULL || piv_o == NULL || res_o == NULL ||
        rw_o == NULL || wh_o == NULL || u_o == NULL || ra_o == NULL || pa_o == NULL ||
        psi_o == NULL || psip_o == NULL || linfl_o == NULL || lnum_o == NULL ||
        h_o == NULL || omh_o == NULL || somh_o == NULL || sw_o == NULL || e2_o == NULL ||
        wt_o == NULL || sortbuf_o == NULL) {
        return;
    }
    ar->dused = 0; /* reset gene arena after carving (pointers stay valid) */
    ar->iused = 0;

    /* observed entries: finite Y and positive weight */
    for (j = 0; j < N; j++) {
        int obs = isfinite(Yrow[j]) && (!weighted || Wrow[j] > 0.0);
        if (obs) {
            obs_idx[n_o] = j;
            n_o++;
        }
    }
    if (n_o <= 1) {
        return;
    }
    for (i = 0; i < n_o; i++) {
        int64_t jj = obs_idx[i];
        y_o[i] = Yrow[jj];
        w_o[i] = weighted ? Wrow[jj] : 1.0;
        for (p = 0; p < P; p++) {
            X_o[i * P + p] = X_in[jj * P + p];
        }
    }
    r_o = qm_canonicalize((const double *)X_o, n_o, P, C_use, Q_c, r_max, Q_o, C_qo,
                          ar->est_buf, bp_o, H_o, vc_o, &ar->canon);
    if (r_o == 0) {
        return;
    }
    df_o = (double)(n_o - r_o);
    if (df_o < 1.0) {
        return;
    }
    for (q = 0; q < Q_c; q++) {
        if (ar->est_buf[q]) {
            any_est = 1;
        }
    }
    if (!any_est) {
        return;
    }

    /* initial WLS/OLS fit on observed entries */
    if (!weighted) {
        for (k = 0; k < r_o; k++) {
            double acc = 0.0;
            for (i = 0; i < n_o; i++) {
                acc += y_o[i] * Q_o[i * r_o + k];
            }
            bq_o[k] = acc;
        }
        for (a = 0; a < r_o * r_o; a++) {
            Ginv_o[a] = 0.0;
            Gbase_o[a] = 0.0;
        }
        for (a = 0; a < r_o; a++) {
            Ginv_o[a * r_o + a] = 1.0;
            Gbase_o[a * r_o + a] = 1.0;
        }
        for (i = 0; i < n_o; i++) {
            h_o[i] = H_o[i];
        }
        for (q = 0; q < Q_c; q++) {
            vc_row[q] = vc_o[q];
        }
    } else {
        for (a = 0; a < r_o; a++) {
            for (b = 0; b < r_o; b++) {
                double acc = 0.0;
                for (i = 0; i < n_o; i++) {
                    acc += w_o[i] * Q_o[i * r_o + a] * Q_o[i * r_o + b];
                }
                Gm_o[a * r_o + b] = acc;
            }
        }
        for (a = 0; a < r_o; a++) {
            for (b = a + 1; b < r_o; b++) {
                double v = 0.5 * (Gm_o[a * r_o + b] + Gm_o[b * r_o + a]);
                Gm_o[a * r_o + b] = v;
                Gm_o[b * r_o + a] = v;
                Gbase_o[a * r_o + b] = v;
                Gbase_o[b * r_o + a] = v;
            }
            Gbase_o[a * r_o + a] = Gm_o[a * r_o + a];
        }
        if (qm_lu_inv((const double *)Gbase_o, Ginv_o, lu_o, rhsl_o, soll_o, piv_o, r_o) != 0) {
            return; /* Python: except LinAlgError -> continue (skip gene) */
        }
        for (k = 0; k < r_o; k++) {
            double acc = 0.0;
            for (i = 0; i < n_o; i++) {
                acc += w_o[i] * y_o[i] * Q_o[i * r_o + k];
            }
            rhs_o[k] = acc;
        }
        for (a = 0; a < r_o; a++) {
            double acc = 0.0;
            for (b = 0; b < r_o; b++) {
                acc += Ginv_o[a * r_o + b] * rhs_o[b];
            }
            bq_o[a] = acc;
        }
        for (i = 0; i < n_o; i++) {
            double acc = 0.0;
            for (a = 0; a < r_o; a++) {
                for (b = 0; b < r_o; b++) {
                    acc += Q_o[i * r_o + a] * Ginv_o[a * r_o + b] * Q_o[i * r_o + b];
                }
            }
            h_o[i] = acc * w_o[i];
        }
        for (q = 0; q < Q_c; q++) {
            double acc = 0.0;
            for (a = 0; a < r_o; a++) {
                for (b = 0; b < r_o; b++) {
                    acc += C_qo[q * r_o + a] * Ginv_o[a * r_o + b] * C_qo[q * r_o + b];
                }
            }
            vc_row[q] = acc;
        }
    }

    /* residuals, s2, zero-fit snap */
    for (i = 0; i < n_o; i++) {
        double acc = 0.0;
        for (k = 0; k < r_o; k++) {
            acc += Q_o[i * r_o + k] * bq_o[k];
        }
        res_o[i] = y_o[i] - acc;
        sortbuf_o[i] = w_o[i] * res_o[i] * res_o[i];
    }
    qm_sort(sortbuf_o, n_o);
    s2_o = qm_pairwise_sum(sortbuf_o, n_o) / df_o;
    y_sc = 1.0;
    for (i = 0; i < n_o; i++) {
        double av = fabs(y_o[i]);
        if (av > y_sc) {
            y_sc = av;
        }
    }
    w_sc = qm_mean(w_o, n_o);
    if (w_sc < 1.0) {
        w_sc = 1.0;
    }
    zero_fit = s2_o <= (1e-12 * y_sc) * (1e-12 * y_sc) * w_sc;
    if (zero_fit) {
        s2_o = 0.0;
    }
    memcpy(bq_ols_o, bq_o, (size_t)r_o * sizeof(double));

    /* Huber Proposal 2 IRLS */
    if (huber_adaptive) {
        ch_o = (df_o <= 8.0)
                   ? 2.8
                   : (2.5 > sqrt(2.0 * log((double)(n_o > 2 ? n_o : 2)))
                          ? 2.5
                          : sqrt(2.0 * log((double)(n_o > 2 ? n_o : 2))));
    } else {
        ch_o = ch_explicit;
    }
    if (!zero_fit && isfinite(ch_o) && df_o >= 4.0) {
        double beta_h_o = qm_huber_beta_consistency(ch_o);
        double sig_o;
        int64_t n_d_o = (int64_t)floor(0.02 * (double)n_o);
        int64_t kk;
        int it;
        int clipped = 0;
        if (n_d_o < 1) {
            n_d_o = 1;
        }
        kk = n_o - n_d_o;
        if (kk < (r_o > 2 ? r_o : 2)) {
            kk = (r_o > 2 ? r_o : 2);
        }
        for (i = 0; i < n_o; i++) {
            omh_o[i] = 1.0 - h_o[i];
            if (omh_o[i] < 0.20) {
                omh_o[i] = 0.20;
            }
            somh_o[i] = sqrt(omh_o[i]);
            sw_o[i] = sqrt(w_o[i]);
            rw_o[i] = sw_o[i] * res_o[i];
            e2_o[i] = rw_o[i] * rw_o[i] / omh_o[i];
        }
        memcpy(sortbuf_o, e2_o, (size_t)n_o * sizeof(double));
        qm_sort(sortbuf_o, n_o);
        sig_o = sqrt(qm_mean(sortbuf_o, kk) > 1e-12 ? qm_mean(sortbuf_o, kk) : 1e-12);
        for (i = 0; i < n_o; i++) {
            wh_o[i] = 1.0;
        }
        for (it = 0; it < 10; it++) {
            int changed = 0;
            for (i = 0; i < n_o; i++) {
                double denom = sig_o * somh_o[i];
                if (denom < 1e-12) {
                    denom = 1e-12;
                }
                u_o[i] = fabs(rw_o[i]) / denom;
                wh_o[i] = (u_o[i] <= ch_o) ? 1.0 : ch_o / (u_o[i] > 1e-12 ? u_o[i] : 1e-12);
                if (wh_o[i] < 1.0 - 1e-12) {
                    changed = 1;
                }
            }
            if (!changed) {
                break;
            }
            for (i = 0; i < n_o; i++) {
                wt_o[i] = w_o[i] * wh_o[i];
            }
            for (a = 0; a < r_o; a++) {
                for (b = 0; b < r_o; b++) {
                    double acc = 0.0;
                    for (i = 0; i < n_o; i++) {
                        acc += wt_o[i] * Q_o[i * r_o + a] * Q_o[i * r_o + b];
                    }
                    Gm_o[a * r_o + b] = acc;
                }
            }
            for (a = 0; a < r_o; a++) {
                for (b = a + 1; b < r_o; b++) {
                    double v = 0.5 * (Gm_o[a * r_o + b] + Gm_o[b * r_o + a]);
                    Gm_o[a * r_o + b] = v;
                    Gm_o[b * r_o + a] = v;
                }
            }
            for (k = 0; k < r_o; k++) {
                double acc = 0.0;
                for (i = 0; i < n_o; i++) {
                    acc += wt_o[i] * y_o[i] * Q_o[i * r_o + k];
                }
                rhs_o[k] = acc;
            }
            memcpy(lu_o, Gm_o, (size_t)(r_o * r_o) * sizeof(double));
            if (qm_lu_factor(lu_o, piv_o, r_o) != 0) {
                break; /* Python: except LinAlgError -> break */
            }
            qm_lu_solve_factored((const double *)lu_o, (const int64_t *)piv_o, rhs_o,
                                 tvec_o, r_o);
            memcpy(bq_o, tvec_o, (size_t)r_o * sizeof(double));
            for (i = 0; i < n_o; i++) {
                double acc = 0.0;
                double aa;
                double clip;
                for (k = 0; k < r_o; k++) {
                    acc += Q_o[i * r_o + k] * bq_o[k];
                }
                res_o[i] = y_o[i] - acc;
                rw_o[i] = sw_o[i] * res_o[i];
                ra_o[i] = rw_o[i] / somh_o[i];
                aa = fabs(ra_o[i]);
                clip = ch_o * sig_o;
                pa_o[i] = qm_sign(ra_o[i]) * (aa < clip ? aa : clip);
                sortbuf_o[i] = pa_o[i] * pa_o[i];
            }
            qm_sort(sortbuf_o, n_o);
            sig_o = sqrt((qm_mean(sortbuf_o, n_o) / beta_h_o) > 1e-12
                             ? (qm_mean(sortbuf_o, n_o) / beta_h_o)
                             : 1e-12);
        }
        for (i = 0; i < n_o; i++) {
            double denom = sig_o * somh_o[i];
            if (denom < 1e-12) {
                denom = 1e-12;
            }
            u_o[i] = fabs(rw_o[i]) / denom;
            if (u_o[i] > ch_o) {
                clipped = 1;
            }
        }
        if (clipped) {
            double m_o;
            double K_o;
            double s2_mod_o;
            double s2_loc_o;
            double m2max;
            for (i = 0; i < n_o; i++) {
                double aa = fabs(rw_o[i]);
                double clip = ch_o * sig_o * somh_o[i];
                psi_o[i] = qm_sign(rw_o[i]) * (aa < clip ? aa : clip);
                psip_o[i] = (u_o[i] <= ch_o) ? 1.0 : 0.0;
            }
            m_o = qm_mean(psip_o, n_o);
            if (m_o < 0.35) {
                m_o = 0.35;
            }
            K_o = 1.0 + ((double)r_o / (double)n_o) * ((1.0 - m_o) / m_o);
            for (i = 0; i < n_o; i++) {
                sortbuf_o[i] = psi_o[i] * psi_o[i];
            }
            qm_sort(sortbuf_o, n_o);
            s2_mod_o = (K_o * K_o / (m_o * m_o)) * qm_pairwise_sum(sortbuf_o, n_o) / df_o;
            for (i = 0; i < n_o; i++) {
                wt_o[i] = w_o[i] * psip_o[i];
            }
            for (a = 0; a < r_o; a++) {
                for (b = 0; b < r_o; b++) {
                    double acc = 0.0;
                    for (i = 0; i < n_o; i++) {
                        acc += wt_o[i] * Q_o[i * r_o + a] * Q_o[i * r_o + b];
                    }
                    B_o[a * r_o + b] = acc;
                }
            }
            for (a = 0; a < r_o; a++) {
                for (b = a + 1; b < r_o; b++) {
                    double v = 0.5 * (B_o[a * r_o + b] + B_o[b * r_o + a]);
                    B_o[a * r_o + b] = v;
                    B_o[b * r_o + a] = v;
                }
            }
            for (a = 0; a < r_o * r_o; a++) {
                B_o[a] += 1e-6 * m_o * Gbase_o[a];
            }
            if (qm_lu_inv((const double *)B_o, Binv_o, lu_o, rhsl_o, soll_o, piv_o, r_o) != 0) {
                qm_sym_pinv((const double *)B_o, Binv_o, eigwork_o, evals_o, evecs_o,
                            minv_o, r_o);
            }
            qm_matmul((const double *)Gbase_o, (const double *)Binv_o, M1_o, r_o);
            qm_matmul((const double *)M1_o, (const double *)M1_o, M2_o, r_o);
            {
                double tr = 0.0;
                double cr_o;
                for (a = 0; a < r_o; a++) {
                    tr += M2_o[a * r_o + a];
                }
                cr_o = tr / (double)r_o;
                m2max = (m_o * m_o > 1e-4) ? m_o * m_o : 1e-4;
                if (!isfinite(cr_o) || cr_o > 25.0 / m2max) {
                    for (a = 0; a < r_o * r_o; a++) {
                        Binv_o[a] = Ginv_o[a] / m_o;
                    }
                }
            }
            qm_matmul((const double *)Binv_o, (const double *)Gbase_o, M1_o, r_o);
            qm_matmul((const double *)M1_o, (const double *)Binv_o, BG_o, r_o);
            for (i = 0; i < n_o; i++) {
                double acc = 0.0;
                double li;
                double hi = 25.0 / m2max;
                for (a = 0; a < r_o; a++) {
                    for (b = 0; b < r_o; b++) {
                        acc += Q_o[i * r_o + a] * BG_o[a * r_o + b] * Q_o[i * r_o + b];
                    }
                }
                lnum_o[i] = acc * w_o[i];
                li = (h_o[i] > 1e-12) ? lnum_o[i] / (h_o[i] > 1e-12 ? h_o[i] : 1e-12)
                                      : 1.0 / (m_o * m_o);
                if (li < 1.0) {
                    li = 1.0;
                }
                if (li > hi) {
                    li = hi;
                }
                linfl_o[i] = li;
                sortbuf_o[i] = linfl_o[i] * psi_o[i] * psi_o[i];
            }
            qm_sort(sortbuf_o, n_o);
            s2_loc_o = K_o * K_o * qm_pairwise_sum(sortbuf_o, n_o) / df_o;
            if (isfinite(s2_loc_o) && s2_loc_o >= 0.0) {
                s2_o = s2_mod_o > s2_loc_o ? s2_mod_o : s2_loc_o;
            } else {
                s2_o = s2_mod_o;
            }
        } else {
            memcpy(bq_o, bq_ols_o, (size_t)r_o * sizeof(double));
        }
    }

    /* outputs */
    for (p = 0; p < P; p++) {
        double acc = 0.0;
        for (k = 0; k < r_o; k++) {
            acc += bq_o[k] * bp_o[k * P + p];
        }
        beta_out[g * P + p] = acc;
    }
    if (part_ok != NULL) {
        part_ok[slot] = 1;
        part_r[slot] = r_o;
        for (q = 0; q < Q_c; q++) {
            part_est[slot * Q_c + q] = ar->est_buf[q];
            for (k = 0; k < r_o; k++) {
                part_Cqo[(slot * Q_c + q) * r_max + k] = C_qo[q * r_o + k];
            }
        }
        for (k = 0; k < r_o; k++) {
            part_bq[slot * r_max + k] = bq_o[k];
        }
        for (a = 0; a < r_o; a++) {
            for (b = 0; b < r_o; b++) {
                part_Ginv[(slot * r_max + a) * r_max + b] = Ginv_o[a * r_o + b];
            }
        }
    }
    s2_raw[g] = s2_o;
    df_res_g[g] = df_o;
    for (q = 0; q < Q_c; q++) {
        v_c_mat[g * Q_c + q] = ar->est_buf[q] ? vc_row[q] : NAN;
        testable_g[g * Q_c + q] =
            (ar->est_buf[q] && isfinite(s2_o) && s2_o >= 0.0 && isfinite(vc_row[q]) &&
             vc_row[q] > 0.0)
                ? 1
                : 0;
    }
}

int qm_continuous_wls_huber_batch_c(
    const double *Y, const double *W, const double *X_in, const double *C_use,
    const double *Q_des, const double *C_q, const int8_t *est_mask,
    const double *back_proj, const double *H_ols, const double *v_c_ols,
    int64_t G, int64_t N, int64_t P, int64_t r, int64_t Q_c, double df_full,
    int huber_adaptive, double ch_explicit,
    const int64_t *comp_idx, int64_t n_comp,
    const int64_t *part_idx, int64_t n_part, int64_t r_max,
    double *beta_out, double *beta_q_out, double *s2_raw, double *df_res_g,
    double *v_c_mat, int8_t *testable_g, double *G_inv_out,
    double *part_Cqo, int8_t *part_est, double *part_bq, double *part_Ginv,
    int64_t *part_r, int8_t *part_ok) {
    int64_t rmax = r_max > 0 ? r_max : (r > 0 ? r : 1);
    if (Y == NULL || X_in == NULL || C_use == NULL || G < 0 || N <= 0 || P <= 0 ||
        Q_c <= 0 || beta_out == NULL || s2_raw == NULL || df_res_g == NULL ||
        v_c_mat == NULL || testable_g == NULL) {
        return 1;
    }
    if (G == 0) {
        return 0;
    }
    if (n_part > 0 &&
        (part_Cqo == NULL || part_est == NULL || part_bq == NULL || part_Ginv == NULL ||
         part_r == NULL || part_ok == NULL)) {
        return 1;
    }
    {
        int alloc_err = 0;
#ifdef _OPENMP
#pragma omp parallel
        {
            QMGeneArena ar;
            int aok = qm_arena_init(&ar, N, P, r, Q_c, rmax);
            int64_t slot;
            if (aok != 0) {
#pragma omp atomic write
                alloc_err = 1;
            }
#pragma omp for schedule(dynamic, 32) nowait
            for (slot = 0; slot < n_comp; slot++) {
                int64_t g = comp_idx[slot];
                if (aok != 0) {
                    continue;
                }
                if (r > 0 && df_full >= 1.0 && Q_des != NULL) {
                    ar.dused = 0;
                    ar.iused = 0;
                    qm_gene_complete(Y + g * N, W != NULL ? W + g * N : NULL, Q_des, C_q,
                                     est_mask, back_proj, H_ols, v_c_ols, N, P, r, Q_c,
                                     df_full, huber_adaptive, ch_explicit, beta_out + g * P,
                                     beta_q_out + g * r, s2_raw + g, df_res_g + g,
                                     v_c_mat + g * Q_c, testable_g + g * Q_c,
                                     G_inv_out + g * r * r, &ar);
                }
            }
#pragma omp for schedule(dynamic, 32) nowait
            for (slot = 0; slot < n_part; slot++) {
                int64_t g = part_idx[slot];
                if (aok != 0) {
                    continue;
                }
                ar.dused = 0;
                ar.iused = 0;
                qm_gene_partial(Y + g * N, W != NULL ? W + g * N : NULL, X_in, C_use, N, P,
                                Q_c, huber_adaptive, ch_explicit, g, slot, rmax, beta_out,
                                s2_raw, df_res_g, v_c_mat, testable_g, part_Cqo, part_est,
                                part_bq, part_Ginv, part_r, part_ok, &ar);
            }
            qm_arena_free(&ar);
        }
#else
        {
            QMGeneArena ar;
            int64_t slot;
            if (qm_arena_init(&ar, N, P, r, Q_c, rmax) == 0) {
                for (slot = 0; slot < n_comp; slot++) {
                    int64_t g = comp_idx[slot];
                    if (r > 0 && df_full >= 1.0 && Q_des != NULL) {
                        ar.dused = 0;
                        ar.iused = 0;
                        qm_gene_complete(Y + g * N, W != NULL ? W + g * N : NULL, Q_des, C_q,
                                         est_mask, back_proj, H_ols, v_c_ols, N, P, r, Q_c,
                                         df_full, huber_adaptive, ch_explicit, beta_out + g * P,
                                         beta_q_out + g * r, s2_raw + g, df_res_g + g,
                                         v_c_mat + g * Q_c, testable_g + g * Q_c,
                                         G_inv_out + g * r * r, &ar);
                    }
                }
                for (slot = 0; slot < n_part; slot++) {
                    int64_t g = part_idx[slot];
                    ar.dused = 0;
                    ar.iused = 0;
                    qm_gene_partial(Y + g * N, W != NULL ? W + g * N : NULL, X_in, C_use, N, P,
                                    Q_c, huber_adaptive, ch_explicit, g, slot, rmax, beta_out,
                                    s2_raw, df_res_g, v_c_mat, testable_g, part_Cqo, part_est,
                                    part_bq, part_Ginv, part_r, part_ok, &ar);
                }
            } else {
                alloc_err = 1;
            }
            qm_arena_free(&ar);
        }
#endif
        return alloc_err != 0 ? 1 : 0;
    }
}

/* ===========================================================================
 * Section 9: Exact per-feature weighted omnibus F (complete rows).
 * ========================================================================= */

int qm_continuous_omnibus_f_c(const double *beta_q, const double *G_inv,
                              const int64_t *comp_idx, int64_t n_comp,
                              const double *U_C, int64_t q_eff, int64_t r,
                              const double *s2_post, const double *df_post,
                              double *out_f) {
    if (beta_q == NULL || G_inv == NULL || comp_idx == NULL || U_C == NULL ||
        s2_post == NULL || df_post == NULL || out_f == NULL || q_eff <= 0 || r <= 0 ||
        n_comp < 0) {
        return 1;
    }
    if (n_comp == 0) {
        return 0;
    }
#ifdef _OPENMP
#pragma omp parallel
    {
        double *gam = (double *)malloc((size_t)q_eff * sizeof(double));
        double *cov = (double *)malloc((size_t)(q_eff * q_eff) * sizeof(double));
        double *xv = (double *)malloc((size_t)q_eff * sizeof(double));
        double *lu = (double *)malloc((size_t)(q_eff * q_eff) * sizeof(double));
        double *rhs = (double *)malloc((size_t)q_eff * sizeof(double));
        double *sol = (double *)malloc((size_t)q_eff * sizeof(double));
        double *eigwork = (double *)malloc((size_t)(q_eff * q_eff) * sizeof(double));
        double *evecs = (double *)malloc((size_t)(q_eff * q_eff) * sizeof(double));
        double *minv = (double *)malloc((size_t)(q_eff * q_eff) * sizeof(double));
        double *evals = (double *)malloc((size_t)q_eff * sizeof(double));
        int64_t *piv = (int64_t *)malloc((size_t)q_eff * sizeof(int64_t));
        int sok = gam && cov && xv && lu && rhs && sol && eigwork && evecs && minv &&
                  evals && piv;
#pragma omp for schedule(static) nowait
        for (int64_t slot = 0; slot < n_comp; slot++) {
            int64_t g = comp_idx[slot];
            int64_t k;
            int64_t l;
            int64_t a;
            int64_t b;
            int ok = 1;
            if (!sok) {
                out_f[slot] = NAN;
                continue;
            }
            for (k = 0; k < q_eff; k++) {
                double acc = 0.0;
                for (a = 0; a < r; a++) {
                    acc += U_C[k * r + a] * beta_q[g * r + a];
                }
                gam[k] = acc;
                if (!isfinite(acc)) {
                    ok = 0;
                }
            }
            if (!isfinite(s2_post[g]) || !(s2_post[g] > 0.0) || !isfinite(df_post[g]) ||
                !(df_post[g] > 0.0)) {
                ok = 0;
            }
            if (!ok) {
                out_f[slot] = NAN;
                continue;
            }
            for (k = 0; k < q_eff; k++) {
                for (l = 0; l < q_eff; l++) {
                    double acc = 0.0;
                    for (a = 0; a < r; a++) {
                        for (b = 0; b < r; b++) {
                            acc += U_C[k * r + a] * G_inv[(g * r + a) * r + b] *
                                   U_C[l * r + b];
                        }
                    }
                    cov[k * q_eff + l] = acc;
                }
            }
            for (k = 0; k < q_eff; k++) {
                for (l = k + 1; l < q_eff; l++) {
                    double v = 0.5 * (cov[k * q_eff + l] + cov[l * q_eff + k]);
                    cov[k * q_eff + l] = v;
                    cov[l * q_eff + k] = v;
                }
            }
            if (q_eff == 1) {
                double denom = s2_post[g] * cov[0];
                out_f[slot] = denom > 0.0 ? (gam[0] * gam[0]) / denom : NAN;
            } else {
                double quad = 0.0;
                memcpy(lu, cov, (size_t)(q_eff * q_eff) * sizeof(double));
                if (qm_lu_factor(lu, piv, q_eff) == 0) {
                    qm_lu_solve_factored((const double *)lu, (const int64_t *)piv, gam, xv,
                                         q_eff);
                } else {
                    qm_sym_pinv((const double *)cov, minv, eigwork, evals, evecs, lu,
                                q_eff);
                    for (k = 0; k < q_eff; k++) {
                        double acc = 0.0;
                        for (l = 0; l < q_eff; l++) {
                            acc += minv[k * q_eff + l] * gam[l];
                        }
                        xv[k] = acc;
                    }
                }
                for (k = 0; k < q_eff; k++) {
                    quad += gam[k] * xv[k];
                }
                {
                    double f = quad / ((double)q_eff * s2_post[g]);
                    out_f[slot] = f > 0.0 ? f : 0.0;
                }
            }
        }
        free(gam);
        free(cov);
        free(xv);
        free(lu);
        free(rhs);
        free(sol);
        free(eigwork);
        free(evecs);
        free(minv);
        free(evals);
        free(piv);
    }
#else
    {
        int64_t slot;
        double *gam = (double *)malloc((size_t)q_eff * sizeof(double));
        double *cov = (double *)malloc((size_t)(q_eff * q_eff) * sizeof(double));
        double *xv = (double *)malloc((size_t)q_eff * sizeof(double));
        double *lu = (double *)malloc((size_t)(q_eff * q_eff) * sizeof(double));
        double *eigwork = (double *)malloc((size_t)(q_eff * q_eff) * sizeof(double));
        double *evecs = (double *)malloc((size_t)(q_eff * q_eff) * sizeof(double));
        double *minv = (double *)malloc((size_t)(q_eff * q_eff) * sizeof(double));
        double *evals = (double *)malloc((size_t)q_eff * sizeof(double));
        int64_t *piv = (int64_t *)malloc((size_t)q_eff * sizeof(int64_t));
        if (gam && cov && xv && lu && eigwork && evecs && minv && evals && piv) {
            for (slot = 0; slot < n_comp; slot++) {
                int64_t g = comp_idx[slot];
                int64_t k;
                int64_t l;
                int64_t a;
                int64_t b;
                int ok = 1;
                for (k = 0; k < q_eff; k++) {
                    double acc = 0.0;
                    for (a = 0; a < r; a++) {
                        acc += U_C[k * r + a] * beta_q[g * r + a];
                    }
                    gam[k] = acc;
                    if (!isfinite(acc)) {
                        ok = 0;
                    }
                }
                if (!isfinite(s2_post[g]) || !(s2_post[g] > 0.0) ||
                    !isfinite(df_post[g]) || !(df_post[g] > 0.0)) {
                    ok = 0;
                }
                if (!ok) {
                    out_f[slot] = NAN;
                    continue;
                }
                for (k = 0; k < q_eff; k++) {
                    for (l = 0; l < q_eff; l++) {
                        double acc = 0.0;
                        for (a = 0; a < r; a++) {
                            for (b = 0; b < r; b++) {
                                acc += U_C[k * r + a] * G_inv[(g * r + a) * r + b] *
                                       U_C[l * r + b];
                            }
                        }
                        cov[k * q_eff + l] = acc;
                    }
                }
                for (k = 0; k < q_eff; k++) {
                    for (l = k + 1; l < q_eff; l++) {
                        double v = 0.5 * (cov[k * q_eff + l] + cov[l * q_eff + k]);
                        cov[k * q_eff + l] = v;
                        cov[l * q_eff + k] = v;
                    }
                }
                if (q_eff == 1) {
                    double denom = s2_post[g] * cov[0];
                    out_f[slot] = denom > 0.0 ? (gam[0] * gam[0]) / denom : NAN;
                } else {
                    double quad = 0.0;
                    memcpy(lu, cov, (size_t)(q_eff * q_eff) * sizeof(double));
                    if (qm_lu_factor(lu, piv, q_eff) == 0) {
                        qm_lu_solve_factored((const double *)lu, (const int64_t *)piv, gam,
                                             xv, q_eff);
                    } else {
                        qm_sym_pinv((const double *)cov, minv, eigwork, evals, evecs, lu,
                                    q_eff);
                        for (k = 0; k < q_eff; k++) {
                            double acc = 0.0;
                            for (l = 0; l < q_eff; l++) {
                                acc += minv[k * q_eff + l] * gam[l];
                            }
                            xv[k] = acc;
                        }
                    }
                    for (k = 0; k < q_eff; k++) {
                        quad += gam[k] * xv[k];
                    }
                    {
                        double f = quad / ((double)q_eff * s2_post[g]);
                        out_f[slot] = f > 0.0 ? f : 0.0;
                    }
                }
            }
        }
        free(gam);
        free(cov);
        free(xv);
        free(lu);
        free(eigwork);
        free(evecs);
        free(minv);
        free(evals);
        free(piv);
    }
#endif
    return 0;
}

/* ===========================================================================
 * Section 10: Clustered path — weighted-mean shift-invariant centering +
 * leverage-studentized weighted Huber Proposal 2 IRLS (Carbon Bug #1 fix),
 * producing W_tot_eff = w_o * wh_o and the centered matrix Y_c for the
 * exact Bell-McCaffrey CR2 evaluation.
 * ========================================================================= */

int qm_continuous_cr2_huber_batch_c(const double *Y_cr2, const double *weights,
                                     const double *X_in,
                                     const double *beta_intercept_vec,
                                     int64_t G, int64_t N, int64_t P,
                                     double ch_w,
                                     double *Y_w_centered, double *W_tot_eff,
                                     double *y_shift_w) {
    int64_t g;
    int64_t j;
    int64_t r_max;
    int do_huber;
    double beta_h_w;

    if (Y_cr2 == NULL || weights == NULL || X_in == NULL || Y_w_centered == NULL ||
        W_tot_eff == NULL || y_shift_w == NULL || G < 0 || N <= 0 || P <= 0) {
        return 1;
    }
    if (G == 0) {
        return 0;
    }
    r_max = N < P ? N : P;
    if (r_max < 1) {
        r_max = 1;
    }
    do_huber = isfinite(ch_w);
    beta_h_w = do_huber ? qm_huber_beta_consistency(ch_w) : 1.0;

    /* initialize outputs exactly like the Python reference */
    for (g = 0; g < G * N; g++) {
        Y_w_centered[g] = Y_cr2[g];
    }
    for (g = 0; g < G; g++) {
        for (j = 0; j < N; j++) {
            double yv = Y_cr2[g * N + j];
            W_tot_eff[g * N + j] = isfinite(yv) ? (weights[g * N + j] > 0.0
                                                       ? weights[g * N + j]
                                                       : 0.0)
                                                : 0.0;
        }
        y_shift_w[g] = 0.0;
    }

    {
        int alloc_err = 0;
#ifdef _OPENMP
#pragma omp parallel private(j)
        {
            QMGeneArena ar;
            int aok = qm_arena_init(&ar, N, P, r_max, 0, r_max);
            if (aok != 0) {
#pragma omp atomic write
                alloc_err = 1;
            }
#pragma omp for schedule(dynamic, 32) nowait
            for (g = 0; g < G; g++) {
                int64_t i;
                int64_t k;
                int64_t a;
                int64_t b;
                int64_t n_o = 0;
                int64_t r_o;
                double df_o;
                int64_t *obs_idx;
                double *w_o;
                double *y_o;
                double *X_o;
                double *Q_o;
                double *bp_dummy;
                double *H_dummy;
                double *bq_o;
                double *rhs_o;
                double *tvec_o;
                double *Ginv_o;
                double *Gm_o;
                double *lu_o;
                double *eigwork_o;
                double *evecs_o;
                double *minv_o;
                double *evals_o;
                double *rhsl_o;
                double *soll_o;
                int64_t *piv_o;
                double *h_o;
                double *omh_o;
                double *somh_o;
                double *sw_o;
                double *res_o;
                double *rw_o;
                double *wh_o;
                double *u_o;
                double *wt_o;
                double *ra_o;
                double *pa_o;
                double *e2_o;
                double *sortbuf_o;
                if (aok != 0) {
                    continue;
                }
                ar.dused = 0;
                ar.iused = 0;
                obs_idx = qa_i(&ar, (size_t)N);
                w_o = qa_d(&ar, (size_t)N);
                y_o = qa_d(&ar, (size_t)N);
                X_o = qa_d(&ar, (size_t)(N * P));
                Q_o = qa_d(&ar, (size_t)(N * r_max));
                bp_dummy = qa_d(&ar, (size_t)(r_max * P));
                H_dummy = qa_d(&ar, (size_t)N);
                bq_o = qa_d(&ar, (size_t)r_max);
                rhs_o = qa_d(&ar, (size_t)r_max);
                tvec_o = qa_d(&ar, (size_t)r_max);
                Ginv_o = qa_d(&ar, (size_t)(r_max * r_max));
                Gm_o = qa_d(&ar, (size_t)(r_max * r_max));
                lu_o = qa_d(&ar, (size_t)(r_max * r_max));
                eigwork_o = qa_d(&ar, (size_t)(r_max * r_max));
                evecs_o = qa_d(&ar, (size_t)(r_max * r_max));
                minv_o = qa_d(&ar, (size_t)(r_max * r_max));
                evals_o = qa_d(&ar, (size_t)r_max);
                rhsl_o = qa_d(&ar, (size_t)r_max);
                soll_o = qa_d(&ar, (size_t)r_max);
                piv_o = qa_i(&ar, (size_t)r_max);
                h_o = qa_d(&ar, (size_t)N);
                omh_o = qa_d(&ar, (size_t)N);
                somh_o = qa_d(&ar, (size_t)N);
                sw_o = qa_d(&ar, (size_t)N);
                res_o = qa_d(&ar, (size_t)N);
                rw_o = qa_d(&ar, (size_t)N);
                wh_o = qa_d(&ar, (size_t)N);
                u_o = qa_d(&ar, (size_t)N);
                wt_o = qa_d(&ar, (size_t)N);
                ra_o = qa_d(&ar, (size_t)N);
                pa_o = qa_d(&ar, (size_t)N);
                e2_o = qa_d(&ar, (size_t)N);
                sortbuf_o = qa_d(&ar, (size_t)N);
                if (obs_idx == NULL || w_o == NULL || y_o == NULL || X_o == NULL ||
                    Q_o == NULL || bp_dummy == NULL || H_dummy == NULL || bq_o == NULL ||
                    rhs_o == NULL || tvec_o == NULL || Ginv_o == NULL || Gm_o == NULL ||
                    lu_o == NULL || eigwork_o == NULL || evecs_o == NULL ||
                    minv_o == NULL || evals_o == NULL || rhsl_o == NULL ||
                    soll_o == NULL || piv_o == NULL || h_o == NULL || omh_o == NULL ||
                    somh_o == NULL || sw_o == NULL || res_o == NULL || rw_o == NULL ||
                    wh_o == NULL || u_o == NULL || wt_o == NULL || ra_o == NULL ||
                    pa_o == NULL || e2_o == NULL || sortbuf_o == NULL) {
#pragma omp atomic write
                    alloc_err = 1;
                    continue;
                }
                for (j = 0; j < N; j++) {
                    int obs = isfinite(Y_cr2[g * N + j]) && weights[g * N + j] > 0.0;
                    if (obs) {
                        obs_idx[n_o] = j;
                        n_o++;
                    }
                }
                if (n_o <= 1) {
                    continue;
                }
                for (i = 0; i < n_o; i++) {
                    int64_t jj = obs_idx[i];
                    w_o[i] = weights[g * N + jj];
                    y_o[i] = Y_cr2[g * N + jj];
                }
                /* weighted-mean shift-invariant centering (1_N in col(X)) */
                if (beta_intercept_vec != NULL) {
                    double num;
                    double den;
                    double ybar_w;
                    for (i = 0; i < n_o; i++) {
                        sortbuf_o[i] = w_o[i] * y_o[i];
                    }
                    qm_sort(sortbuf_o, n_o);
                    num = qm_pairwise_sum(sortbuf_o, n_o);
                    for (i = 0; i < n_o; i++) {
                        sortbuf_o[i] = w_o[i];
                    }
                    qm_sort(sortbuf_o, n_o);
                    den = qm_pairwise_sum(sortbuf_o, n_o);
                    ybar_w = num / den;
                    y_shift_w[g] = ybar_w;
                    for (i = 0; i < n_o; i++) {
                        y_o[i] -= ybar_w;
                        Y_w_centered[g * N + obs_idx[i]] = y_o[i];
                    }
                }
                if (!do_huber) {
                    continue;
                }
                for (i = 0; i < n_o; i++) {
                    int64_t jj = obs_idx[i];
                    int64_t p;
                    for (p = 0; p < P; p++) {
                        X_o[i * P + p] = X_in[jj * P + p];
                    }
                }
                r_o = qm_canonicalize((const double *)X_o, n_o, P, NULL, 0, r_max, Q_o,
                                      NULL, NULL, bp_dummy, H_dummy, NULL, &ar.canon);
                df_o = (double)(n_o - r_o);
                if (r_o <= 0 || df_o < 4.0) {
                    continue;
                }
                /* initial weighted WLS fit in the Q_o basis */
                for (a = 0; a < r_o; a++) {
                    for (b = 0; b < r_o; b++) {
                        double acc = 0.0;
                        for (i = 0; i < n_o; i++) {
                            acc += w_o[i] * Q_o[i * r_o + a] * Q_o[i * r_o + b];
                        }
                        Gm_o[a * r_o + b] = acc;
                    }
                }
                for (a = 0; a < r_o; a++) {
                    for (b = a + 1; b < r_o; b++) {
                        double v = 0.5 * (Gm_o[a * r_o + b] + Gm_o[b * r_o + a]);
                        Gm_o[a * r_o + b] = v;
                        Gm_o[b * r_o + a] = v;
                    }
                }
                if (qm_lu_inv((const double *)Gm_o, Ginv_o, lu_o, rhsl_o, soll_o, piv_o,
                              r_o) != 0) {
                    qm_sym_pinv((const double *)Gm_o, Ginv_o, eigwork_o, evals_o, evecs_o,
                                minv_o, r_o);
                }
                for (k = 0; k < r_o; k++) {
                    double acc = 0.0;
                    for (i = 0; i < n_o; i++) {
                        acc += w_o[i] * y_o[i] * Q_o[i * r_o + k];
                    }
                    rhs_o[k] = acc;
                }
                for (a = 0; a < r_o; a++) {
                    double acc = 0.0;
                    for (b = 0; b < r_o; b++) {
                        acc += Ginv_o[a * r_o + b] * rhs_o[b];
                    }
                    bq_o[a] = acc;
                }
                for (i = 0; i < n_o; i++) {
                    double acc = 0.0;
                    double hv;
                    for (a = 0; a < r_o; a++) {
                        for (b = 0; b < r_o; b++) {
                            acc += Q_o[i * r_o + a] * Ginv_o[a * r_o + b] *
                                   Q_o[i * r_o + b];
                        }
                    }
                    hv = acc * w_o[i];
                    if (hv < 0.0) {
                        hv = 0.0;
                    }
                    if (hv > 1.0) {
                        hv = 1.0;
                    }
                    h_o[i] = hv;
                    omh_o[i] = 1.0 - hv;
                    if (omh_o[i] < 0.20) {
                        omh_o[i] = 0.20;
                    }
                    somh_o[i] = sqrt(omh_o[i]);
                    sw_o[i] = sqrt(w_o[i]);
                    {
                        double fit = 0.0;
                        for (k = 0; k < r_o; k++) {
                            fit += Q_o[i * r_o + k] * bq_o[k];
                        }
                        res_o[i] = y_o[i] - fit;
                    }
                    rw_o[i] = sw_o[i] * res_o[i];
                    e2_o[i] = rw_o[i] * rw_o[i] / omh_o[i];
                    wh_o[i] = 1.0;
                }
                {
                    double sig_o;
                    int64_t n_d_o = (int64_t)floor(0.02 * (double)n_o);
                    int64_t kk;
                    int it;
                    if (n_d_o < 1) {
                        n_d_o = 1;
                    }
                    kk = n_o - n_d_o;
                    if (kk < (r_o > 2 ? r_o : 2)) {
                        kk = (r_o > 2 ? r_o : 2);
                    }
                    memcpy(sortbuf_o, e2_o, (size_t)n_o * sizeof(double));
                    qm_sort(sortbuf_o, n_o);
                    sig_o = sqrt(qm_mean(sortbuf_o, kk) > 1e-12
                                     ? qm_mean(sortbuf_o, kk)
                                     : 1e-12);
                    for (it = 0; it < 10; it++) {
                        int changed = 0;
                        for (i = 0; i < n_o; i++) {
                            double denom = sig_o * somh_o[i];
                            if (denom < 1e-12) {
                                denom = 1e-12;
                            }
                            u_o[i] = fabs(rw_o[i]) / denom;
                            wh_o[i] = (u_o[i] <= ch_w)
                                          ? 1.0
                                          : ch_w / (u_o[i] > 1e-12 ? u_o[i] : 1e-12);
                            if (wh_o[i] < 1.0 - 1e-12) {
                                changed = 1;
                            }
                        }
                        if (!changed) {
                            break;
                        }
                        for (i = 0; i < n_o; i++) {
                            wt_o[i] = w_o[i] * wh_o[i];
                        }
                        for (a = 0; a < r_o; a++) {
                            for (b = 0; b < r_o; b++) {
                                double acc = 0.0;
                                for (i = 0; i < n_o; i++) {
                                    acc += wt_o[i] * Q_o[i * r_o + a] * Q_o[i * r_o + b];
                                }
                                Gm_o[a * r_o + b] = acc;
                            }
                        }
                        for (a = 0; a < r_o; a++) {
                            for (b = a + 1; b < r_o; b++) {
                                double v = 0.5 * (Gm_o[a * r_o + b] + Gm_o[b * r_o + a]);
                                Gm_o[a * r_o + b] = v;
                                Gm_o[b * r_o + a] = v;
                            }
                        }
                        for (k = 0; k < r_o; k++) {
                            double acc = 0.0;
                            for (i = 0; i < n_o; i++) {
                                acc += wt_o[i] * y_o[i] * Q_o[i * r_o + k];
                            }
                            rhs_o[k] = acc;
                        }
                        memcpy(lu_o, Gm_o, (size_t)(r_o * r_o) * sizeof(double));
                        if (qm_lu_factor(lu_o, piv_o, r_o) != 0) {
                            break; /* Python: except LinAlgError -> break */
                        }
                        qm_lu_solve_factored((const double *)lu_o, (const int64_t *)piv_o,
                                             rhs_o, tvec_o, r_o);
                        memcpy(bq_o, tvec_o, (size_t)r_o * sizeof(double));
                        for (i = 0; i < n_o; i++) {
                            double fit = 0.0;
                            double aa;
                            double clip;
                            for (k = 0; k < r_o; k++) {
                                fit += Q_o[i * r_o + k] * bq_o[k];
                            }
                            res_o[i] = y_o[i] - fit;
                            rw_o[i] = sw_o[i] * res_o[i];
                            ra_o[i] = rw_o[i] / somh_o[i];
                            aa = fabs(ra_o[i]);
                            clip = ch_w * sig_o;
                            pa_o[i] = qm_sign(ra_o[i]) * (aa < clip ? aa : clip);
                            sortbuf_o[i] = pa_o[i] * pa_o[i];
                        }
                        qm_sort(sortbuf_o, n_o);
                        sig_o = sqrt((qm_mean(sortbuf_o, n_o) / beta_h_w) > 1e-12
                                         ? (qm_mean(sortbuf_o, n_o) / beta_h_w)
                                         : 1e-12);
                    }
                }
                for (i = 0; i < n_o; i++) {
                    W_tot_eff[g * N + obs_idx[i]] = w_o[i] * wh_o[i];
                }
            }
            qm_arena_free(&ar);
        }
#else
        {
            QMGeneArena ar;
            if (qm_arena_init(&ar, N, P, r_max, 0, r_max) == 0) {
                for (g = 0; g < G; g++) {
                    int64_t i;
                    int64_t k;
                    int64_t a;
                    int64_t b;
                    int64_t n_o = 0;
                    int64_t r_o;
                    double df_o;
                    int64_t *obs_idx;
                    double *w_o;
                    double *y_o;
                    double *X_o;
                    double *Q_o;
                    double *bp_dummy;
                    double *H_dummy;
                    double *bq_o;
                    double *rhs_o;
                    double *tvec_o;
                    double *Ginv_o;
                    double *Gm_o;
                    double *lu_o;
                    double *eigwork_o;
                    double *evecs_o;
                    double *minv_o;
                    double *evals_o;
                    double *rhsl_o;
                    double *soll_o;
                    int64_t *piv_o;
                    double *h_o;
                    double *omh_o;
                    double *somh_o;
                    double *sw_o;
                    double *res_o;
                    double *rw_o;
                    double *wh_o;
                    double *u_o;
                    double *wt_o;
                    double *ra_o;
                    double *pa_o;
                    double *e2_o;
                    double *sortbuf_o;
                    ar.dused = 0;
                    ar.iused = 0;
                    obs_idx = qa_i(&ar, (size_t)N);
                    w_o = qa_d(&ar, (size_t)N);
                    y_o = qa_d(&ar, (size_t)N);
                    X_o = qa_d(&ar, (size_t)(N * P));
                    Q_o = qa_d(&ar, (size_t)(N * r_max));
                    bp_dummy = qa_d(&ar, (size_t)(r_max * P));
                    H_dummy = qa_d(&ar, (size_t)N);
                    bq_o = qa_d(&ar, (size_t)r_max);
                    rhs_o = qa_d(&ar, (size_t)r_max);
                    tvec_o = qa_d(&ar, (size_t)r_max);
                    Ginv_o = qa_d(&ar, (size_t)(r_max * r_max));
                    Gm_o = qa_d(&ar, (size_t)(r_max * r_max));
                    lu_o = qa_d(&ar, (size_t)(r_max * r_max));
                    eigwork_o = qa_d(&ar, (size_t)(r_max * r_max));
                    evecs_o = qa_d(&ar, (size_t)(r_max * r_max));
                    minv_o = qa_d(&ar, (size_t)(r_max * r_max));
                    evals_o = qa_d(&ar, (size_t)r_max);
                    rhsl_o = qa_d(&ar, (size_t)r_max);
                    soll_o = qa_d(&ar, (size_t)r_max);
                    piv_o = qa_i(&ar, (size_t)r_max);
                    h_o = qa_d(&ar, (size_t)N);
                    omh_o = qa_d(&ar, (size_t)N);
                    somh_o = qa_d(&ar, (size_t)N);
                    sw_o = qa_d(&ar, (size_t)N);
                    res_o = qa_d(&ar, (size_t)N);
                    rw_o = qa_d(&ar, (size_t)N);
                    wh_o = qa_d(&ar, (size_t)N);
                    u_o = qa_d(&ar, (size_t)N);
                    wt_o = qa_d(&ar, (size_t)N);
                    ra_o = qa_d(&ar, (size_t)N);
                    pa_o = qa_d(&ar, (size_t)N);
                    e2_o = qa_d(&ar, (size_t)N);
                    sortbuf_o = qa_d(&ar, (size_t)N);
                    if (obs_idx == NULL || w_o == NULL || y_o == NULL || X_o == NULL ||
                        Q_o == NULL || bp_dummy == NULL || H_dummy == NULL || bq_o == NULL ||
                        rhs_o == NULL || tvec_o == NULL || Ginv_o == NULL || Gm_o == NULL ||
                        lu_o == NULL || eigwork_o == NULL || evecs_o == NULL ||
                        minv_o == NULL || evals_o == NULL || rhsl_o == NULL ||
                        soll_o == NULL || piv_o == NULL || h_o == NULL || omh_o == NULL ||
                        somh_o == NULL || sw_o == NULL || res_o == NULL || rw_o == NULL ||
                        wh_o == NULL || u_o == NULL || wt_o == NULL || ra_o == NULL ||
                        pa_o == NULL || e2_o == NULL || sortbuf_o == NULL) {
                        alloc_err = 1;
                        break;
                    }
                for (j = 0; j < N; j++) {
                    int obs = isfinite(Y_cr2[g * N + j]) && weights[g * N + j] > 0.0;
                    if (obs) {
                        obs_idx[n_o] = j;
                        n_o++;
                    }
                }
                if (n_o <= 1) {
                    continue;
                }
                for (i = 0; i < n_o; i++) {
                    int64_t jj = obs_idx[i];
                    w_o[i] = weights[g * N + jj];
                    y_o[i] = Y_cr2[g * N + jj];
                }
                if (beta_intercept_vec != NULL) {
                    double num;
                    double den;
                    double ybar_w;
                    for (i = 0; i < n_o; i++) {
                        sortbuf_o[i] = w_o[i] * y_o[i];
                    }
                    qm_sort(sortbuf_o, n_o);
                    num = qm_pairwise_sum(sortbuf_o, n_o);
                    for (i = 0; i < n_o; i++) {
                        sortbuf_o[i] = w_o[i];
                    }
                    qm_sort(sortbuf_o, n_o);
                    den = qm_pairwise_sum(sortbuf_o, n_o);
                    ybar_w = num / den;
                    y_shift_w[g] = ybar_w;
                    for (i = 0; i < n_o; i++) {
                        y_o[i] -= ybar_w;
                        Y_w_centered[g * N + obs_idx[i]] = y_o[i];
                    }
                }
                if (!do_huber) {
                    continue;
                }
                for (i = 0; i < n_o; i++) {
                    int64_t jj = obs_idx[i];
                    int64_t p;
                    for (p = 0; p < P; p++) {
                        X_o[i * P + p] = X_in[jj * P + p];
                    }
                }
                r_o = qm_canonicalize((const double *)X_o, n_o, P, NULL, 0, r_max, Q_o,
                                      NULL, NULL, bp_dummy, H_dummy, NULL, &ar.canon);
                df_o = (double)(n_o - r_o);
                if (r_o <= 0 || df_o < 4.0) {
                    continue;
                }
                for (a = 0; a < r_o; a++) {
                    for (b = 0; b < r_o; b++) {
                        double acc = 0.0;
                        for (i = 0; i < n_o; i++) {
                            acc += w_o[i] * Q_o[i * r_o + a] * Q_o[i * r_o + b];
                        }
                        Gm_o[a * r_o + b] = acc;
                    }
                }
                for (a = 0; a < r_o; a++) {
                    for (b = a + 1; b < r_o; b++) {
                        double v = 0.5 * (Gm_o[a * r_o + b] + Gm_o[b * r_o + a]);
                        Gm_o[a * r_o + b] = v;
                        Gm_o[b * r_o + a] = v;
                    }
                }
                if (qm_lu_inv((const double *)Gm_o, Ginv_o, lu_o, rhsl_o, soll_o, piv_o,
                              r_o) != 0) {
                    qm_sym_pinv((const double *)Gm_o, Ginv_o, eigwork_o, evals_o, evecs_o,
                                minv_o, r_o);
                }
                for (k = 0; k < r_o; k++) {
                    double acc = 0.0;
                    for (i = 0; i < n_o; i++) {
                        acc += w_o[i] * y_o[i] * Q_o[i * r_o + k];
                    }
                    rhs_o[k] = acc;
                }
                for (a = 0; a < r_o; a++) {
                    double acc = 0.0;
                    for (b = 0; b < r_o; b++) {
                        acc += Ginv_o[a * r_o + b] * rhs_o[b];
                    }
                    bq_o[a] = acc;
                }
                for (i = 0; i < n_o; i++) {
                    double acc = 0.0;
                    double hv;
                    for (a = 0; a < r_o; a++) {
                        for (b = 0; b < r_o; b++) {
                            acc += Q_o[i * r_o + a] * Ginv_o[a * r_o + b] *
                                   Q_o[i * r_o + b];
                        }
                    }
                    hv = acc * w_o[i];
                    if (hv < 0.0) {
                        hv = 0.0;
                    }
                    if (hv > 1.0) {
                        hv = 1.0;
                    }
                    h_o[i] = hv;
                    omh_o[i] = 1.0 - hv;
                    if (omh_o[i] < 0.20) {
                        omh_o[i] = 0.20;
                    }
                    somh_o[i] = sqrt(omh_o[i]);
                    sw_o[i] = sqrt(w_o[i]);
                    {
                        double fit = 0.0;
                        for (k = 0; k < r_o; k++) {
                            fit += Q_o[i * r_o + k] * bq_o[k];
                        }
                        res_o[i] = y_o[i] - fit;
                    }
                    rw_o[i] = sw_o[i] * res_o[i];
                    e2_o[i] = rw_o[i] * rw_o[i] / omh_o[i];
                    wh_o[i] = 1.0;
                }
                {
                    double sig_o;
                    int64_t n_d_o = (int64_t)floor(0.02 * (double)n_o);
                    int64_t kk;
                    int it;
                    if (n_d_o < 1) {
                        n_d_o = 1;
                    }
                    kk = n_o - n_d_o;
                    if (kk < (r_o > 2 ? r_o : 2)) {
                        kk = (r_o > 2 ? r_o : 2);
                    }
                    memcpy(sortbuf_o, e2_o, (size_t)n_o * sizeof(double));
                    qm_sort(sortbuf_o, n_o);
                    sig_o = sqrt(qm_mean(sortbuf_o, kk) > 1e-12
                                     ? qm_mean(sortbuf_o, kk)
                                     : 1e-12);
                    for (it = 0; it < 10; it++) {
                        int changed = 0;
                        for (i = 0; i < n_o; i++) {
                            double denom = sig_o * somh_o[i];
                            if (denom < 1e-12) {
                                denom = 1e-12;
                            }
                            u_o[i] = fabs(rw_o[i]) / denom;
                            wh_o[i] = (u_o[i] <= ch_w)
                                          ? 1.0
                                          : ch_w / (u_o[i] > 1e-12 ? u_o[i] : 1e-12);
                            if (wh_o[i] < 1.0 - 1e-12) {
                                changed = 1;
                            }
                        }
                        if (!changed) {
                            break;
                        }
                        for (i = 0; i < n_o; i++) {
                            wt_o[i] = w_o[i] * wh_o[i];
                        }
                        for (a = 0; a < r_o; a++) {
                            for (b = 0; b < r_o; b++) {
                                double acc = 0.0;
                                for (i = 0; i < n_o; i++) {
                                    acc += wt_o[i] * Q_o[i * r_o + a] * Q_o[i * r_o + b];
                                }
                                Gm_o[a * r_o + b] = acc;
                            }
                        }
                        for (a = 0; a < r_o; a++) {
                            for (b = a + 1; b < r_o; b++) {
                                double v = 0.5 * (Gm_o[a * r_o + b] + Gm_o[b * r_o + a]);
                                Gm_o[a * r_o + b] = v;
                                Gm_o[b * r_o + a] = v;
                            }
                        }
                        for (k = 0; k < r_o; k++) {
                            double acc = 0.0;
                            for (i = 0; i < n_o; i++) {
                                acc += wt_o[i] * y_o[i] * Q_o[i * r_o + k];
                            }
                            rhs_o[k] = acc;
                        }
                        memcpy(lu_o, Gm_o, (size_t)(r_o * r_o) * sizeof(double));
                        if (qm_lu_factor(lu_o, piv_o, r_o) != 0) {
                            break;
                        }
                        qm_lu_solve_factored((const double *)lu_o, (const int64_t *)piv_o,
                                             rhs_o, tvec_o, r_o);
                        memcpy(bq_o, tvec_o, (size_t)r_o * sizeof(double));
                        for (i = 0; i < n_o; i++) {
                            double fit = 0.0;
                            double aa;
                            double clip;
                            for (k = 0; k < r_o; k++) {
                                fit += Q_o[i * r_o + k] * bq_o[k];
                            }
                            res_o[i] = y_o[i] - fit;
                            rw_o[i] = sw_o[i] * res_o[i];
                            ra_o[i] = rw_o[i] / somh_o[i];
                            aa = fabs(ra_o[i]);
                            clip = ch_w * sig_o;
                            pa_o[i] = qm_sign(ra_o[i]) * (aa < clip ? aa : clip);
                            sortbuf_o[i] = pa_o[i] * pa_o[i];
                        }
                        qm_sort(sortbuf_o, n_o);
                        sig_o = sqrt((qm_mean(sortbuf_o, n_o) / beta_h_w) > 1e-12
                                         ? (qm_mean(sortbuf_o, n_o) / beta_h_w)
                                         : 1e-12);
                    }
                }
                for (i = 0; i < n_o; i++) {
                    W_tot_eff[g * N + obs_idx[i]] = w_o[i] * wh_o[i];
                }
            }
            } else {
                alloc_err = 1;
            }
            qm_arena_free(&ar);
        }
#endif
        return alloc_err != 0 ? 1 : 0;
    }
}
