#ifndef QM_CAUSAL_SENS_H
#define QM_CAUSAL_SENS_H

#include <stdint.h>

#define QM_CS_ABI 1u

/* All buffers are caller-owned, non-overlapping and row major. A nonzero
 * return rejects the call. Otherwise check each row status before use.
 * threads=0 follows OpenMP. Sensitivity mode takes qm_cs_options bits,
 * evidence is reserved (zero). RSS is unmoderated, info is inverse
 * unscaled coefficient variance. A positive d0 selects fixed-prior EB. */

typedef struct {
    double theta, rss, info, df, d0, s02;
    double a, b, mult, mu, gamma, q, alpha;
    uint32_t mode, evidence;
} qm_sens_in;

typedef struct {
    double bias, se, nu, point_lo, point_hi;
    double rv_q, rv_diag, rv_box;
    double p[2], gamma_star[2], conf_star[2];
    double witness_b;
    uint32_t status, flags;
} qm_sens_out;

int32_t qm_sensitivity_bounds_c(uint32_t abi, uint64_t rows, const qm_sens_in *in, qm_sens_out *out,
                                uint32_t threads);

typedef struct {
    uint64_t g, n, p, m, seed;
    uint32_t mode, k, folds, min_df;
    double min_overlap, ridge, noise_op, delta;

    const double *y;
    const double *x;
    const double *t;
    const double *z;
    const double *w;
    const double *signal_cap;

    const int32_t *fold;
} qm_lat_in;

typedef struct {
    double *theta, *se, *df, *p;
    double *rss, *info, *overlap;
    double *bias_cap, *scores;

    uint32_t *status, *evidence;
} qm_lat_out;

int32_t qm_orthogonal_latent_c(uint32_t abi, const qm_lat_in *in, qm_lat_out *out,
                               uint32_t threads);

enum qm_cs_status {
    QM_CS_OK,
    QM_CS_BAD_INPUT,
    QM_CS_ALIAS,
    QM_CS_WEAK,
    QM_CS_DF,
    QM_CS_NO_ANCHOR,
    QM_CS_DEGENERATE,
    QM_CS_NO_CONVERGENCE,
    QM_CS_UNBOUNDED,
    QM_CS_UNSUPPORTED,
    QM_CS_UNIDENTIFIED
};
enum qm_cs_mode { QM_CS_WLS, QM_CS_PRECISION_ONLY, QM_CS_CONTROL_RUV, QM_CS_BOUNDED_PROXY, QM_CS_DML };
/* Bare QM_CS_PRECISION_ONLY is refused. For diagnostic replay only, OR this
 * bit into mode. A gene split cannot exclude co-expression leakage. */
#define QM_ALLOW_UNCALIBRATED_GENE_SPLIT (1u << 16)
enum qm_cs_options { QM_CS_NO_FRONTIER = 1, QM_CS_BENCHMARK = 2 };
enum qm_cs_flags {
    QM_CS_SATURATED = 1,
    QM_CS_HIGH_VIF = 2,
    QM_CS_ASYMPTOTIC = 4,
    QM_CS_SENSITIVITY_ONLY = 8,
    QM_CS_UNCALIBRATED = 16
};

/* Optional one per record. gamma_star uses [0,a] x [0,b], conf_star
 * uses the square at input gamma. p and point endpoints use the fixed pair.
 * margin uses zero scale. joint_margin brackets the convolved adverse
 * margin at input gamma. witness_b supports its feasible lower endpoint
 * (zero-scale witness if QM_CS_NO_FRONTIER is set).
 * In benchmark mode a,b are measured partial R2, mult is k_D. */
typedef struct {
    double tau_min, scale_bound, mult_y;
} qm_sens_options;
typedef struct {
    double a, b, margin, scale_bound_star, lower, upper, short_gamma[2], long_gamma[2], log_p,
        joint_margin[2];
} qm_sens_details;
int32_t qm_sensitivity_ex_c(uint32_t abi, uint64_t rows, const qm_sens_in *in, qm_sens_out *out,
                            uint32_t threads, const qm_sens_options *options,
                            qm_sens_details *details);

/* X, Z row major, Y and optional weights gene major. Scores are returned
 * in original sample units for the first weight profile. Fold and cluster
 * IDs are dense nonnegative integers. QM_CS_CONTROL_RUV requires prespecified
 * treatment-null anchors in Z. The caller must justify their independence
 * and span. QM_CS_UNCALIBRATED marks diagnostic results even on QM_CS_OK.
 * In DML, overlap is the minimum training-fold information fraction.
 * Negative ridge selects nested tuning, otherwise ridge is fixed. DML
 * returns asymptotic normal p-values and infinite df. For bounded proxies,
 * noise_op bounds the whitened operator norm and signal_cap has length G.
 * Extra arrays are optional length G, cluster is length N. */
typedef struct {
    const int32_t *cluster;
    double *unadjusted, *lower_overlap, *sigma_k, *eta;
} qm_lat_details;
int32_t qm_latent_ex_c(uint32_t abi, const qm_lat_in *in, qm_lat_out *out, uint32_t threads,
                       const qm_lat_details *extra);
/* Arbitrary contrast geometry. Optional omit mask selects a whole block
 * of zero-contrast nuisance columns for the two observed partial R2s. */
typedef struct {
    double theta, rss, info, df, x, y;
    uint32_t status, block_rank;
} qm_geometry;
int32_t qm_geometry_c(uint32_t abi, const qm_lat_in *in, const double *contrast,
                      const uint8_t *omit, qm_geometry *out, uint32_t threads);
int32_t qm_thin_c(uint64_t g, uint64_t n, const uint64_t *counts, const double *phi,
                  double fraction, uint64_t seed, uint64_t *train, uint32_t threads);

/* One configuration per call, one option and result per row. In panel mode
 * rows must be the complete gene panel, with positive RSS and df > 1. */
#define QM_CS_COUPLED_PANEL 1u
typedef struct {
    double pi_z, r_y_max, winsor_lo, winsor_hi;
    uint64_t g_total;
    uint32_t coupled_flags, reserved;
} qm_sens_coupled_cfg;

typedef struct {
    qm_sens_out base;
    double t_adj_lo, s02_contracted;
    double s02_lo, s02_hi; /* conditional on d0_worst */
    double d0_lo, d0_hi;
    double d0_worst, s02_worst; /* SE maximiser, p is optimised separately */
} qm_sens_coupled_out;

int32_t qm_causal_sens_coupled_c(uint32_t abi, uint64_t rows, const qm_sens_in *in,
                                 const qm_sens_coupled_cfg *cfg, const qm_sens_options *options,
                                 qm_sens_coupled_out *out, qm_sens_details *details, uint32_t threads);
#endif
