#ifndef QM_THINNING_H
#define QM_THINNING_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#define QM_THIN_ABI 0x00020000u

enum {
    QM_THIN_OK = 0,
    QM_THIN_EINVAL = -1,
    QM_THIN_ERANGE = -2,
    QM_THIN_ECSR = -3,
    QM_THIN_EOVERFLOW = -4,
    QM_THIN_ENOMEM = -5,
    QM_THIN_EASSUMPTION = -6,
    QM_THIN_ENOTEST = -7
};

enum { QM_THIN_POISSON = 1, QM_THIN_NB_KNOWN = 2, QM_THIN_NB_PLUGIN = 3, QM_THIN_BINOM_COND = 4 };

enum { QM_THIN_CELLS_BY_GENES = 0, QM_THIN_GENES_BY_CELLS = 1 };

/* Dense inputs are row-major, IDs unique uint32, noise_sd and rational
 * sizes per gene. Callers own disjoint buffers. Pairs are consecutive rows.
 * For independent Gaussian tests omit a (NULL). Prewhiten all columns. */
/* On failure discard all output buffers. QM_THIN_ENOTEST denotes a
 * degenerate null or design. Threads must be in [1,1024]. Monte Carlo
 * calls use 1..UINT32_MAX draws and the conservative (1+ge)/(1+draws)
 * tail except for sequential stopping below. Counts and exposures are
 * nonnegative integers. Ratios must be positive and reduced.
 * Caller checks floating inputs before conversion. */
uint32_t qm_thinning_abi(void);

int32_t qm_thin_csr_u64_v1(int64_t n_cells, int64_t n_genes, int64_t nnz, const uint64_t *counts,
                           const int32_t *indices, const int64_t *indptr, const uint32_t *cell_ids,
                           const uint32_t *gene_ids, int32_t orientation, int32_t family,
                           uint64_t rho_num, uint64_t rho_den, const uint64_t *size_num,
                           const uint64_t *size_den, uint64_t seed, uint32_t split_id, int32_t n_threads,
                           uint64_t *discovery, uint64_t *inference);

int32_t qm_thin_gaussian_diag_v1(int64_t n_cells, int64_t n_genes, const double *y,
                                 const double *noise_sd, const uint32_t *cell_ids,
                                 const uint32_t *gene_ids, double rho, uint64_t seed, uint32_t split_id,
                                 int32_t n_threads, double *discovery, double *inference);

int32_t qm_thin_gaussian_block_v1(int64_t dimension, const double *y, const double *chol_lower,
                                  double rho, uint64_t seed, uint32_t split_id, uint32_t block_id,
                                  int32_t n_threads, double *discovery, double *inference);

int32_t qm_conditional_pair_mc_v1(int64_t n_pairs, int32_t basis_dim, const uint64_t *original,
                                  const uint64_t *discovery, const double *basis,
                                  const double *score_metric, uint32_t gene_id, uint64_t seed,
                                  uint32_t split_id, uint64_t n_draws, int32_t n_threads, uint64_t *n_ge,
                                  double *p_value);

int32_t qm_gaussian_partial_f_v1(int64_t n, int32_t p0, int32_t k, const double *b, const double *x0,
                                 const double *a, const double *z, double *f_stat, int32_t *df_num,
                                 int32_t *df_den, double *p_value);

int32_t qm_rng_vector_v1(uint64_t seed, uint32_t domain, uint32_t split, uint32_t cell, uint32_t gene,
                         int32_t n, uint64_t *out);

/* Consecutive strata delimited by offsets[0..groups]. Integer exposure
 * weights for Poisson (step=0), initial urn masses and reinforcement step
 * for homogeneous known NB. basis and metric are frozen before testing. */
int32_t qm_allocation_mc_v1(int64_t n, int32_t groups, int32_t k, const int64_t *offsets,
                            const uint64_t *b, const uint64_t *weights, uint64_t step,
                            const double *basis, const double *metric, uint32_t gene, uint64_t seed,
                            uint32_t split, uint64_t draws, int32_t threads, uint64_t *ge, double *p);

/* Gene-major uint32 counts [n_genes, n_cells]. Binary arm per cell.
 * Optional donor codes must be in [0,n_cells), with one arm per donor.
 * Minimum 24 cells/donor, or 288 cells/arm without donors.
 * Pool M2-U2 and U2 over blocks and draws before taking one asinh
 * ratio per donor (or per arm block). mu_cap is infinite for one draw.
 * One output per gene. ENOTEST in status keeps both p-values at one.
 * assignments counts all exact allocations or just the random MC draws.
 * Distinct constant arms retain permutation inference, df=NaN, p_welch=1.
 * effect is the signed difference (arm 1 minus arm 0). */
typedef struct {
    double mu_star, mu_cap, effect, statistic, df, p_welch, p_perm;
    uint64_t hits, assignments;
    int32_t n0, n1, n_blocks, monte_carlo, status;
} qm_bimodality_result;

/* For Monte Carlo, stop at the h_stop-th hit (including on the final
 * draw) and report h_stop/assignments. Otherwise use (hits+1)/(draws+1).
 * Set h_stop=0 for fixed draws. Exact allocation counts are unchanged.
 * The original entry point uses h_stop=20. */
int32_t qm_thinned_bimodality_bc_v1(int32_t n_cells, int32_t n_genes, const uint32_t *counts,
                                 const double *depth, const int32_t *arm, const int32_t *donor,
                                 const uint32_t *cell_ids, const uint32_t *gene_ids, uint64_t seed,
                                 int32_t repeats, uint32_t draws, uint32_t h_stop,
                                 int32_t threads, qm_bimodality_result *out);

int32_t qm_thinned_bimodality_v1(int32_t n_cells, int32_t n_genes, const uint32_t *counts,
                                 const double *depth, const int32_t *arm, const int32_t *donor,
                                 const uint32_t *cell_ids, const uint32_t *gene_ids, uint64_t seed,
                                 int32_t repeats, uint32_t draws, int32_t threads,
                                 qm_bimodality_result *out);

/* Requires joint sign invariance across donor effects. draws=0 enumerates
 * the absolute statistic up to global reflection for 2..24 donors. */
int32_t qm_donor_sign_v1(int32_t n, const double *effects, uint32_t gene, uint64_t seed, uint32_t split,
                         uint64_t draws, uint64_t *ge, double *p);
#ifdef __cplusplus
}
#endif
#endif
