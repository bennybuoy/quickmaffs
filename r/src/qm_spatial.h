#ifndef QM_SPATIAL_H
#define QM_SPATIAL_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ABI 1. Borrow inputs only for the duration of a call. The immutable plan
 * owns all geometry. Return 0 on success, -1 invalid data, -2 allocation error.
 * IDs are zero based. Sections must be globally unique (donor, slide, FOV).
 * Matched and broad modes use -1 excluded, 0 reference, 1 target.
 * Between mode includes both 0 and 1, with equal weight per eligible FOV. */
enum { QM_SPATIAL_MATCHED, QM_SPATIAL_BETWEEN, QM_SPATIAL_BROAD };
enum { QM_SPATIAL_DONOR_INDEPENDENT, QM_SPATIAL_DONOR_SLIDE_COMPONENT, QM_SPATIAL_SIGN_TEST,
       QM_SPATIAL_EL_OWEN = 3, QM_SPATIAL_EL_BARTLETT_F = 4,
       QM_SPATIAL_AEL_BARTLETT_F = 5 };
typedef struct qm_spatial_plan qm_spatial_plan;
typedef struct {
  int32_t abi_version, n_donors, n_sections, min_cells, min_fovs;
  int32_t n_threads, inference;
  int64_t n_cells;
  double tile_width;
  uint64_t seed;
} qm_spatial_config;
typedef struct {
  const double *x, *y, *library;
  const int32_t *donor, *section;
  const int8_t *niche;
} qm_spatial_cells;

/* Canonical gene-major CSR. Strictly increasing cell indices within rows. */
typedef struct {
  int64_t n_genes, nnz;
  const int64_t *indptr;
  const int32_t *indices;
  const double *data;
} qm_gene_csr;

/* Caller allocates n_genes entries per field, except donor_effect (G x D,
 * required for fit only, NaN in inactive columns). Status 1 = untestable.
 * n_extreme and n_assignments include both signs of each exact pair.
 * p_model and se always assume independent donors, even in component mode.
 * Above 20 sign units or 2^20 blocked assignments use 9999 Monte Carlo
 * draws plus the observation. Use qm_spatial_is_mc to disambiguate.
 * For QM_SPATIAL_SIGN_TEST with 64+ nonzero differences, integer counts are
 * unavailable (both zero), and the binomial tail uses incomplete beta. */
typedef struct {
  double *effect, *se, *df, *p_exact, *p_model, *donor_effect, *p_min;
  int32_t *n_active, *status;
  uint64_t *n_extreme, *n_assignments;
} qm_spatial_result;

typedef struct {
  int32_t n_tiles, n_fovs, n_active, n_components;
  int64_t n_included, n_excluded;
  double tile_width;
  const double *weight;            /* n_cells, borrowed until plan_free */
  const int32_t *tile;             /* n_cells, -1 for excluded */
  const int32_t *component, *fovs; /* n_donors, component -1 if inactive */
} qm_spatial_support;

int qm_spatial_plan_create(const qm_spatial_config *, const qm_spatial_cells *,
                           qm_spatial_plan **);
int qm_spatial_plan_create_ex(const qm_spatial_config *,
                              const qm_spatial_cells *, int mode,
                              const int32_t *slide, qm_spatial_plan **);
int qm_spatial_diagnostics(const qm_spatial_plan *, qm_spatial_support *);
void qm_spatial_plan_free(qm_spatial_plan *);
int qm_spatial_fit(const qm_spatial_plan *, const qm_gene_csr *,
                   qm_spatial_result *);
int qm_spatial_fit_ex(const qm_spatial_plan *, const qm_gene_csr *,
                      int inference, int threads, qm_spatial_result *);
/* Reuse a G x D donor_effect array in result. Inactive donors ignored. */
int qm_spatial_infer(const qm_spatial_plan *, int64_t n_genes, int inference,
                     int threads, qm_spatial_result *);
int qm_spatial_accumulate(const qm_spatial_plan *, const qm_gene_csr *,
                          int threads, double *donor_effect);
/* One-sample donor mean EL. A NULL mask selects finite effects per row.
 * Otherwise a nonfinite selected value neutralises the row. Modes 3..5
 * put the calibrated tail in p_exact with zero assignment counts. Effect
 * is the real donor mean. Both tails test mu0. Plans always test zero. */
int qm_spatial_donor_el_v1(const double *effects, int64_t n_genes, int32_t n_donors,
                           const uint8_t *active_mask, double mu0, int el_mode,
                           int threads, qm_spatial_result *out);
/* Saturated block x binary treatment means. Standardise differences to
 * block proportions. Blocks NULL means one block. At least two per arm/block.
 */
int qm_spatial_donor_test(const double *effects, int64_t n_genes,
                          int32_t n_donors, const int32_t *treatment,
                          const int32_t *blocks, qm_spatial_result *);
int qm_spatial_donor_test_ex(const double *effects, int64_t n_genes,
                             int32_t n_donors, const int32_t *treatment,
                             const int32_t *blocks, int threads, uint64_t seed,
                             qm_spatial_result *);
int qm_spatial_is_mc(int32_t n_donors, const int32_t *treatment,
                     const int32_t *blocks);
/* Model-only CR2 on arbitrary row-major D x P designs. Requires full column
 * rank and leverage < 1. No exact assignment inference for this API. */
int qm_spatial_model(const double *effects, int64_t n_genes, int32_t n_donors,
                     const double *design, int32_t n_columns,
                     const double *contrast, qm_spatial_result *);
/* Distances to the nearest positive centroid in the same coordinate frame.
 * Coordinates are interleaved x,y pairs in microns. Frame codes in [0,n).
 * No positive in a frame gives +Inf. Exclude outside [15,250] microns. */
int qm_spatial_radial_v1(int64_t n, const double *xy, const int32_t *frame,
                         const int8_t *positive, double *distance, int8_t *niche);
/* Raw coordinates, with physical scaling after subtraction. */
int qm_spatial_radial_scaled_v1(int64_t n, const double *xy, const int32_t *frame,
                                const int8_t *positive, double um_per_unit,
                                double *distance, int8_t *niche);
int qm_spatial_by(const double *p, int64_t n_genes, double *q);
#ifdef __cplusplus
}
#endif
#endif
