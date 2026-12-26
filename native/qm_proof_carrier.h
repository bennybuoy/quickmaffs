#ifndef QM_PROOF_CARRIER_H
#define QM_PROOF_CARRIER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QM_PROOF_ABI_VERSION 0x00020000u

enum {
    QM_PROOF_OK = 0,
    QM_PROOF_EINVAL = -1,
    QM_PROOF_ESIZE = -2,
    QM_PROOF_ENOMEM = -3,
    QM_PROOF_ENUMERIC = -4,
    QM_PROOF_EUNSUPPORTED = -5,
    QM_PROOF_EINTEGRITY = -6,
    QM_PROOF_EIDENTIFICATION = -7,
    QM_PROOF_ECALIBRATION = -8
};

enum { QM_PROOF_PASS = 0, QM_PROOF_WARN = 1, QM_PROOF_FAIL = 2, QM_PROOF_UNKNOWN = 3 };

typedef struct {
    uint32_t abi_version;
    uint32_t struct_size;

    uint64_t G, N, P, Q;

    const double *Y; /* G x N */
    const double *X; /* N x P */
    const double *C; /* Q x P */
    const double *offset;
    const double *weight;

    const int32_t *unit;
    const int32_t *batch;
    const int32_t *plex;
    const int32_t *bridge_pool;
    const int32_t *stratum;
    const int32_t *arm;

    const uint8_t *observed; /* G x N */
    const uint8_t *controls; /* G */
    const uint8_t *anchors;  /* G */

    const double *limit;
    const double *dpc;
    const double *coords;
    const double *Z;

    uint32_t family;
    uint32_t estimand;
    uint32_t assignment;
    uint32_t topology;

    uint64_t flags;
    uint64_t coord_dim;
    uint64_t z_dim;

    const uint8_t *metadata;
    uint64_t metadata_bytes;
} qm_data_v2;

typedef struct {
    uint32_t abi_version;
    uint32_t struct_size;

    double alpha;
    double latent_alpha;
    double tau;
    double gamma_scale;
    double mu_scale_shift;
    double rv_fraction;
    double fpr_limit;

    uint64_t seed;
    uint64_t permutations;
    uint64_t enumeration_limit;

    uint32_t min_residual_df;
    uint32_t min_factor_df;
    uint32_t n_threads;
    uint32_t requested_scope;

    uint64_t flags;
} qm_proof_options_v2;

/* V2.0 supports one contrast. offset (additive log2 for log data,
 * positive exposure for counts), weight (precision), limit and dpc
 * (known Tobit sigma) have length N. Non-negative IDs are dense < N.
 * Bridge channels have arm=-1, pool>=0; clinical channels pool=-1.
 * Arrays remain immutable until the last dependent call. */
enum { QM_PROOF_AUTO, QM_PROOF_COUNT, QM_PROOF_LOG, QM_PROOF_CENSORED };
enum { QM_PROOF_RELATIVE, QM_PROOF_GEOMETRIC, QM_PROOF_ABSOLUTE };
enum { QM_PROOF_OBSERVATIONAL, QM_PROOF_RANDOM, QM_PROOF_STRATIFIED, QM_PROOF_PAIRED, QM_PROOF_CLUSTER };
enum { QM_PROOF_INDEPENDENT, QM_PROOF_REPEATED, QM_PROOF_CROSSED, QM_PROOF_SPATIAL };
enum { QM_PROOF_SPHERICAL = 1, QM_PROOF_LEAKAGE = 2, QM_PROOF_HOLDOUT = 4, QM_PROOF_COMPARABLE = 8, QM_PROOF_SELECTION_DECLARED = 16 };
enum { QM_PROOF_CLEAR = 10, QM_PROOF_DETECTED, QM_PROOF_NOT_APPLICABLE, QM_PROOF_NUMERICAL_FAILURE };
enum { QM_PROOF_FP = 1, QM_PROOF_FIT, QM_PROOF_CERT };
enum { QM_PROOF_INTEGRITY, QM_PROOF_SCORE, QM_PROOF_CONDITIONAL, QM_PROOF_RAW, QM_PROOF_FULL };

/* qm.proof/2.1 keeps the v2 ABI. S3 and S4 carry the complete raw
 * family. Assignment columns use the declared arm and contrast:
 * X_b = X + (arm_b - arm) C'. The null excludes that direction. */
#define QM_PROOF_MAGIC_21 2021.0
enum { QM_PROOF_LINEAR_2ARM, QM_PROOF_NB_HUBER, QM_PROOF_CR2_CLUSTERED, QM_PROOF_GLMM_EB };

/* Initialise before overriding fields. */
void qm_proof_defaults(qm_proof_options_v2 *);
double qm_binomial_tail(int k, int n, double p);
int qm_sensitivity(double effect, double se, double df, double tau, double alpha, double *lo, double *hi,
                   double *error);
typedef struct qm_fingerprint_v2 qm_fingerprint_v2;
typedef struct qm_fit_v2 qm_fit_v2;
typedef struct qm_certificate_v2 qm_certificate_v2;

typedef int (*qm_write_fn)(void *context, const uint8_t *bytes, size_t length);

int qm_regime_fingerprint_c(const qm_data_v2 *data, const qm_proof_options_v2 *options,
                            qm_fingerprint_v2 **out);

int qm_fit_certified_c(const qm_data_v2 *data, const qm_proof_options_v2 *options,
                       const qm_fingerprint_v2 *fingerprint, qm_fit_v2 **out);

int qm_self_audit_cert_c(const qm_data_v2 *data, const qm_proof_options_v2 *options,
                         const qm_fingerprint_v2 *fingerprint, const qm_fit_v2 *fit,
                         qm_certificate_v2 **out);

int qm_emit_proof_receipt(const qm_data_v2 *data, const qm_proof_options_v2 *options,
                          const qm_fingerprint_v2 *fingerprint, const qm_fit_v2 *fit,
                          const qm_certificate_v2 *certificate, const uint64_t *headline,
                          uint64_t n_headline, qm_write_fn write_fn, void *context);

int qm_verify_proof_c(const uint8_t *manifest, uint64_t manifest_bytes, const uint8_t *evidence,
                      uint64_t evidence_bytes, uint32_t required_scope);

int qm_proof_export_json(const void *object, uint32_t object_kind, qm_write_fn write_fn, void *context);

int qm_influence_c(const qm_fingerprint_v2 *, const uint64_t *, uint64_t, qm_write_fn, void *);
int qm_latent_status(const qm_fingerprint_v2 *p);
void qm_fingerprint_free(qm_fingerprint_v2 *p);
void qm_fit_free(qm_fit_v2 *p);
void qm_certificate_free(qm_certificate_v2 *p);

#ifdef __cplusplus
}
#endif
#endif
