#include "interface_v20.h"
#include "qm_proof_carrier.h"

typedef struct {
  qm_data_v2 data;
  qm_proof_options_v2 options;
  qm_fingerprint_v2 *fp;
  char *json;
  size_t used, capacity;
} Job;

/* Keep R allocations outside the native writer. Size once, then fill. */
static int append_json(void *ctx, const uint8_t *bytes, size_t length) {
  Job *job = ctx;
  if (length > job->capacity - job->used)
    return 1;
  if (job->json)
    memcpy(job->json + job->used, bytes, length);
  job->used += length;
  return 0;
}
static void release_job(void *ctx) {
  Job *job = ctx;
  qm_fingerprint_free(job->fp);
}
static SEXP fingerprint(void *ctx) {
  Job *job = ctx;
  checked(qm_regime_fingerprint_c(&job->data, &job->options, &job->fp));
  job->capacity = INT_MAX - 1;
  checked(qm_proof_export_json(job->fp, QM_PROOF_FP, append_json, job));
  job->capacity = job->used;
  job->json = TEMP(job->capacity + 1, char);
  job->used = 0;
  checked(qm_proof_export_json(job->fp, QM_PROOF_FP, append_json, job));
  job->json[job->used] = '\0';
  return Rf_mkString(job->json);
}

SEXP r_proof_preflight(SEXP values, SEXP design, SEXP contrast, SEXP units,
                       SEXP family, SEXP selection, SEXP assignment, SEXP seed,
                       SEXP exposure) {
  Matrix y = mat(values, 0, 0), x = finite_mat(design, y.cols, 0);
  int n = y.cols, p = x.cols;
  product(p, p);
  Job job = {.data = {.abi_version = QM_PROOF_ABI_VERSION,
                      .struct_size = sizeof(qm_data_v2),
                      .G = y.rows,
                      .N = n,
                      .P = p,
                      .Q = 1,
                      .Y = y.data,
                      .X = x.data,
                      .C = finite_vec(contrast, p),
                      .family = code(family, 0, 2),
                      .assignment = code(assignment, 0, 1)}};
  if (job.data.family == QM_PROOF_COUNT) {
    job.data.offset = finite_vec(exposure, n);
    for (int i = 0; i < n; i++)
      if (job.data.offset[i] <= 0)
        Rf_error("Counts require positive exposures");
  } else if (exposure != R_NilValue)
    Rf_error("Exposure requires counts");
  int flags[] = {0, QM_PROOF_SELECTION_DECLARED, QM_PROOF_SELECTION_DECLARED | QM_PROOF_LEAKAGE,
                 QM_PROOF_SELECTION_DECLARED | QM_PROOF_HOLDOUT};
  job.data.flags = flags[code(selection, 0, 3)];
  int levels;
  if (units != R_NilValue) {
    job.data.unit = labels(units, n, &levels);
    if (levels < n)
      job.data.topology = QM_PROOF_REPEATED;
  }
  /* Only infer arms for a contrast on a single binary design column. */
  int target = -1;
  for (int j = 0; j < p; j++) {
    if (job.data.C[j] != 0) {
      if (target >= 0) {
        target = -1;
        break;
      }
      target = j;
    }
  }
  if (target >= 0) {
    int32_t *arm = TEMP(n, int32_t);
    int binary = 1;
    for (int i = 0; i < n; i++) {
      double a = x.data[i * p + target];
      if (a != 0 && a != 1) {
        binary = 0;
        break;
      }
      arm[i] = a;
    }
    if (binary)
      job.data.arm = arm;
  }
  qm_proof_defaults(&job.options);
  job.options.seed = seed64(seed);
  return R_ExecWithCleanup(fingerprint, &job, release_job, &job);
}
