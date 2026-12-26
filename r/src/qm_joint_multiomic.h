#ifndef QM_JOINT_MULTIOMIC_H
#define QM_JOINT_MULTIOMIC_H

#include <stddef.h>
#include <stdint.h>

typedef int32_t qmi;
typedef const double *qmd;

typedef struct {
  uint32_t abi, bytes;
  qmi g, n, p, na, nb, top, threads, eb;
  const qmi *a, *b, *stratum;
  qmd x, c;
  double alpha;
} qm_plan;

typedef struct {
  qm_plan h;
  qmi mode;
  qmd y, pred, w;
} qm_cross;

typedef struct {
  qm_plan h;
  qmi mode, missing, scale;
  const int64_t *rid, *pid;
  const uint8_t *state;
  qmd rna, prot, limit, dpc, summary, kappa, vk, shape;
  double gamma_scale;
  qmd dpc_cov;          /* [3, n_dpc_groups]: var(a), cov(a,b), var(b) */
  const qmi *dpc_group; /* [n], NULL => i if groups == n, else group 0 */
  qmi n_dpc_groups;
  double cal_df;        /* zero denotes infinite calibration df */
} qm_pair;

typedef struct {
  qm_plan h;
  qmi mode, k;
  const qmi *arm;
  qmd pi, y;
} qm_mix;

typedef struct {
  uint32_t abi, bytes;
  double *val;
  qmi *status, *flags;
  size_t nval, nrow;
} qm_out;

int qm_glmm_crossed_eb_c(const qm_cross *, qm_out *);

int qm_joint_rna_prot_c(const qm_pair *, qm_out *);

int qm_composition_decompose_c(const qm_mix *, qm_out *);

enum {
  QM_JOINT_OK = 0,
  QM_JOINT_MASK,
  QM_JOINT_XRANK,
  QM_JOINT_VRANK,
  QM_JOINT_SUPPORT,
  QM_JOINT_DF,
  QM_JOINT_NOFIT,
  QM_JOINT_CURVE,
  QM_JOINT_UNPAIRED,
  QM_JOINT_SCALE,
  QM_JOINT_COV,
  QM_JOINT_NONID,
  QM_JOINT_INTEGRATION,
  QM_JOINT_PLEX_EVENT,
  QM_JOINT_WEAK_ID
};
enum {
  QM_JOINT_CROSS_BASE_COLS = 31,
  QM_JOINT_CROSS_COLS = 37,
  QM_JOINT_PAIR_COLS = 24,
  QM_JOINT_MIX_COLS = 26
};
enum {
  QM_JOINT_NO_KR = 2,
  QM_JOINT_NO_CAP = 4
}; /* diagnostic ablations in h.eb, bit 0 enables EB */
enum {
  QM_JOINT_LAPLACE = 1,
  QM_JOINT_LOST_PLEX = 2,
  QM_JOINT_MNAR_SENSITIVE = 4,
  QM_JOINT_AGHQ15 = 8,
  QM_JOINT_AGHQ21 = 16,
  QM_JOINT_QMC_T7 = 32
};
/* ABI 1. Row-major data, column-packed outputs. In cross mode 2, X
   includes an intercept and the kernel adds B indicators. Modes 1-3
   test pred. General c spans X plus optional pred. Cross output columns
   2, 6 and 21 (zero-based) are used df, raw df and the contrast-specific
   ceiling. Mode 3 requires 37 columns. Columns 31-36 give between raw df,
   cap, used df, t, p and BH q. Split heterogeneity uses a separate ceiling.
   Joint limit[n], dpc[3,n] = alpha, slope, ceiling. Ids encode specimen,
   tissue, condition and donor jointly. State 3 denotes whole-plex loss. For raw
   data only, summary[2,nb] holds the calibrated loss logit intercept and slope
   on the plex effect. See quickmaffs/joint_multiomic.py for field order and
   mode codes. */
#endif
