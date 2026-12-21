"""Optional CUDA GPU acceleration layer for QuickMAFFS v4 with transparent CPU fallback.

Supports ``cupy`` and ``torch`` CUDA backends strictly when:
  1. GPU execution is not disabled via ``QUICKMAFFS_GPU=0`` (or ``false``/``no``/``off``).
  2. A CUDA device is present with compute capability >= 7.0 (Volta / Turing / Ampere /
     Hopper / Blackwell; older Pascal sm_61 GPUs such as Quadro P2000 fall back cleanly
     to NumPy/C++ CPU).

Hard invariants:
  - Zero hard dependency on ``cupy``, ``torch``, or ``scipy``.
  - ``sys.modules["scipy"] = None`` is guaranteed to pass.
  - All kernels compute in IEEE-754 ``float64`` and fall back transparently to CPU on
    missing libraries, incompatible compute capability, disabled env var, or runtime
    CUDA errors, maintaining ``< 1e-12`` numerical parity with CPU reference results.
"""
from __future__ import annotations

import importlib
import math
import os
from typing import Any

import numpy as np

__all__ = [
    "MIN_COMPUTE_CAPABILITY",
    "gpu_available",
    "gpu_csr_gram_accumulate",
    "gpu_device_info",
    "gpu_dgemm_ridge_batch",
    "gpu_nystrom_matern_eigh",
]

MIN_COMPUTE_CAPABILITY: tuple[int, int] = (7, 0)
_SQRT3: float = math.sqrt(3.0)


def _gpu_disabled_by_env() -> bool:
    val = os.environ.get("QUICKMAFFS_GPU", "").strip().lower()
    return val in ("0", "false", "no", "off", "cpu")


def _parse_compute_capability(raw: Any) -> tuple[int, int] | None:
    if isinstance(raw, tuple) and len(raw) == 2:
        return (int(raw[0]), int(raw[1]))
    if isinstance(raw, list) and len(raw) == 2:
        return (int(raw[0]), int(raw[1]))
    if isinstance(raw, str):
        s = raw.strip()
        if "." in s:
            parts = s.split(".", 1)
            if parts[0].isdigit() and parts[1].isdigit():
                return (int(parts[0]), int(parts[1]))
        elif s.isdigit() and len(s) >= 2:
            return (int(s[:-1]), int(s[-1]))
    if isinstance(raw, int) and raw >= 10:
        return (raw // 10, raw % 10)
    return None


def _cc_supported(cc: tuple[int, int] | None) -> bool:
    if cc is None:
        return False
    return (int(cc[0]), int(cc[1])) >= MIN_COMPUTE_CAPABILITY


def _probe_cupy() -> dict[str, Any] | None:
    try:
        cp = importlib.import_module("cupy")
    except Exception:
        return None
    try:
        count = int(cp.cuda.runtime.getDeviceCount())
        if count < 1:
            return {
                "available": False,
                "backend": "cpu",
                "probed_library": "cupy",
                "device_name": None,
                "compute_capability": None,
                "total_memory_bytes": None,
                "reason": "no_cuda_device",
            }
        dev = cp.cuda.Device(0)
        cc = _parse_compute_capability(dev.compute_capability)
        props = cp.cuda.runtime.getDeviceProperties(0)
        raw_name = props.get("name", b"CUDA Device") if isinstance(props, dict) else "CUDA Device"
        name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        total_mem = int(props.get("totalGlobalMem", 0)) if isinstance(props, dict) else None
        if not _cc_supported(cc):
            return {
                "available": False,
                "backend": "cpu",
                "probed_library": "cupy",
                "device_name": name,
                "compute_capability": cc,
                "total_memory_bytes": total_mem,
                "reason": "compute_capability_below_7.0",
            }
        return {
            "available": True,
            "backend": "cupy",
            "probed_library": "cupy",
            "device_name": name,
            "compute_capability": cc,
            "total_memory_bytes": total_mem,
            "reason": "ok",
        }
    except Exception as exc:
        return {
            "available": False,
            "backend": "cpu",
            "probed_library": "cupy",
            "device_name": None,
            "compute_capability": None,
            "total_memory_bytes": None,
            "reason": f"cupy_probe_error:{type(exc).__name__}",
        }


def _probe_torch() -> dict[str, Any] | None:
    try:
        torch = importlib.import_module("torch")
    except Exception:
        return None
    try:
        if not bool(torch.cuda.is_available()):
            return {
                "available": False,
                "backend": "cpu",
                "probed_library": "torch",
                "device_name": None,
                "compute_capability": None,
                "total_memory_bytes": None,
                "reason": "no_cuda_device",
            }
        cc = _parse_compute_capability(torch.cuda.get_device_capability(0))
        name = str(torch.cuda.get_device_name(0))
        props = torch.cuda.get_device_properties(0)
        total_mem = int(getattr(props, "total_memory", 0))
        if not _cc_supported(cc):
            return {
                "available": False,
                "backend": "cpu",
                "probed_library": "torch",
                "device_name": name,
                "compute_capability": cc,
                "total_memory_bytes": total_mem,
                "reason": "compute_capability_below_7.0",
            }
        return {
            "available": True,
            "backend": "torch",
            "probed_library": "torch",
            "device_name": name,
            "compute_capability": cc,
            "total_memory_bytes": total_mem,
            "reason": "ok",
        }
    except Exception as exc:
        return {
            "available": False,
            "backend": "cpu",
            "probed_library": "torch",
            "device_name": None,
            "compute_capability": None,
            "total_memory_bytes": None,
            "reason": f"torch_probe_error:{type(exc).__name__}",
        }


def gpu_device_info() -> dict[str, Any]:
    """Inspect optional CUDA GPU availability and compatibility (>= sm_70).

    Returns a dictionary containing ``available``, ``backend`` (``"cupy"``,
    ``"torch"``, or ``"cpu"``), ``disabled_by_env``, ``min_compute_capability``,
    ``device_name``, ``compute_capability``, ``total_memory_bytes``, and ``reason``.
    """
    base: dict[str, Any] = {
        "available": False,
        "backend": "cpu",
        "disabled_by_env": False,
        "min_compute_capability": MIN_COMPUTE_CAPABILITY,
        "device_name": None,
        "compute_capability": None,
        "total_memory_bytes": None,
        "reason": "no_gpu_library",
    }
    if _gpu_disabled_by_env():
        base["disabled_by_env"] = True
        base["reason"] = "disabled_by_env"
        return base

    preferred = os.environ.get("QUICKMAFFS_GPU_BACKEND", "").strip().lower()
    probes = (
        (_probe_torch, _probe_cupy)
        if preferred == "torch"
        else (_probe_cupy, _probe_torch)
    )

    last_diag: dict[str, Any] | None = None
    for probe in probes:
        res = probe()
        if res is None:
            continue
        if res["available"]:
            out = dict(base)
            out.update(res)
            return out
        last_diag = res

    if last_diag is not None:
        out = dict(base)
        out.update(last_diag)
        return out
    return base


def gpu_available() -> bool:
    """Return True if a compatible CUDA GPU (>= compute capability 7.0) is enabled and ready."""
    return bool(gpu_device_info()["available"])


def _select_backend(use_gpu: bool | None) -> str:
    if use_gpu is False:
        return "cpu"
    info = gpu_device_info()
    if info["available"]:
        return str(info["backend"])
    return "cpu"


# ---------------------------------------------------------------------------
# 1. Sparse CSR Per-Row Weighted Gram & RHS Accumulation
# ---------------------------------------------------------------------------


def _extract_csr_parts(csr: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    if isinstance(csr, tuple) and len(csr) == 4:
        data, indices, indptr, shape = csr
    elif isinstance(csr, dict):
        data, indices, indptr, shape = csr["data"], csr["indices"], csr["indptr"], csr["shape"]
    elif hasattr(csr, "data") and hasattr(csr, "indices") and hasattr(csr, "indptr") and hasattr(csr, "shape"):
        fmt = getattr(csr, "format", "csr")
        if fmt != "csr" and hasattr(csr, "tocsr"):
            csr = csr.tocsr()
        data, indices, indptr, shape = csr.data, csr.indices, csr.indptr, csr.shape
    else:
        raise TypeError("csr must be a CSR matrix or (data, indices, indptr, shape) tuple/dict.")

    data_a = np.ascontiguousarray(data, dtype=np.float64)
    idx_a = np.ascontiguousarray(indices, dtype=np.int64)
    ptr_a = np.ascontiguousarray(indptr, dtype=np.int64)
    G, N = int(shape[0]), int(shape[1])
    if ptr_a.shape != (G + 1,):
        raise ValueError(f"indptr shape {ptr_a.shape} must match (G+1,) = ({G + 1},).")
    if data_a.ndim != 1 or idx_a.ndim != 1 or data_a.size != idx_a.size:
        raise ValueError("CSR data and indices must be 1-D arrays of identical length.")
    if ptr_a.size > 0 and (int(ptr_a[0]) != 0 or int(ptr_a[-1]) != data_a.size):
        raise ValueError("CSR indptr endpoints must equal (0, nnz).")
    if ptr_a.size > 1 and bool(np.any(np.diff(ptr_a) < 0)):
        raise ValueError("CSR indptr must be monotonically non-decreasing.")
    if idx_a.size > 0 and (int(np.min(idx_a)) < 0 or int(np.max(idx_a)) >= N):
        raise ValueError(f"CSR column indices out of range for N={N}.")
    return data_a, idx_a, ptr_a, (G, N)


def _csr_gram_accumulate_cpu(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    shape: tuple[int, int],
    X: np.ndarray,
    col_weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    G, N = shape
    F = int(X.shape[1])
    gram = np.zeros((G, F, F), dtype=np.float64)
    xty = np.zeros((G, F), dtype=np.float64)
    row_sums = np.zeros(G, dtype=np.float64)
    if G == 0 or data.size == 0:
        return gram, xty, row_sums

    w_eff = data if col_weights is None else (data * col_weights[indices])
    # Chunk over rows to keep temporary buffers bounded while staying 100% vectorized
    chunk_rows = 256
    for g0 in range(0, G, chunk_rows):
        g1 = min(G, g0 + chunk_rows)
        for g in range(g0, g1):
            s0 = int(indptr[g])
            s1 = int(indptr[g + 1])
            if s0 == s1:
                continue
            cols = indices[s0:s1]
            wg = w_eff[s0:s1]
            Xg = X[cols]  # (nnz_g, F)
            row_sums[g] = float(np.sum(wg))
            wXg = Xg * wg[:, None]
            xty[g] = np.sum(wXg, axis=0)
            gram[g] = Xg.T @ wXg
    return gram, xty, row_sums


def _csr_gram_accumulate_cupy(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    shape: tuple[int, int],
    X: np.ndarray,
    col_weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cp = importlib.import_module("cupy")
    G, _ = shape
    F = int(X.shape[1])
    if G == 0 or data.size == 0:
        return (
            np.zeros((G, F, F), dtype=np.float64),
            np.zeros((G, F), dtype=np.float64),
            np.zeros(G, dtype=np.float64),
        )

    row_counts = np.diff(indptr)
    row_ids = cp.asarray(np.repeat(np.arange(G, dtype=np.int64), row_counts))
    idx_g = cp.asarray(indices)
    val_g = cp.asarray(data)
    X_g = cp.asarray(X)
    if col_weights is not None:
        cw_g = cp.asarray(col_weights)
        val_g = val_g * cw_g[idx_g]

    row_sums = cp.zeros(G, dtype=cp.float64)
    cp.add.at(row_sums, row_ids, val_g)

    X_nz = X_g[idx_g]  # (nnz, F)
    wX_nz = X_nz * val_g[:, None]

    xty = cp.zeros((G, F), dtype=cp.float64)
    cp.add.at(xty, row_ids, wX_nz)

    gram = cp.zeros((G, F, F), dtype=cp.float64)
    outer = wX_nz[:, :, None] * X_nz[:, None, :]
    cp.add.at(gram, row_ids, outer)

    return (
        np.ascontiguousarray(cp.asnumpy(gram), dtype=np.float64),
        np.ascontiguousarray(cp.asnumpy(xty), dtype=np.float64),
        np.ascontiguousarray(cp.asnumpy(row_sums), dtype=np.float64),
    )


def _csr_gram_accumulate_torch(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    shape: tuple[int, int],
    X: np.ndarray,
    col_weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    torch = importlib.import_module("torch")
    G, _ = shape
    F = int(X.shape[1])
    if G == 0 or data.size == 0:
        return (
            np.zeros((G, F, F), dtype=np.float64),
            np.zeros((G, F), dtype=np.float64),
            np.zeros(G, dtype=np.float64),
        )

    dev = torch.device("cuda:0")
    row_counts = np.diff(indptr)
    row_ids = torch.as_tensor(np.repeat(np.arange(G, dtype=np.int64), row_counts), dtype=torch.int64, device=dev)
    idx_t = torch.as_tensor(indices, dtype=torch.int64, device=dev)
    val_t = torch.as_tensor(data, dtype=torch.float64, device=dev)
    X_t = torch.as_tensor(X, dtype=torch.float64, device=dev)
    if col_weights is not None:
        cw_t = torch.as_tensor(col_weights, dtype=torch.float64, device=dev)
        val_t = val_t * cw_t[idx_t]

    row_sums = torch.zeros(G, dtype=torch.float64, device=dev)
    row_sums.index_add_(0, row_ids, val_t)

    X_nz = X_t[idx_t]
    wX_nz = X_nz * val_t.unsqueeze(1)

    xty = torch.zeros((G, F), dtype=torch.float64, device=dev)
    xty.index_add_(0, row_ids, wX_nz)

    gram = torch.zeros((G, F, F), dtype=torch.float64, device=dev)
    outer = wX_nz.unsqueeze(2) * X_nz.unsqueeze(1)
    gram.index_add_(0, row_ids, outer)

    return (
        np.ascontiguousarray(gram.cpu().numpy(), dtype=np.float64),
        np.ascontiguousarray(xty.cpu().numpy(), dtype=np.float64),
        np.ascontiguousarray(row_sums.cpu().numpy(), dtype=np.float64),
    )


def gpu_csr_gram_accumulate(
    csr: Any,
    X: np.ndarray,
    *,
    col_weights: np.ndarray | None = None,
    use_gpu: bool | None = None,
) -> dict[str, Any]:
    """Accumulate per-gene weighted design Gram matrices and RHS directly from CSR nonzeros.

    Computes for every row ``g in 0..G-1`` without ever densifying ``(G, N)``:
      - ``row_sums[g] = sum_{j in nnz(g)} w_{gj}``
      - ``xty[g, :] = sum_{j in nnz(g)} w_{gj} X[j, :]``
      - ``gram[g, :, :] = sum_{j in nnz(g)} w_{gj} X[j, :] X[j, :]^T``
    where ``w_{gj} = data[k] * col_weights[j]`` (or ``data[k]`` if ``col_weights is None``).
    """
    data, indices, indptr, shape = _extract_csr_parts(csr)
    G, N = shape
    X_arr = np.ascontiguousarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] != N:
        raise ValueError(f"X must have shape (N={N}, F), got {X_arr.shape}.")
    cw_arr: np.ndarray | None = None
    if col_weights is not None:
        cw_arr = np.ascontiguousarray(col_weights, dtype=np.float64).reshape(-1)
        if cw_arr.shape != (N,):
            raise ValueError(f"col_weights length ({cw_arr.shape[0]}) must match N={N}.")

    backend = _select_backend(use_gpu)
    if backend == "cupy":
        try:
            gram, xty, row_sums = _csr_gram_accumulate_cupy(data, indices, indptr, shape, X_arr, cw_arr)
            return {"gram": gram, "xty": xty, "row_sums": row_sums, "backend": "cupy"}
        except Exception:
            backend = "cpu"
    elif backend == "torch":
        try:
            gram, xty, row_sums = _csr_gram_accumulate_torch(data, indices, indptr, shape, X_arr, cw_arr)
            return {"gram": gram, "xty": xty, "row_sums": row_sums, "backend": "torch"}
        except Exception:
            backend = "cpu"

    gram, xty, row_sums = _csr_gram_accumulate_cpu(data, indices, indptr, shape, X_arr, cw_arr)
    return {"gram": gram, "xty": xty, "row_sums": row_sums, "backend": "cpu"}


# ---------------------------------------------------------------------------
# 2. Nuisance-Projected Matern (nu=3/2) Spectral Basis (Exact / Nystrom)
# ---------------------------------------------------------------------------


def _select_nondegenerate_rank(evals: np.ndarray, r_target: int, avail: int) -> int:
    pos = evals > 1e-12 * max(float(evals[0]) if evals.size > 0 else 0.0, 1e-30)
    n_pos = int(np.sum(pos))
    r_eff = min(int(r_target), n_pos)
    while r_eff > 1 and r_eff < n_pos and (
        abs(float(evals[r_eff - 1]) - float(evals[r_eff]))
        <= 1e-8 * max(float(evals[r_eff - 1]), 1e-30)
    ):
        r_eff -= 1
    if r_eff == 1 and n_pos > 1 and (
        abs(float(evals[0]) - float(evals[1])) <= 1e-8 * max(float(evals[0]), 1e-30)
    ):
        while r_eff < n_pos and (avail - r_eff) > 6 and (
            abs(float(evals[r_eff - 1]) - float(evals[r_eff]))
            <= 1e-8 * max(float(evals[r_eff - 1]), 1e-30)
        ):
            r_eff += 1
    return r_eff


def _matern_eigh_cpu(
    arr_c: np.ndarray,
    Q0_c: np.ndarray,
    ell: float,
    r_target: int,
    nystrom_threshold: int,
    nystrom_landmarks: int | None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    N = arr_c.shape[0]
    avail = N - Q0_c.shape[1]
    c2 = np.sum(arr_c * arr_c, axis=1)
    s3 = _SQRT3 / max(ell, 1e-12)

    if N <= int(nystrom_threshold):
        d = np.sqrt(np.maximum(c2[:, None] + c2[None, :] - 2.0 * (arr_c @ arr_c.T), 0.0))
        K = (1.0 + s3 * d) * np.exp(-s3 * d)
        Kt = K - Q0_c @ (Q0_c.T @ K)
        Kt = Kt - (Kt @ Q0_c) @ Q0_c.T
        Kt = 0.5 * (Kt + Kt.T)
        evals, evecs = np.linalg.eigh(Kt)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]
        r_eff = _select_nondegenerate_rank(evals, r_target, avail)
        U = evecs[:, :r_eff].copy()
        lam = evals[:r_eff].copy()
        used_nystrom = False
    else:
        L = (
            min(N, int(nystrom_landmarks))
            if nystrom_landmarks is not None
            else min(N, max(2 * r_target, 256))
        )
        from .plugins.spatial import _select_radial_shell_landmarks

        lm_idx = _select_radial_shell_landmarks(arr_c, np.sum(arr_c * arr_c, axis=1), L)
        cL = arr_c[lm_idx]
        cL2 = c2[lm_idx]
        dNL = np.sqrt(np.maximum(c2[:, None] + cL2[None, :] - 2.0 * (arr_c @ cL.T), 0.0))
        K_NL = (1.0 + s3 * dNL) * np.exp(-s3 * dNL)
        K_LL = 0.5 * (K_NL[lm_idx, :] + K_NL[lm_idx, :].T)
        evL, vecL = np.linalg.eigh(K_LL)
        keepL = evL > 1e-10 * max(float(evL[-1]), 1e-30)
        F_mat = K_NL @ (vecL[:, keepL] / np.sqrt(evL[keepL])[None, :])
        Ft = F_mat - Q0_c @ (Q0_c.T @ F_mat)
        U_svd, s_svd, _ = np.linalg.svd(Ft, full_matrices=False)
        lam_all = s_svd * s_svd
        r_eff = _select_nondegenerate_rank(lam_all, r_target, avail)
        U = U_svd[:, :r_eff].copy()
        lam = lam_all[:r_eff].copy()
        used_nystrom = True

    if U.shape[1] > 0:
        U = U - Q0_c @ (Q0_c.T @ U)
        U, _ = np.linalg.qr(U, mode="reduced")
        lam = lam[: U.shape[1]]
    return np.ascontiguousarray(U, dtype=np.float64), np.ascontiguousarray(lam, dtype=np.float64), used_nystrom


def _matern_eigh_cupy(
    arr_c: np.ndarray,
    Q0_c: np.ndarray,
    ell: float,
    r_target: int,
    nystrom_threshold: int,
    nystrom_landmarks: int | None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    cp = importlib.import_module("cupy")
    N = arr_c.shape[0]
    avail = N - Q0_c.shape[1]
    s3 = _SQRT3 / max(ell, 1e-12)
    A = cp.asarray(arr_c, dtype=cp.float64)
    Q0_g = cp.asarray(Q0_c, dtype=cp.float64)
    c2 = cp.sum(A * A, axis=1)

    if N <= int(nystrom_threshold):
        d = cp.sqrt(cp.maximum(c2[:, None] + c2[None, :] - 2.0 * (A @ A.T), 0.0))
        K = (1.0 + s3 * d) * cp.exp(-s3 * d)
        Kt = K - Q0_g @ (Q0_g.T @ K)
        Kt = Kt - (Kt @ Q0_g) @ Q0_g.T
        Kt = 0.5 * (Kt + Kt.T)
        evals_g, evecs_g = cp.linalg.eigh(Kt)
        evals = cp.asnumpy(evals_g)[::-1].copy()
        evecs_rev = evecs_g[:, ::-1]
        r_eff = _select_nondegenerate_rank(evals, r_target, avail)
        U_g = evecs_rev[:, :r_eff]
        lam = evals[:r_eff].copy()
        used_nystrom = False
    else:
        L = (
            min(N, int(nystrom_landmarks))
            if nystrom_landmarks is not None
            else min(N, max(2 * r_target, 256))
        )
        from .plugins.spatial import _select_radial_shell_landmarks

        lm_idx = _select_radial_shell_landmarks(arr_c, np.sum(arr_c * arr_c, axis=1), L)
        lm_g = cp.asarray(lm_idx, dtype=cp.int64)
        cL = A[lm_g]
        cL2 = c2[lm_g]
        dNL = cp.sqrt(cp.maximum(c2[:, None] + cL2[None, :] - 2.0 * (A @ cL.T), 0.0))
        K_NL = (1.0 + s3 * dNL) * cp.exp(-s3 * dNL)
        K_LL = 0.5 * (K_NL[lm_g, :] + K_NL[lm_g, :].T)
        evL, vecL = cp.linalg.eigh(K_LL)
        keepL = evL > 1e-10 * max(float(cp.asnumpy(evL[-1])), 1e-30)
        F_mat = K_NL @ (vecL[:, keepL] / cp.sqrt(evL[keepL])[None, :])
        Ft = F_mat - Q0_g @ (Q0_g.T @ F_mat)
        U_svd, s_svd, _ = cp.linalg.svd(Ft, full_matrices=False)
        lam_all = cp.asnumpy(s_svd * s_svd)
        r_eff = _select_nondegenerate_rank(lam_all, r_target, avail)
        U_g = U_svd[:, :r_eff]
        lam = lam_all[:r_eff].copy()
        used_nystrom = True

    if U_g.shape[1] > 0:
        U_g = U_g - Q0_g @ (Q0_g.T @ U_g)
        U_g, _ = cp.linalg.qr(U_g, mode="reduced")
        lam = lam[: U_g.shape[1]]
    return (
        np.ascontiguousarray(cp.asnumpy(U_g), dtype=np.float64),
        np.ascontiguousarray(lam, dtype=np.float64),
        used_nystrom,
    )


def _matern_eigh_torch(
    arr_c: np.ndarray,
    Q0_c: np.ndarray,
    ell: float,
    r_target: int,
    nystrom_threshold: int,
    nystrom_landmarks: int | None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    torch = importlib.import_module("torch")
    dev = torch.device("cuda:0")
    N = arr_c.shape[0]
    avail = N - Q0_c.shape[1]
    s3 = _SQRT3 / max(ell, 1e-12)
    A = torch.as_tensor(arr_c, dtype=torch.float64, device=dev)
    Q0_t = torch.as_tensor(Q0_c, dtype=torch.float64, device=dev)
    c2 = torch.sum(A * A, dim=1)

    if N <= int(nystrom_threshold):
        d = torch.sqrt(torch.clamp(c2.unsqueeze(1) + c2.unsqueeze(0) - 2.0 * (A @ A.T), min=0.0))
        K = (1.0 + s3 * d) * torch.exp(-s3 * d)
        Kt = K - Q0_t @ (Q0_t.T @ K)
        Kt = Kt - (Kt @ Q0_t) @ Q0_t.T
        Kt = 0.5 * (Kt + Kt.T)
        evals_t, evecs_t = torch.linalg.eigh(Kt)
        evals = evals_t.cpu().numpy()[::-1].copy()
        r_eff = _select_nondegenerate_rank(evals, r_target, avail)
        U_t = torch.flip(evecs_t, dims=[1])[:, :r_eff]
        lam = evals[:r_eff].copy()
        used_nystrom = False
    else:
        L = (
            min(N, int(nystrom_landmarks))
            if nystrom_landmarks is not None
            else min(N, max(2 * r_target, 256))
        )
        from .plugins.spatial import _select_radial_shell_landmarks

        lm_idx = _select_radial_shell_landmarks(arr_c, np.sum(arr_c * arr_c, axis=1), L)
        lm_t = torch.as_tensor(lm_idx, dtype=torch.int64, device=dev)
        cL = A[lm_t]
        cL2 = c2[lm_t]
        dNL = torch.sqrt(torch.clamp(c2.unsqueeze(1) + cL2.unsqueeze(0) - 2.0 * (A @ cL.T), min=0.0))
        K_NL = (1.0 + s3 * dNL) * torch.exp(-s3 * dNL)
        K_LL = 0.5 * (K_NL[lm_t, :] + K_NL[lm_t, :].T)
        evL, vecL = torch.linalg.eigh(K_LL)
        keepL = evL > 1e-10 * max(float(evL[-1].item()), 1e-30)
        F_mat = K_NL @ (vecL[:, keepL] / torch.sqrt(evL[keepL]).unsqueeze(0))
        Ft = F_mat - Q0_t @ (Q0_t.T @ F_mat)
        U_svd, s_svd, _ = torch.linalg.svd(Ft, full_matrices=False)
        lam_all = (s_svd * s_svd).cpu().numpy()
        r_eff = _select_nondegenerate_rank(lam_all, r_target, avail)
        U_t = U_svd[:, :r_eff]
        lam = lam_all[:r_eff].copy()
        used_nystrom = True

    if U_t.shape[1] > 0:
        U_t = U_t - Q0_t @ (Q0_t.T @ U_t)
        U_t, _ = torch.linalg.qr(U_t, mode="reduced")
        lam = lam[: U_t.shape[1]]
    return (
        np.ascontiguousarray(U_t.cpu().numpy(), dtype=np.float64),
        np.ascontiguousarray(lam, dtype=np.float64),
        used_nystrom,
    )


def gpu_nystrom_matern_eigh(
    coords: np.ndarray,
    Q0: np.ndarray,
    *,
    max_rank: int = 128,
    length_scale: float | None = None,
    length_scale_mult: float = 4.0,
    nystrom_threshold: int = 1500,
    nystrom_landmarks: int | None = None,
    use_gpu: bool | None = None,
) -> dict[str, Any]:
    """Compute top-R positive eigenpairs of the nuisance-projected Matern (nu=3/2) kernel.

    Matches ``quickmaffs.plugins.spatial.build_matern32_spectral_basis`` in IEEE-754 float64
    with optional GPU acceleration (CuPy / PyTorch CUDA >= sm_70) and transparent CPU fallback.
    """
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"coords must be 2-D of shape (N, D>=2), got {arr.shape}.")
    N = arr.shape[0]
    Q0_c = np.asarray(Q0, dtype=np.float64)
    if Q0_c.ndim == 1:
        Q0_c = Q0_c.reshape(N, 1)
    if Q0_c.ndim != 2 or Q0_c.shape[0] != N:
        raise ValueError(f"Q0 must have shape (N={N}, r), got {Q0_c.shape}.")
    avail = N - Q0_c.shape[1]
    if avail < 8:
        raise ValueError(
            f"Insufficient residual spots ({avail}) to build Matern spectral basis (need >= 8)."
        )

    r_target = min(int(max_rank), max(1, avail - 6))
    if length_scale is None:
        from .plugins.spatial import compute_spot_pitch

        pitch = float(compute_spot_pitch(arr))
        ell = float(length_scale_mult) * pitch
    else:
        ell = float(length_scale)
    if not math.isfinite(ell) or ell <= 0.0:
        raise ValueError(f"Invalid Matern length_scale={ell!r}.")

    arr_c = np.ascontiguousarray(arr - np.mean(arr, axis=0, keepdims=True), dtype=np.float64)
    Q0_c = np.ascontiguousarray(Q0_c, dtype=np.float64)

    backend = _select_backend(use_gpu)
    if backend == "cupy":
        try:
            U, lam, used_nystrom = _matern_eigh_cupy(
                arr_c, Q0_c, ell, r_target, nystrom_threshold, nystrom_landmarks
            )
            return {
                "U": U,
                "eigenvalues": lam,
                "rank": int(U.shape[1]),
                "length_scale": float(ell),
                "used_nystrom": bool(used_nystrom),
                "backend": "cupy",
            }
        except Exception:
            backend = "cpu"
    elif backend == "torch":
        try:
            U, lam, used_nystrom = _matern_eigh_torch(
                arr_c, Q0_c, ell, r_target, nystrom_threshold, nystrom_landmarks
            )
            return {
                "U": U,
                "eigenvalues": lam,
                "rank": int(U.shape[1]),
                "length_scale": float(ell),
                "used_nystrom": bool(used_nystrom),
                "backend": "torch",
            }
        except Exception:
            backend = "cpu"

    U, lam, used_nystrom = _matern_eigh_cpu(
        arr_c, Q0_c, ell, r_target, nystrom_threshold, nystrom_landmarks
    )
    return {
        "U": U,
        "eigenvalues": lam,
        "rank": int(U.shape[1]),
        "length_scale": float(ell),
        "used_nystrom": bool(used_nystrom),
        "backend": "cpu",
    }


# ---------------------------------------------------------------------------
# 3. Batched Closed-Form SVD GCV-Ridge Regression (DGEMM / SVD)
# ---------------------------------------------------------------------------


def _dgemm_ridge_batch_cpu(
    X: np.ndarray,
    Y: np.ndarray,
    lambdas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    N, P = X.shape
    K = Y.shape[1]
    L = lambdas.size
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    r = int(s.size)
    s2 = s * s
    UtY = U.T @ Y  # (r, K)
    # Cancellation-free orthogonal residual decomposition: Y = U (U^T Y) + Y_perp
    Y_perp = Y - U @ UtY
    rss_perp = np.sum(Y_perp * Y_perp, axis=0)  # (K,)

    coefs = np.empty((L, P, K), dtype=np.float64)
    gcv = np.empty((L, K), dtype=np.float64)
    df_eff = np.empty(L, dtype=np.float64)

    V = Vt.T
    for l_idx in range(L):
        lam = float(lambdas[l_idx])
        denom = s2 + lam
        filt = s / denom
        shrink = s2 / denom
        resid_filt = lam / denom
        coefs[l_idx] = V @ (filt[:, None] * UtY)
        # Pure sum of non-negative squares (zero subtraction cancellation as lam -> 0)
        in_subspace = resid_filt[:, None] * UtY
        rss = rss_perp + np.sum(in_subspace * in_subspace, axis=0)
        df_l = float(np.sum(shrink))
        df_eff[l_idx] = df_l
        # Cancellation-free 1 - df_eff / N = ((N - r) + sum(lam / (s^2 + lam))) / N
        denom_gcv = max((float(N - r) + float(np.sum(resid_filt))) / float(N), 1e-12)
        gcv[l_idx] = (rss / float(N)) / (denom_gcv * denom_gcv)

    best_idx = np.argmin(gcv, axis=0).astype(np.int64)
    return coefs, gcv, df_eff, best_idx


def _dgemm_ridge_batch_cupy(
    X: np.ndarray,
    Y: np.ndarray,
    lambdas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cp = importlib.import_module("cupy")
    N, P = X.shape
    K = Y.shape[1]
    L = lambdas.size
    X_g = cp.asarray(X, dtype=cp.float64)
    Y_g = cp.asarray(Y, dtype=cp.float64)
    U, s, Vt = cp.linalg.svd(X_g, full_matrices=False)
    r = int(s.size)
    s2 = s * s
    UtY = U.T @ Y_g
    Y_perp = Y_g - U @ UtY
    rss_perp = cp.sum(Y_perp * Y_perp, axis=0)
    V = Vt.T

    coefs = cp.empty((L, P, K), dtype=cp.float64)
    gcv = cp.empty((L, K), dtype=cp.float64)
    df_eff = cp.empty(L, dtype=cp.float64)

    for l_idx in range(L):
        lam = float(lambdas[l_idx])
        denom = s2 + lam
        filt = s / denom
        shrink = s2 / denom
        resid_filt = lam / denom
        coefs[l_idx] = V @ (filt[:, None] * UtY)
        in_subspace = resid_filt[:, None] * UtY
        rss = rss_perp + cp.sum(in_subspace * in_subspace, axis=0)
        df_l = cp.sum(shrink)
        df_eff[l_idx] = df_l
        denom_gcv = cp.maximum((float(N - r) + cp.sum(resid_filt)) / float(N), 1e-12)
        gcv[l_idx] = (rss / float(N)) / (denom_gcv * denom_gcv)

    best_idx = cp.argmin(gcv, axis=0).astype(cp.int64)
    return (
        np.ascontiguousarray(cp.asnumpy(coefs), dtype=np.float64),
        np.ascontiguousarray(cp.asnumpy(gcv), dtype=np.float64),
        np.ascontiguousarray(cp.asnumpy(df_eff), dtype=np.float64),
        np.ascontiguousarray(cp.asnumpy(best_idx), dtype=np.int64),
    )


def _dgemm_ridge_batch_torch(
    X: np.ndarray,
    Y: np.ndarray,
    lambdas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    torch = importlib.import_module("torch")
    dev = torch.device("cuda:0")
    N, P = X.shape
    K = Y.shape[1]
    L = lambdas.size
    X_t = torch.as_tensor(X, dtype=torch.float64, device=dev)
    Y_t = torch.as_tensor(Y, dtype=torch.float64, device=dev)
    U, s, Vt = torch.linalg.svd(X_t, full_matrices=False)
    r = int(s.numel())
    s2 = s * s
    UtY = U.T @ Y_t
    Y_perp = Y_t - U @ UtY
    rss_perp = torch.sum(Y_perp * Y_perp, dim=0)
    V = Vt.T

    coefs = torch.empty((L, P, K), dtype=torch.float64, device=dev)
    gcv = torch.empty((L, K), dtype=torch.float64, device=dev)
    df_eff = torch.empty(L, dtype=torch.float64, device=dev)

    for l_idx in range(L):
        lam = float(lambdas[l_idx])
        denom = s2 + lam
        filt = s / denom
        shrink = s2 / denom
        resid_filt = lam / denom
        coefs[l_idx] = V @ (filt.unsqueeze(1) * UtY)
        in_subspace = resid_filt.unsqueeze(1) * UtY
        rss = rss_perp + torch.sum(in_subspace * in_subspace, dim=0)
        df_l = torch.sum(shrink)
        df_eff[l_idx] = df_l
        denom_gcv = torch.clamp((float(N - r) + torch.sum(resid_filt)) / float(N), min=1e-12)
        gcv[l_idx] = (rss / float(N)) / (denom_gcv * denom_gcv)

    best_idx = torch.argmin(gcv, dim=0).to(torch.int64)
    return (
        np.ascontiguousarray(coefs.cpu().numpy(), dtype=np.float64),
        np.ascontiguousarray(gcv.cpu().numpy(), dtype=np.float64),
        np.ascontiguousarray(df_eff.cpu().numpy(), dtype=np.float64),
        np.ascontiguousarray(best_idx.cpu().numpy(), dtype=np.int64),
    )


def gpu_dgemm_ridge_batch(
    X: np.ndarray,
    Y: np.ndarray,
    lambdas: np.ndarray | list[float] | tuple[float, ...],
    *,
    use_gpu: bool | None = None,
) -> dict[str, Any]:
    """Solve batched multi-target Ridge regression across penalty grid ``lambdas`` with GCV.

    Computes ``B_l = (X^T X + lam_l I_P)^{-1} X^T Y`` for every ``lam_l`` in ``lambdas``
    together with closed-form GCV scores and per-target optimal penalty indices.
    Uses IEEE-754 float64 GPU acceleration when available (>= sm_70) with transparent
    CPU NumPy/BLAS fallback.
    """
    X_arr = np.ascontiguousarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] < 1 or X_arr.shape[1] < 1:
        raise ValueError(f"X must be a non-empty 2-D matrix (N, P), got {X_arr.shape}.")
    Y_raw = np.asarray(Y, dtype=np.float64)
    was_1d = Y_raw.ndim == 1
    Y_arr = np.ascontiguousarray(Y_raw[:, None] if was_1d else Y_raw, dtype=np.float64)
    if Y_arr.ndim != 2 or Y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError(f"Y must have shape (N={X_arr.shape[0]}, K) or (N,), got {Y_raw.shape}.")
    lam_arr = np.ascontiguousarray(lambdas, dtype=np.float64).reshape(-1)
    if lam_arr.size < 1 or not np.all(np.isfinite(lam_arr)) or np.any(lam_arr <= 0.0):
        raise ValueError("lambdas must be a non-empty 1-D sequence of strictly positive finite floats.")

    backend = _select_backend(use_gpu)
    used_backend = "cpu"
    if backend == "cupy":
        try:
            coefs, gcv, df_eff, best_idx = _dgemm_ridge_batch_cupy(X_arr, Y_arr, lam_arr)
            used_backend = "cupy"
        except Exception:
            coefs, gcv, df_eff, best_idx = _dgemm_ridge_batch_cpu(X_arr, Y_arr, lam_arr)
    elif backend == "torch":
        try:
            coefs, gcv, df_eff, best_idx = _dgemm_ridge_batch_torch(X_arr, Y_arr, lam_arr)
            used_backend = "torch"
        except Exception:
            coefs, gcv, df_eff, best_idx = _dgemm_ridge_batch_cpu(X_arr, Y_arr, lam_arr)
    else:
        coefs, gcv, df_eff, best_idx = _dgemm_ridge_batch_cpu(X_arr, Y_arr, lam_arr)

    best_coef = np.stack([coefs[best_idx[k], :, k] for k in range(Y_arr.shape[1])], axis=1)
    if was_1d:
        return {
            "coef_grid": coefs[:, :, 0],
            "best_coef": best_coef[:, 0],
            "gcv": gcv[:, 0],
            "df_eff": df_eff,
            "best_lambda_idx": int(best_idx[0]),
            "best_lambda": float(lam_arr[best_idx[0]]),
            "lambdas": lam_arr,
            "backend": used_backend,
        }
    return {
        "coef_grid": coefs,
        "best_coef": best_coef,
        "gcv": gcv,
        "df_eff": df_eff,
        "best_lambda_idx": best_idx,
        "best_lambda": lam_arr[best_idx],
        "lambdas": lam_arr,
        "backend": used_backend,
    }
