"""Numerical transformations shared by design-based analyses."""
import numpy as np


def intercept_weights(X):
    """Find u with X u = 1, using dependencies among scaled row differences."""
    n, f = X.shape
    if not n:
        return None
    delta = X - X[0]
    peaks = np.max(np.abs(delta), axis=0)
    constants = np.flatnonzero((peaks == 0) & (X[0] != 0))
    if constants.size:
        u = np.zeros(f)
        u[constants[0]] = 1 / X[0, constants[0]]
        return u
    # A partition of indicators gives exact coefficients even when unrelated
    # columns have enormous origins. Try it before numerical nullspace recovery.
    covered = np.zeros(n, dtype=bool)
    partition = np.zeros(f)
    for j, column in enumerate(X.T):
        active = column != 0
        if active.any() and not covered[active].any() and np.ptp(column[active]) == 0:
            partition[j] = 1. / column[active][0]
            covered |= active
    if covered.all():
        return partition
    # Eliminate scaled row differences, choosing the largest residual row
    # as each pivot. Prefer well-centered columns to keep large nuisance
    # origins out of a dependency whenever a smaller basis suffices.
    basis = []
    tol = np.finfo(float).eps * max(n, f)
    active = np.flatnonzero(peaks)
    for j in active[np.argsort(abs(X[0, active]) / peaks[active], kind="stable")]:
        v = delta[:, j] / peaks[j]
        u = np.zeros(f)
        u[j] = 1.
        for pivot, q, b in basis:
            multiple = v[pivot]
            v -= multiple * q
            u -= multiple * b
        pivot = int(np.argmax(abs(v)))
        if abs(v[pivot]) > tol:
            basis.append((pivot, v / v[pivot], u / v[pivot]))
            continue
        u /= np.where(peaks > 0, peaks, 1)
        level = X[0] @ u
        if level:
            u /= level
            if np.max(np.abs(X @ u - 1)) <= 1e-10:
                return u
    return None


def explicit_intercept(X, contrast):
    """Replace one column by X u = 1. Return the dual contrast and inverse map."""
    if np.any((X == X[0]).all(axis=0) & (X[0] != 0)):
        return X, contrast, None
    u = intercept_weights(X)
    if u is None:
        return X, contrast, None
    k = int(np.argmax(abs(u)))
    X, contrast = X.copy(), contrast.copy()
    X[:, k] = 1.
    contrast[k] = contrast @ u
    return X, contrast, (k, u)


def exclusive_levels(left, right):
    """Return (reference, active) levels for disjoint two-level indicators."""
    a, b = np.unique(left), np.unique(right)
    if a.size != 2 or b.size != 2:
        return
    for base_a in a:
        for base_b in b:
            if not np.any((left != base_a) & (right != base_b)):
                yield ((base_a, a[a != base_a][0]), (base_b, b[b != base_b][0]))


def _scaled_norm(v: np.ndarray) -> float:
    """Overflow/underflow-safe Euclidean norm of a 1D float array."""
    if v.size == 0:
        return 0.0
    peak = float(np.max(np.abs(v)))
    if peak == 0.0 or not np.isfinite(peak):
        return peak
    return peak * float(np.linalg.norm(v / peak))


def reduce_observed_design(x, contrast, scale, shift, intercept):
    """Find independent covered columns and original-coordinate null directions.

    Pure-NumPy column-pivoted 2-pass modified Gram-Schmidt matching C++
    ``observed_basis`` (zero SciPy dependency) with componentwise backward-error
    estimability checks and overflow/underflow-safe normalization.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    c_arr = np.asarray(contrast, dtype=np.float64)
    scale_arr = np.asarray(scale, dtype=np.float64)
    shift_arr = np.asarray(shift, dtype=np.float64)
    intercept_arr = np.asarray(intercept, dtype=np.float64)
    n, f = x_arr.shape
    if n == 0 or f == 0:
        return np.arange(f, dtype=np.intp), False, np.zeros((f, 0), dtype=np.float64)

    columns: list[np.ndarray] = []
    coefficients: list[np.ndarray] = []
    residuals = x_arr.copy()
    remaining = list(range(f))
    dropped: list[int] = []
    null_vecs: list[np.ndarray] = []
    estimable = True
    eps_f = np.finfo(float).eps
    tol = eps_f * max(n, f) * np.sqrt(float(n))
    eps_mgs = 1024.0 * eps_f * np.sqrt(float(max(n, 1)))
    c_max = float(np.max(np.abs(c_arr))) if c_arr.size else 0.0
    c_unit = (c_arr / c_max) if (c_max > 0.0 and np.isfinite(c_max)) else None

    while remaining:
        energies = np.sum(residuals[:, remaining] ** 2, axis=0)
        j = remaining.pop(int(np.argmax(energies)))
        v = x_arr[:, j].copy()
        b = np.zeros(f, dtype=np.float64)
        err_b = np.zeros(f, dtype=np.float64)
        b[j] = 1.0
        for _ in range(2):
            for q_k, coef_k in zip(columns, coefficients):
                v_norm = _scaled_norm(v)
                a = float(q_k @ v)
                step_err = eps_mgs * v_norm
                v -= a * q_k
                abs_ck = np.abs(coef_k)
                err_b += (step_err + eps_mgs * abs(a)) * abs_ck
                b -= a * coef_k
        norm = _scaled_norm(v)
        if norm > tol:
            v /= norm
            b /= norm
            if remaining:
                proj = v @ residuals[:, remaining]
                residuals[:, remaining] -= np.outer(v, proj)
            columns.append(v)
            coefficients.append(b)
            continue

        dropped.append(j)
        if c_unit is not None:
            err = float(b @ c_unit)
            bound = float(np.sum((1e-8 * np.abs(b) + err_b) * np.abs(c_unit)))
            estimable &= abs(err) <= bound
        elif not np.isfinite(c_max):
            estimable = False
        b = b / scale_arr
        b = b - intercept_arr * float(b @ shift_arr)
        for _ in range(2):
            for nv in null_vecs:
                b = b - float(nv @ b) * nv
        b_peak = float(np.max(np.abs(b)))
        if b_peak > 0.0 and np.isfinite(b_peak):
            b_scaled = b / b_peak
            b_n = float(np.linalg.norm(b_scaled))
            if b_n > 0.0:
                null_vecs.append(b_scaled / b_n)

    drop = np.asarray(dropped, dtype=np.intp)
    null = np.column_stack(null_vecs) if null_vecs else np.zeros((f, 0), dtype=np.float64)
    return drop, bool(estimable and len(columns) > 0), null


def binary_contrast_arm(x, contrast):
    """Find a binary predictor a in col(X) for which c.T beta_a equals one."""
    u, d, vt = np.linalg.svd(x, full_matrices=False)
    keep = d > d.max(initial=0.) * max(x.shape) * np.finfo(float).eps
    u, v = u[:, keep], vt[keep]
    c = v @ contrast
    if not np.allclose(v.T @ c, contrast, atol=1e-8*np.max(abs(contrast)), rtol=0):
        return None
    w = u @ (c / d[keep])
    w2 = w @ w
    if not w2 or not np.isfinite(w2):
        return None
    for threshold in ((w.min()+w.max())/2, 0., np.median(w), w.mean()):
        arm = (w > threshold).astype(float)
        for _ in range(8):
            if not np.ptp(arm):
                break
            projected = u @ (u.T @ arm) + w * ((1. - w @ arm) / w2)
            if np.max(abs(projected-arm)) < 1e-5 and abs(w @ arm-1.) < 1e-5:
                return arm
            nxt = (projected >= .5).astype(float)
            if np.array_equal(nxt, arm):
                break
            arm = nxt
    return None


def empty_arm_direction(q, positive):
    """Return a nonnegative direction in col(q) supported on zero-count rows."""
    if positive.all():
        return None
    # The right null space of the positive rows gives predictions that leave
    # all positive counts unchanged. Project the zero-row indicator onto it.
    _, s, vt = np.linalg.svd(q[positive], full_matrices=False)
    rows = vt[s > 1e-10]
    if len(rows) == q.shape[1]:
        return None
    b = q[~positive].sum(axis=0)
    b -= rows.T @ (rows @ b)
    direction = q @ b
    peak = direction.max(initial=0.)
    if peak > 1e-9 and direction.min(initial=0.) >= -1e-8*peak:
        return direction
    return None


def unbounded_contrast(q, positive, contrast):
    """Test whether the signed contrast lies outside the polar separating cone."""
    if positive.all():
        return False
    xp = q[positive]
    _, s, vt = np.linalg.svd(xp, full_matrices=len(xp) < q.shape[1])
    null = vt[s.size - np.count_nonzero(s <= np.finfo(float).eps * max(q.shape)):]
    goal = null @ contrast
    norm = np.linalg.norm(goal)
    if norm <= 1e-10 * np.linalg.norm(contrast):
        return False
    rays = np.unique(q[~positive] @ null.T, axis=0)
    norms = np.linalg.norm(rays, axis=1)
    active = norms > np.finfo(float).eps * max(q.shape)
    if not active.any():
        return True
    a = (rays[active] / norms[active, None]).T
    goal /= norm
    # The residual of projection onto the cone is itself a separating witness.
    # Active-set NNLS. Only the active rays enter a least-squares solve.
    weights = np.zeros(a.shape[1])
    passive = np.zeros(a.shape[1], dtype=bool)
    tol = np.finfo(float).eps * max(a.shape)
    for _ in range(3 * len(weights)):
        residual = goal - a @ weights
        gradient = np.where(passive, -np.inf, a.T @ residual)
        j = np.argmax(gradient)
        if gradient[j] <= tol:
            return np.linalg.norm(residual) > 1e-8
        passive[j] = True
        while passive.any():
            trial = np.zeros_like(weights)
            trial[passive] = np.linalg.lstsq(a[:, passive], goal, rcond=None)[0]
            blocked = passive & (trial <= 0)
            if not blocked.any():
                weights = trial
                break
            fraction = np.divide(weights[blocked], weights[blocked] - trial[blocked],
                                 out=np.zeros(blocked.sum()), where=weights[blocked] != trial[blocked])
            weights += fraction.min() * (trial - weights)
            passive &= weights > tol
            weights[~passive] = 0.
    # Even in a degenerate active set, only accept a verified primal witness.
    residual = goal - a @ weights
    return goal @ residual > 1e-8 and np.max(a.T @ residual) <= 1e-10


def predictor_basis(x):
    """Reorthogonalized QR, retaining identical rows and padding aliases with zeros.

    Q has unit RMS columns. The columns of the coefficient map express Q in X.
    """
    n, f = x.shape
    q = np.zeros_like(x)
    transform = np.zeros((f, f))
    residuals = x.copy()
    remaining = list(range(f))
    basis = []
    for _ in range(f):
        energies = np.sum(residuals[:, remaining]**2, axis=0)
        j = remaining.pop(int(np.argmax(energies)))
        v = x[:, j].copy()
        b = np.zeros(f)
        b[j] = 1.
        for _ in range(2):
            for k in basis:
                projection = (q[:, k] @ v) / n
                v -= q[:, k] * projection
                b -= transform[:, k] * projection
        rms = np.linalg.norm(v) / np.sqrt(n)
        if rms > np.finfo(float).eps * max(n, f):
            q[:, j] = v / rms
            transform[:, j] = b / rms
            basis.append(j)
            if remaining:
                residuals[:, remaining] -= np.outer(q[:, j], q[:, j] @ residuals[:, remaining] / n)
    return q, transform
