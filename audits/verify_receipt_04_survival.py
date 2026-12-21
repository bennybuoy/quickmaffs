"""Method Receipt 04 Standalone Textbook Verification Script (Zero SciPy).

Independently verifies QuickMAFFS v4.0 Mundlak within-between penalized Laplace
hospital-frailty Cox + 2-df crossing-hazard HTZ CR2 (`run_survival_mundlak_frailty_cr2`),
the native C++17 OpenMP + FMV engine (`libquickmaffs_survival.so`), and Spec 07.4
`el_spa_cr2` against independent pure-NumPy textbook reference implementations:
  1. Constant-matched Laplace marginal profile log-likelihood continuity at tau^2 -> 0+.
  2. Exact (< 1e-12) parity of O(N + H^2) Fubini cached algebra vs explicit O(M N H)
     event-loop reference on (U_W_prof, I_prof, beta_W, V_CR2, eta_raw, F_2df, p_2df).
  3. Exact (< 1e-12) invariance to arbitrary additive hospital expression offsets Delta_{h,g}
     and strictly increasing time-axis transformations t -> phi(t).
  4. Isolated Layer 2 FeatureMathReceipt replay verification (`verify_receipt_replay`).
  5. Exact (< 1e-12) parity of native C++17 OpenMP + FMV Stage A/B polish and end-to-end
     `backend="native"` vs pure-Python `backend="python"` (1-df and 2-df, tau^2>0 and 0).
  6. Exact (< 1e-12) parity of native C++ `quickmaffs_el_spa_cr2_f64` vs independent Spec 07.4
     textbook double-saddlepoint reference, plus Gaussian-limit and scale-invariance proofs.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.modules["scipy"] = None  # Strict zero-SciPy enforcement
import importlib.util as _importlib_util
_QM_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_QM_REPO_ROOT / "native" / "libquickmaffs_core.so").is_file() or _importlib_util.find_spec("quickmaffs") is None:
    if str(_QM_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_QM_REPO_ROOT))

import numpy as np
from quickmaffs._special import f_sf, t_sf_two_sided
from quickmaffs.plugins.survival import (
    _compute_km_crossing_basis,
    _fit_null_cox_laplace_frailty,
    _mundlak_center_winsorize_batch,
    _orthonormalize_covariates,
    el_spa_cr2,
    run_survival_mundlak_frailty_cr2,
)
from quickmaffs.receipts import generate_feature_receipt, verify_receipt_replay
from quickmaffs.survival_backend import has_survival_native, survival_native_isa


def ref_uncached_event_loop(
    E: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    h_codes: np.ndarray,
    Q_z: np.ndarray,
    gam: np.ndarray,
    u_hat: np.ndarray,
    tau2: float,
):
    """Explicit uncached O(M N H) textbook event-loop reference for Spec 04.2.1 - 04.2.3."""
    G, N = E.shape
    H = int(np.max(h_codes)) + 1
    r = Q_z.shape[1]
    ev_times = np.unique(time[event == 1])
    M = ev_times.size
    d_m = np.array([np.sum((event == 1) & (time == tm)) for tm in ev_times], dtype=float)
    n_m = np.array([np.sum(time >= tm) for tm in ev_times], dtype=float)
    s_km = np.concatenate(([1.0], np.cumprod(1.0 - d_m / n_m)[:-1]))
    s_bar = float(np.dot(d_m, s_km) / np.sum(d_m))
    g_m = (s_km - s_bar) / math.sqrt(float(np.dot(d_m, (s_km - s_bar) ** 2) / np.sum(d_m)))

    eta0 = (Q_z @ gam if r > 0 else np.zeros(N, dtype=float)) + (u_hat[h_codes] if tau2 > 0.0 else 0.0)
    w = np.exp(eta0)
    S0 = np.array([np.sum(w[time >= tm]) for tm in ev_times])
    dH0 = d_m / S0
    Pi = np.zeros((M, H))
    Zbar = np.zeros((M, r))
    for m, tm in enumerate(ev_times):
        R = time >= tm
        for h in range(H):
            Pi[m, h] = np.sum(w[R & (h_codes == h)]) / S0[m]
        if r > 0:
            Zbar[m] = (w[R] @ Q_z[R]) / S0[m]

    # Explicit null Hessians & constant-matched Laplace log-likelihood
    I_zz = np.zeros((r, r))
    I_uu = np.zeros((H, H))
    I_uz = np.zeros((H, r))
    for m, tm in enumerate(ev_times):
        R = time >= tm
        p_i = np.where(R, w / S0[m], 0.0)
        if r > 0:
            dz = Q_z - Zbar[m]
            I_zz += d_m[m] * ((dz.T * p_i) @ dz)
            for h in range(H):
                I_uz[h] += d_m[m] * np.sum(p_i[h_codes == h, None] * dz[h_codes == h], axis=0)
        I_uu += d_m[m] * (np.diag(Pi[m]) - np.outer(Pi[m], Pi[m]))
    ll_cox = float(np.dot(event, eta0) - np.dot(d_m, np.log(S0)))
    ll_pen = ll_cox - (0.5 / tau2 * float(np.dot(u_hat, u_hat)) if tau2 > 0.0 else 0.0)
    I_zz_inv = np.linalg.pinv(I_zz, rcond=1e-12, hermitian=True) if r > 0 else np.zeros((0, 0))
    I_uu_tilde = I_uu - (I_uz @ I_zz_inv @ I_uz.T if r > 0 else 0.0)
    ld_z = float(np.sum(np.log(np.linalg.eigvalsh(I_zz)))) if r > 0 else 0.0
    ld_u = (
        float(np.sum(np.log1p(tau2 * np.maximum(np.linalg.eigvalsh(0.5 * (I_uu_tilde + I_uu_tilde.T)), 0.0))))
        if tau2 > 0.0
        else 0.0
    )
    ll_lap = ll_pen - 0.5 * ld_z - 0.5 * ld_u

    # Explicit per-gene event-loop score, profiled info, hospital Lin-Wei, CR2, and HTZ F_2df
    use_u = tau2 > 0.0
    dim0 = r + (H if use_u else 0)
    K_base = np.zeros((dim0, dim0))
    if r > 0:
        K_base[:r, :r] = I_zz
    if use_u:
        if r > 0:
            K_base[:r, r:] = I_uz.T
            K_base[r:, :r] = I_uz
        K_base[r:, r:] = I_uu + (1.0 / tau2) * np.eye(H)
    U_prof_all, I_prof_all, beta_all, V_cr2_all, eta_all, F_all = (
        np.zeros((G, 2)),
        np.zeros((G, 2, 2)),
        np.zeros((G, 2)),
        np.zeros((G, 2, 2)),
        np.zeros(G),
        np.zeros(G),
    )
    for g in range(G):
        mb_h = np.array([np.mean(E[g, h_codes == h]) for h in range(H)])
        xw = E[g] - mb_h[h_codes]
        xw = xw / np.std(xw, ddof=1)
        mb_c = mb_h - float(np.mean(E[g]))
        mb_c = mb_c / np.max(np.abs(mb_c))
        xb = mb_c[h_codes]

        U_w = np.zeros(2)
        I_ww = np.zeros((2, 2))
        I_wn = np.zeros((2, 1 + dim0))
        I_nn = np.zeros((1 + dim0, 1 + dim0))
        I_nn[1:, 1:] = K_base
        U_nuis = np.zeros(1 + dim0)
        U_h_w = np.zeros((H, 2))
        U_h_n = np.zeros((H, 1 + dim0))
        H_h_ww = np.zeros((H, 2, 2))
        if use_u:
            for h in range(H):
                U_h_n[h, 1 + r + h] -= u_hat[h] / tau2
                U_nuis[1 + r + h] -= u_hat[h] / tau2
        for m, tm in enumerate(ev_times):
            R = time >= tm
            p_i = np.where(R, w / S0[m], 0.0)
            xbar = float(np.dot(p_i, xw))
            xb_bar = float(np.dot(p_i, xb))
            dx = xw - xbar
            dxb = xb - xb_bar
            ev_at_m = (event == 1) & (time == tm)
            gvec = np.array([1.0, g_m[m]])
            U_w += gvec * float(np.sum(dx[ev_at_m]))
            U_nuis[0] += float(np.sum(dxb[ev_at_m]))
            if r > 0:
                U_nuis[1 : 1 + r] += np.sum(Q_z[ev_at_m] - Zbar[m], axis=0)
            if use_u:
                for h in range(H):
                    U_nuis[1 + r + h] += float(np.sum(ev_at_m & (h_codes == h))) - d_m[m] * Pi[m, h]
            I_ww += d_m[m] * float(np.dot(p_i, dx * dx)) * np.outer(gvec, gvec)
            I_nn[0, 0] += d_m[m] * float(np.dot(p_i, dxb * dxb))
            I_wn[:, 0] += gvec * d_m[m] * float(np.dot(p_i, dx * dxb))
            if r > 0:
                dz = Q_z - Zbar[m]
                I_wn[:, 1 : 1 + r] += np.outer(gvec, d_m[m] * ((p_i * dx) @ dz))
                I_nn[0, 1 : 1 + r] += d_m[m] * ((p_i * dxb) @ dz)
                I_nn[1 : 1 + r, 0] = I_nn[0, 1 : 1 + r]
            if use_u:
                for h in range(H):
                    mh_r = p_i[h_codes == h]
                    I_wn[:, 1 + r + h] += gvec * d_m[m] * float(np.sum(mh_r * dx[h_codes == h]))
                    I_nn[0, 1 + r + h] += d_m[m] * float(np.sum(mh_r * dxb[h_codes == h]))
                I_nn[1 + r :, 0] = I_nn[0, 1 + r :]
            for h in range(H):
                ih = h_codes == h
                dm_i = ev_at_m[ih].astype(float) - dH0[m] * np.where(R[ih], w[ih], 0.0)
                U_h_w[h] += gvec * float(np.dot(dm_i, dx[ih]))
                H_h_ww[h] += dH0[m] * float(np.dot(np.where(R[ih], w[ih], 0.0), dx[ih] ** 2)) * np.outer(gvec, gvec)
                U_h_n[h, 0] += float(np.dot(dm_i, dxb[ih]))
                if r > 0:
                    U_h_n[h, 1 : 1 + r] += dm_i @ (Q_z[ih] - Zbar[m])
                if use_u:
                    for hp in range(H):
                        U_h_n[h, 1 + r + hp] += float(np.sum(dm_i * ((1.0 if h == hp else 0.0) - Pi[m, hp])))

        K_n_inv = np.linalg.pinv(I_nn, rcond=1e-12, hermitian=True)
        U_prof = U_w - I_wn @ (K_n_inv @ U_nuis)
        I_prof = 0.5 * ((I_ww - I_wn @ K_n_inv @ I_wn.T) + (I_ww - I_wn @ K_n_inv @ I_wn.T).T)
        bw = np.linalg.solve(I_prof, U_prof)
        U_h_prof = U_h_w - U_h_n @ (K_n_inv @ I_wn.T)

        e_ww, U_ww = np.linalg.eigh(I_ww)
        I_ww_ih = (U_ww * (1.0 / np.sqrt(e_ww))) @ U_ww.T
        e_pr, U_pr = np.linalg.eigh(I_prof)
        I_pr_sq = (U_pr * np.sqrt(e_pr)) @ U_pr.T
        I_pr_ih = (U_pr * (1.0 / np.sqrt(e_pr))) @ U_pr.T
        S_h = np.array([I_ww_ih @ H_h_ww[h] @ I_ww_ih for h in range(H)])
        V_cr2 = np.zeros((2, 2))
        M_h = np.zeros((H, 2, 2))
        for h in range(H):
            es, Us = np.linalg.eigh(S_h[h])
            A_h = (Us * (1.0 / np.sqrt(1.0 - es))) @ Us.T
            M_h[h] = (Us * (es / np.sqrt(1.0 - es))) @ Us.T
            g_fit = I_pr_ih @ U_h_prof[h] - S_h[h] @ (I_pr_sq @ bw)
            e_vec = I_pr_ih @ (A_h @ g_fit)
            V_cr2 += np.outer(e_vec, e_vec)
        frob2 = sum(np.trace(S_h[h]) ** 2 + np.trace(S_h[h] @ S_h[h]) for h in range(H))
        for h in range(H):
            for hp in range(H):
                if h != hp:
                    C = M_h[h] @ M_h[hp]
                    frob2 += np.trace(C) ** 2 + np.trace(C @ C)
        eta = 6.0 / frob2
        F_2df = ((eta - 1.0) / (2.0 * eta)) * float(bw @ np.linalg.solve(V_cr2, bw))
        U_prof_all[g], I_prof_all[g], beta_all[g], V_cr2_all[g], eta_all[g], F_all[g] = (
            U_prof,
            I_prof,
            bw,
            V_cr2,
            eta,
            F_2df,
        )
    return ll_lap, g_m, U_prof_all, I_prof_all, beta_all, V_cr2_all, eta_all, F_all


def ref_textbook_el_spa_cr2_single(
    s: np.ndarray,
    w: np.ndarray,
    v_ref: float | None = None,
    nu_ref: float | None = None,
    c_u: float = 4.0,
) -> float:
    """Independent textbook scalar reference for Spec 07.4 EL-SPA-CR2 (zero quickmaffs_survival calls)."""
    w_pos = np.maximum(w, 0.0)
    w_sum = float(np.sum(w_pos))
    if w_sum <= 0.0:
        return 1.0
    v_mod = 1.0 / w_sum
    d_raw = w_pos / w_sum
    act = d_raw > 1e-8
    if int(np.sum(act)) < 2:
        return 1.0
    d = d_raw[act]
    d = d / float(np.sum(d))
    if float(np.max(d)) >= 0.995:
        return 1.0
    theta = float(np.sum(s))
    e = (s[act] - d * theta) / np.sqrt(np.maximum(1.0 - d, 1e-6))
    v_cr2 = float(np.sum(e * e))
    m = d / np.sqrt(np.maximum(1.0 - d, 1e-6))
    nu_bm = max(1.0, 1.0 / max(float(np.sum(d ** 2) + np.sum(m ** 2) ** 2 - np.sum(m ** 4)), 1e-30))
    vr = v_cr2 if v_ref is None else float(v_ref)
    nr = nu_bm if nu_ref is None else float(nu_ref)
    if vr <= 1e-24 * v_mod or theta == 0.0 or nr <= 0.0:
        return 1.0
    tau = abs(theta) / math.sqrt(vr)
    nu = max(nr, 1.0)
    lam = min(max((nu_bm - 2.0) / (nu_bm + 4.0), 0.0), 1.0)
    if lam <= 1e-12 or tau < 1e-7:
        return float(t_sf_two_sided(tau, nu))
    u_win = np.clip(e / np.sqrt(d * v_cr2), -c_u, c_u) if v_cr2 > 1e-24 * v_mod else np.ones_like(d)
    ss = float(np.sum(d * u_win * u_win))
    u = np.abs(u_win) / math.sqrt(ss) if ss > 1e-12 else np.ones_like(d)

    def cgf(z: float) -> tuple[float, float, float]:
        k0 = 0.5 * (1.0 - lam) * z * z
        k1 = (1.0 - lam) * z
        k2 = 1.0 - lam
        for h_i in range(d.size):
            a_vec = z * math.sqrt(lam * d[h_i]) * u
            mh = float(np.max(a_vec))
            c_v = 0.5 * (np.exp(a_vec - mh) + np.exp(-a_vec - mh))
            s_v = 0.5 * (np.exp(a_vec - mh) - np.exp(-a_vec - mh))
            zh = float(np.dot(d, c_v))
            muh = float(np.dot(d * u, s_v)) / zh
            vh = max(0.0, float(np.dot(d * u * u, c_v)) / zh - muh * muh)
            k0 += mh + math.log(zh)
            k1 += math.sqrt(lam * d[h_i]) * muh
            k2 += lam * d[h_i] * vh
        return k0, k1, k2

    sg = math.sqrt(nu / (nu + tau * tau))
    z0 = tau * sg
    z = z0
    lo, hi = 0.0, math.inf
    for _ in range(60):
        k0, k1, k2 = cgf(z)
        disc = math.hypot(tau * z, 2.0 * nu)
        sh = (2.0 * nu) / (tau * z + disc)
        sp = -(tau * sh) / disc
        gv = k1 - tau * sh
        gd = k2 - tau * sp
        if gv < 0.0:
            lo = z
        else:
            hi = z
        if abs(gv) <= 1e-13 * max(1.0, tau * sh):
            break
        zn = z - gv / gd
        if math.isfinite(hi):
            z = zn if (lo < zn < hi) else 0.5 * (lo + hi)
        else:
            z = zn if zn > lo else max(2.0 * z, lo + 1.0)
    k0, k1, k2 = cgf(z)
    sh = (2.0 * nu) / (tau * z + math.hypot(tau * z, 2.0 * nu))
    d_emp = k2 * nu * (1.0 + sh * sh) + (tau * sh) ** 2
    d_g = 2.0 * nu
    w_g = math.sqrt(nu * math.log1p((tau * tau) / nu))
    r_s = max(0.0, z * tau * sh - k0 + 0.5 * nu * (sh * sh - 1.0 - 2.0 * math.log(sh)))
    w_s = math.sqrt(2.0 * r_s)
    u_rel = (z / z0) * math.sqrt(d_emp / d_g)
    w_raw = w_s if w_s <= 0.25 else max(0.0, w_s + math.log(max(u_rel * w_g / w_s, 1e-6)) / max(w_s, 1.0))
    w_adj = min(w_raw, w_g)
    if w_adj == w_g:
        return float(t_sf_two_sided(tau, nu))
    eta = (w_adj * w_adj) / nu
    tau_eq = math.sqrt(nu * math.expm1(eta))
    return float(t_sf_two_sided(tau_eq, nu))


def main() -> None:
    rng = np.random.default_rng(2026)
    H, per_h, G = 10, 12, 8
    N = H * per_h
    cl = np.repeat(np.arange(H), per_h)
    Z = rng.normal(size=(N, 1))
    u_true = rng.normal(0.0, 0.55, size=H)
    t_raw = rng.exponential(scale=np.exp(-(0.35 * Z[:, 0] + u_true[cl])))
    c_raw = rng.exponential(scale=1.8, size=N)
    time = np.minimum(t_raw, c_raw)
    event = (t_raw <= c_raw).astype(np.int32)
    E = rng.normal(size=(G, N)) + rng.normal(0.0, 3.0, size=(G, H))[:, cl]

    # 1. Exact O(N + H^2) Fubini vs O(M N H) uncached event-loop parity
    res = run_survival_mundlak_frailty_cr2(
        E, time, event, clusters=cl, covariates=Z, is_counts=False,
        c_huber=float("inf"), eb_mode="none", decompose_covariates=False, polish=False,
    )
    ord_t = np.argsort(time, kind="mergesort")
    t_s, d_s, h_s, E_s = time[ord_t], event[ord_t], cl[ord_t], E[:, ord_t]
    Q_z, _ = _orthonormalize_covariates(Z[ord_t])

    ll_ref, g_ref, U_ref, I_ref, b_ref, V_ref, eta_ref, F_ref = ref_uncached_event_loop(
        E_s, t_s, d_s, h_s, Q_z, res["null_cox_gamma"], res["frailty_u"], res["frailty_tau2"]
    )
    p_ref = np.asarray(f_sf(F_ref, 2.0, eta_ref - 1.0), dtype=float)
    max_d_tau = max(
        abs(res["frailty_laplace_ll"] - ll_ref),
        float(np.max(np.abs(res["g_basis"] - g_ref))),
        float(np.max(np.abs(res["score_u_prof"] - U_ref))),
        float(np.max(np.abs(res["info_prof_mat"] - I_ref))),
        float(np.max(np.abs(res["beta_w_std"] - b_ref))),
        float(np.max(np.abs(res["V_cr2_std"] - V_ref))),
        float(np.max(np.abs(res["eta_raw"] - eta_ref))),
        float(np.max(np.abs(res["f_stat_2df"] - F_ref))),
        float(np.max(np.abs(res["p_2df"] - p_ref))),
    )
    assert max_d_tau < 1e-12, f"tau^2>0 parity failed: {max_d_tau}"

    res0 = run_survival_mundlak_frailty_cr2(
        E, time, event, clusters=cl, covariates=Z, is_counts=False,
        c_huber=float("inf"), eb_mode="none", decompose_covariates=False, polish=False, tau2_fixed=0.0,
    )
    ll0_r, _, U0_r, I0_r, b0_r, V0_r, eta0_r, F0_r = ref_uncached_event_loop(
        E_s, t_s, d_s, h_s, Q_z, res0["null_cox_gamma"], res0["frailty_u"], 0.0
    )
    max_d_0 = max(
        abs(res0["frailty_laplace_ll"] - ll0_r),
        float(np.max(np.abs(res0["score_u_prof"] - U0_r))),
        float(np.max(np.abs(res0["info_prof_mat"] - I0_r))),
        float(np.max(np.abs(res0["beta_w_std"] - b0_r))),
        float(np.max(np.abs(res0["V_cr2_std"] - V0_r))),
        float(np.max(np.abs(res0["eta_raw"] - eta0_r))),
        float(np.max(np.abs(res0["f_stat_2df"] - F0_r))),
    )
    assert max_d_0 < 1e-12, f"tau^2=0 parity failed: {max_d_0}"

    res_nz = run_survival_mundlak_frailty_cr2(
        E, time, event, clusters=cl, covariates=None, is_counts=False,
        c_huber=float("inf"), eb_mode="none", decompose_covariates=False, polish=False, tau2_fixed=0.0,
    )
    ll_nz, _, U_nz, I_nz, b_nz, V_nz, eta_nz, F_nz = ref_uncached_event_loop(
        E_s, t_s, d_s, h_s, np.zeros((N, 0), dtype=float), res_nz["null_cox_gamma"], res_nz["frailty_u"], 0.0
    )
    max_d_nz = max(
        abs(res_nz["frailty_laplace_ll"] - ll_nz),
        float(np.max(np.abs(res_nz["score_u_prof"] - U_nz))),
        float(np.max(np.abs(res_nz["info_prof_mat"] - I_nz))),
        float(np.max(np.abs(res_nz["beta_w_std"] - b_nz))),
        float(np.max(np.abs(res_nz["V_cr2_std"] - V_nz))),
        float(np.max(np.abs(res_nz["eta_raw"] - eta_nz))),
        float(np.max(np.abs(res_nz["f_stat_2df"] - F_nz))),
    )
    assert max_d_nz < 1e-12, f"r_z=0, tau^2=0 parity failed: {max_d_nz}"
    print(
        f"[PASS] 1. O(N+H^2) Fubini vs O(MNH) event-loop parity: "
        f"tau^2>0={max_d_tau:.2e}, tau^2=0={max_d_0:.2e}, r_z=0={max_d_nz:.2e} (< 1e-12)"
    )

    # 2. Constant-matched Laplace marginal profile likelihood continuity at tau^2 -> 0+
    km = _compute_km_crossing_basis(t_s, d_s.astype(float))
    f0 = _fit_null_cox_laplace_frailty(t_s, d_s.astype(float), Q_z, h_s, H, km, tau2_fixed=0.0)
    feps = _fit_null_cox_laplace_frailty(t_s, d_s.astype(float), Q_z, h_s, H, km, tau2_fixed=1e-10)
    d_cont = abs(feps["ll_lap"] - f0["ll_lap"])
    assert d_cont < 1e-8, f"Laplace discontinuity at tau^2=0: {d_cont}"
    print(f"[PASS] 2. Laplace continuity at tau^2=1e-10 vs 0.0: |diff| = {d_cont:.2e} (< 1e-8)")

    # 3. Exact invariance to arbitrary hospital offsets Delta_{h,g} and monotone time transform
    E_shift = E + rng.uniform(-500.0, 500.0, size=(G, H))[:, cl]
    t_mono = np.expm1(0.25 * time) + 1e-4
    r_base = run_survival_mundlak_frailty_cr2(E, time, event, clusters=cl, covariates=Z, is_counts=False, eb_mode="none", polish=False)
    r_time = run_survival_mundlak_frailty_cr2(E, t_mono, event, clusters=cl, covariates=Z, is_counts=False, eb_mode="none", polish=False)
    d_time = max(
        float(np.max(np.abs(r_base["f_stat_2df"] - r_time["f_stat_2df"]))),
        float(np.max(np.abs(r_base["p_2df"] - r_time["p_2df"]))),
    )
    assert d_time < 1e-12, f"Time-transform invariance failed: {d_time}"
    n_h = np.bincount(h_s, minlength=H).astype(float)
    ho = np.argsort(h_s, kind="mergesort")
    hs = np.r_[0, np.flatnonzero(np.diff(h_s[ho])) + 1]
    Xw1, _, fs1, _ = _mundlak_center_winsorize_batch(E[:, ord_t], h_s, n_h, 1.8, h_order=ho, h_starts=hs)
    Xw2, _, fs2, _ = _mundlak_center_winsorize_batch(E_shift[:, ord_t], h_s, n_h, 1.8, h_order=ho, h_starts=hs)
    d_shift = max(float(np.max(np.abs(Xw1 - Xw2))), float(np.max(np.abs(fs1 - fs2))))
    assert d_shift < 1e-12, f"Hospital shift invariance failed: {d_shift}"
    print(f"[PASS] 3. Pre-Winsorization hospital-offset invariance ({d_shift:.2e}) & monotone time invariance ({d_time:.2e})")

    # 4. Isolated Layer 2 FeatureMathReceipt replay verification
    rec = generate_feature_receipt(res["donor_evidence"], 0)
    rep = verify_receipt_replay(rec)
    assert rep["verified"] and rep["stat_diff"] < 1e-12 and rep["t_obs_diff"] < 1e-12, rep
    assert abs(float(np.sum(res["donor_evidence"].orth_scores[:, 0])) - float(res["log_hr"][0])) < 1e-12
    print(
        f"[PASS] 4. Layer 2 FeatureMathReceipt isolated replay: "
        f"verified={rep['verified']}, t_obs_diff={rep['t_obs_diff']:.2e}, p_spa_diff={rep['p_spa_diff']:.2e}"
    )

    # 5. Native C++17 OpenMP + FMV Stage A/B polish & Fubini vs pure-Python reference (< 1e-12)
    assert has_survival_native(), "libquickmaffs_survival.so must be compiled and discoverable"
    rng5 = np.random.default_rng(4040)
    H5, ph5, G5 = 14, 18, 24
    N5 = H5 * ph5
    cl5 = np.repeat(np.arange(H5), ph5)
    Z5 = rng5.normal(size=(N5, 2))
    u5 = rng5.normal(0.0, 0.5, size=H5)
    xs5 = rng5.normal(size=N5)
    te5 = rng5.exponential(scale=np.exp(-(0.3 * Z5[:, 0] + u5[cl5] + 0.85 * xs5)))
    tc5 = rng5.exponential(scale=2.2, size=N5)
    time5 = np.minimum(te5, tc5)
    ev5 = (te5 <= tc5).astype(np.int32)
    E5 = rng5.normal(size=(G5, N5)) + rng5.normal(0.0, 2.0, size=(G5, H5))[:, cl5]
    E5[0] = xs5 + (3.0 * u5)[cl5]
    E5[1] = -0.85 * xs5 + (2.5 * u5)[cl5]
    E5[2] = rng5.normal(size=N5) + (4.5 * u5)[cl5]

    max_cpp_diff = 0.0
    for ch in (True, False):
        for t2 in (None, 0.0):
            rn = run_survival_mundlak_frailty_cr2(
                E5, time5, ev5, clusters=cl5, covariates=Z5, is_counts=False,
                crossing_hazards=ch, tau2_fixed=t2, polish=True, backend="native",
            )
            rp = run_survival_mundlak_frailty_cr2(
                E5, time5, ev5, clusters=cl5, covariates=Z5, is_counts=False,
                crossing_hazards=ch, tau2_fixed=t2, polish=True, backend="python",
            )
            assert rn["survival_backend"] == "native" and rp["survival_backend"] == "python"
            assert rn["n_polished_full"] == rp["n_polished_full"] and rn["n_polished_full"] >= 2
            assert rn["n_polished_null"] == rp["n_polished_null"]
            for k in ("log_hr", "se_comp", "beta_w_std", "V_cr2_std", "eta_raw", "f_stat_2df", "p_2df", "p_ph", "p_el_spa"):
                assert np.all(np.isfinite(rn[k])) and np.all(np.isfinite(rp[k])), f"Non-finite in {k}"
                diff_k = float(np.max(np.abs(rn[k] - rp[k])))
                assert math.isfinite(diff_k), f"Non-finite diff in {k}"
                max_cpp_diff = max(max_cpp_diff, diff_k)
    assert max_cpp_diff < 1e-12, f"Native C++ vs Python Stage A/B parity failed: {max_cpp_diff}"
    print(
        f"[PASS] 5. C++17 OpenMP+FMV (ISA={survival_native_isa()}) Stage A/B polish vs pure-Python parity: "
        f"max diff = {max_cpp_diff:.2e} (< 1e-12)"
    )

    # 6. Spec 07.4 EL-SPA-CR2 native vs Python vs independent textbook reference (< 1e-12)
    rng6 = np.random.default_rng(7074)
    H6, G6 = 20, 32
    # KIRC-like skewed hospital precision profile (top 4 sites carry ~87% precision)
    d_kirc = np.array(
        [0.40, 0.22, 0.15, 0.10, 0.02, 0.02, 0.015, 0.015, 0.01, 0.01,
         0.01, 0.01, 0.005, 0.005, 0.004, 0.003, 0.002, 0.001, 0.0, 0.0],
        dtype=np.float64,
    )
    W6 = np.broadcast_to((d_kirc * 120.0)[:, None], (H6, G6)).copy()
    S6 = rng6.normal(0.0, 1.0, size=(H6, G6)) * np.sqrt(d_kirc[:, None] * 0.05)
    S6[:, :8] += d_kirc[:, None] * 0.85  # Strong H1 signals
    S6[:, 8:16] += d_kirc[:, None] * 0.25  # Moderate signals
    v_ref6 = np.full(G6, 0.04, dtype=np.float64)
    nu_ref6 = np.full(G6, 12.5, dtype=np.float64)

    el_nat = el_spa_cr2(S6, precision_d=W6, v_post=v_ref6, df_post=nu_ref6, eb_mode="none", backend="native")
    el_py = el_spa_cr2(S6, precision_d=W6, v_post=v_ref6, df_post=nu_ref6, eb_mode="none", backend="python")
    p_tb = np.array(
        [ref_textbook_el_spa_cr2_single(S6[:, g], W6[:, g], v_ref6[g], nu_ref6[g]) for g in range(G6)],
        dtype=np.float64,
    )
    d_el_np = float(np.max(np.abs(el_nat["p_el_spa"] - el_py["p_el_spa"])))
    d_el_tb = float(np.max(np.abs(el_nat["p_el_spa"] - p_tb)))
    assert d_el_np < 1e-12 and d_el_tb < 1e-12, (d_el_np, d_el_tb)

    # Scale invariance check
    alpha_sc = 13.7
    el_sc = el_spa_cr2(
        alpha_sc * S6,
        precision_d=W6 / (alpha_sc ** 2),
        v_post=v_ref6 * (alpha_sc ** 2),
        df_post=nu_ref6,
        eb_mode="none",
        backend="native",
    )
    d_el_sc = float(np.max(np.abs(el_nat["p_el_spa"] - el_sc["p_el_spa"])))
    assert d_el_sc < 1e-12, f"EL-SPA-CR2 scale invariance failed: {d_el_sc}"

    # Exact Gaussian limit (nu_BM <= 2 => lambda_emp = 0 => exact Student-t_nu)
    W_g = np.array([[0.5], [0.5]], dtype=np.float64)
    S_g = np.array([[0.8], [0.4]], dtype=np.float64)
    el_g = el_spa_cr2(S_g, precision_d=W_g, v_post=np.array([0.09]), df_post=np.array([7.5]), eb_mode="none", backend="native")
    p_t_exact = float(t_sf_two_sided(1.2 / 0.3, 7.5))
    d_el_gauss = abs(float(el_g["p_el_spa"][0]) - p_t_exact)
    assert d_el_gauss < 1e-14, f"EL-SPA-CR2 Gaussian limit failed: {d_el_gauss}"

    print(
        f"[PASS] 6. Spec 07.4 EL-SPA-CR2 parity: native vs python = {d_el_np:.2e}, "
        f"native vs textbook = {d_el_tb:.2e}, scale inv = {d_el_sc:.2e}, Gaussian limit = {d_el_gauss:.2e}"
    )
    print("ALL RECEIPT 04 v4.0 PARITY CHECKS PASSED (ZERO SCIPY).")


if __name__ == "__main__":
    main()
