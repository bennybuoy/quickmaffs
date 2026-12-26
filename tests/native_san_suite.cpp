// Permanent Native Host ASan/LSan/UBSan C++20 Test Suite for QuickMAFFS v1.1.0.
//
// Dynamically loads all 7 native C++20 shared libraries (`core`, `sparse`,
// `linalg`, `exact`, `survival`, `splicing`, `manifold`) and exercises major
// exported C ABI symbols plus 64-bit biobank-scale (N = 60,000 > sqrt(2^31))
// smoke tests under AddressSanitizer, LeakSanitizer, and UndefinedBehaviorSanitizer.
//
// Build & run example (Linux):
//   g++ -std=c++20 -O2 -g -fno-omit-frame-pointer -fsanitize=address,undefined
//       -Wall -Wextra -Werror tests/native_san_suite.cpp -ldl -lm -o native_san_suite
//   ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
//   UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
//   ./native_san_suite /path/to/san_libs

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_checks_passed = 0;
int g_checks_failed = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_checks_passed;
    } else {
        ++g_checks_failed;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

struct DynLib {
    void* handle = nullptr;
    std::string path;

    bool open(const std::string& p) {
        path = p;
        handle = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::fprintf(stderr, "[FAIL] dlopen(%s): %s\n", p.c_str(), dlerror());
            ++g_checks_failed;
            return false;
        }
        return true;
    }

    template <typename Fn>
    Fn sym(const char* name) {
        dlerror();
        void* raw = dlsym(handle, name);
        const char* err = dlerror();
        if (err || !raw) {
            std::fprintf(stderr, "[FAIL] dlsym(%s, %s): %s\n",
                         path.c_str(), name, err ? err : "null");
            ++g_checks_failed;
            return nullptr;
        }
        Fn fn;
        static_assert(sizeof(fn) == sizeof(raw));
        std::memcpy(&fn, &raw, sizeof(fn));
        return fn;
    }

    ~DynLib() {
        // Intentionally omit dlclose() so OpenMP/libgomp worker threads
        // cannot race with unmapped shared-object text pages under ASan/LSan.
        handle = nullptr;
    }
};

static std::string lib_path(const std::string& dir, const char* base) {
#ifdef __APPLE__
    return dir + "/libquickmaffs_" + base + ".dylib";
#else
    return dir + "/libquickmaffs_" + base + ".so";
#endif
}

// ---------------------------------------------------------------------------
// 1. libquickmaffs_core
// ---------------------------------------------------------------------------
void test_core(const std::string& dir) {
    DynLib lib;
    if (!lib.open(lib_path(dir, "core"))) return;

    using FnMoments = int (*)(const double*, const double*, size_t, double, double*, double*, double*);
    using FnNormSf = int (*)(const double*, size_t, size_t, double*);
    using FnNormIsf = int (*)(const double*, size_t, size_t, double*);
    using FnHyper = int (*)(const int64_t*, const int64_t*, const int64_t*, const int64_t*, size_t, size_t, double*);
    using FnFSf = int (*)(int64_t, const double*, const double*, const double*, double*, int);
    using FnUnbiasedSf = int (*)(const double*, size_t, size_t, size_t, double*);
    using FnMolania = int (*)(const double*, const double*, size_t, size_t, size_t,
                              int64_t*, double*, double*, double*, double*, double*, int32_t*);
    using FnCauchy = int (*)(const double*, const double*, const uint8_t*, size_t, double, size_t,
                             double*, double*, double*, double*, double*, double*);
    using FnWildBoot = int (*)(const double*, size_t, size_t, size_t, int, uint64_t, size_t, double*, double*);
    using FnFitNb = int (*)(const double*, const double*, const double*, int, const double*,
                            const int32_t*, const int32_t*, size_t, size_t, size_t, double, int,
                            size_t, double, double, size_t, int,
                            double*, double*, double*, double*, double*, double*, double*,
                            double*, size_t, double*, uint8_t*, int32_t*);
    using FnFitTmt = int (*)(const double*, const double*, const double*, const int32_t*,
                             size_t, size_t, size_t, double, size_t, double, double, size_t,
                             double*, double*, double*, double*, double*, double*, double*,
                             double*, int64_t*, int64_t*, uint8_t*, uint8_t*, int32_t*);

    if (auto fn = lib.sym<FnMoments>("quickmaffs_nb_huber_moments_f64")) {
        const double mu[4] = {0.5, 5.0, 50.0, 500.0};
        const double phi[4] = {0.0, 0.1, 0.5, 2.0};
        double a[4]{}, m[4]{}, q2[4]{};
        int rc = fn(mu, phi, 4, 1.8, a, m, q2);
        check(rc == 0 && std::isfinite(a[2]) && m[2] > 0.0 && q2[2] > 0.0,
              "core: nb_huber_moments_f64");
    }

    if (auto fn_sf = lib.sym<FnNormSf>("quickmaffs_norm_sf_f64")) {
        if (auto fn_isf = lib.sym<FnNormIsf>("quickmaffs_norm_isf_f64")) {
            constexpr size_t N60K = 60000;
            std::vector<double> z(N60K), p(N60K), z_back(N60K);
            for (size_t i = 0; i < N60K; ++i) z[i] = -5.0 + 10.0 * static_cast<double>(i) / static_cast<double>(N60K);
            int rc1 = fn_sf(z.data(), N60K, 2, p.data());
            int rc2 = fn_isf(p.data(), N60K, 2, z_back.data());
            check(rc1 == 0 && rc2 == 0 && std::abs(z_back[30000] - z[30000]) < 1e-10,
                  "core: norm_sf/norm_isf 64-bit N=60000");
        }
    }

    if (auto fn = lib.sym<FnHyper>("quickmaffs_hypergeom_sf_f64")) {
        const int64_t a[2] = {10, 1}, b[2] = {2, 9}, c[2] = {3, 8}, d[2] = {15, 12};
        double out[2]{};
        int rc = fn(a, b, c, d, 2, 1, out);
        check(rc == 0 && out[0] >= 0.0 && out[0] <= 1.0 && out[1] >= 0.0 && out[1] <= 1.0,
              "core: hypergeom_sf_f64");
    }

    if (auto fn = lib.sym<FnFSf>("quickmaffs_f_sf_f64")) {
        const double fs[3] = {0.0, 2.5, 12.0}, d1[3] = {1.0, 2.0, 3.0}, d2[3] = {10.0, 20.0, 50.0};
        double out[3]{};
        int rc = fn(3, fs, d1, d2, out, 1);
        check(rc == 0 && std::abs(out[0] - 1.0) < 1e-12 && out[2] > 0.0 && out[2] < 1e-4,
              "core: f_sf_f64");
    }

    if (auto fn_sf = lib.sym<FnUnbiasedSf>("quickmaffs_unbiased_sf_f64")) {
        // 64-bit N=60,000 smoke test (G=4, N=60,000)
        constexpr size_t G = 4, N = 60000;
        std::vector<double> counts(G * N);
        for (size_t g = 0; g < G; ++g) {
            for (size_t j = 0; j < N; ++j) {
                counts[g * N + j] = static_cast<double>(10 + ((g * 7 + j * 13) % 40));
            }
        }
        std::vector<double> sf(N, 0.0);
        int rc = fn_sf(counts.data(), G, N, 2, sf.data());
        bool ok = (rc == 0);
        for (size_t j = 0; j < N && ok; j += 997) ok = std::isfinite(sf[j]) && sf[j] > 0.0;
        check(ok, "core: unbiased_sf_f64 N=60000");

        if (auto fn_mol = lib.sym<FnMolania>("quickmaffs_molania_audit_f64")) {
            std::vector<double> log_sf(N, 0.0), rle_med(N, 0.0);
            for (size_t j = 0; j < N; ++j) log_sf[j] = std::log(std::max(sf[j], 1e-12));
            int64_t n_expr = 0;
            double med_sl = 0.0, iqr_sl = 0.0, frac_np = 0.0, corr = 0.0;
            int32_t warn = 0;
            int rcm = fn_mol(counts.data(), log_sf.data(), G, N, 2,
                             &n_expr, &med_sl, &iqr_sl, &frac_np, rle_med.data(), &corr, &warn);
            check(rcm == 0 && n_expr == static_cast<int64_t>(G) && std::isfinite(med_sl),
                  "core: molania_audit_f64 N=60000");
        }
    }

    if (auto fn = lib.sym<FnCauchy>("quickmaffs_cauchy_shrink_f64")) {
        constexpr size_t G = 16;
        std::vector<double> beta(G), se(G, 0.25);
        std::vector<uint8_t> testable(G, 1);
        for (size_t g = 0; g < G; ++g) beta[g] = (g % 2 == 0 ? 1.0 : -1.0) * (0.1 + 0.15 * static_cast<double>(g));
        std::vector<double> shrunk(G), psd(G), psc(G), lfsr(G), lfsosr(G), sval(G);
        int rc = fn(beta.data(), se.data(), testable.data(), G, 0.0, 1,
                    shrunk.data(), psd.data(), psc.data(), lfsr.data(), lfsosr.data(), sval.data());
        check(rc == 0 && std::isfinite(shrunk[0]) && lfsr[0] >= 0.0 && lfsr[0] <= 1.0,
              "core: cauchy_shrink_f64");
    }

    if (auto fn = lib.sym<FnWildBoot>("quickmaffs_wild_cluster_boot_f64")) {
        constexpr size_t G = 4, P = 8;
        std::vector<double> sc(G * P);
        for (size_t g = 0; g < G; ++g)
            for (size_t p = 0; p < P; ++p)
                sc[g * P + p] = (g == 0 ? 2.0 : 0.0) + (p % 2 == 0 ? 0.5 : -0.4);
        std::vector<double> pval(G), tobs(G);
        int rc = fn(sc.data(), G, P, 199, 0, 42ULL, 1, pval.data(), tobs.data());
        check(rc == 0 && pval[0] > 0.0 && pval[0] <= 1.0 && std::isfinite(tobs[0]),
              "core: wild_cluster_boot_f64");
    }

    if (auto fn = lib.sym<FnFitNb>("quickmaffs_fit_huber_nb_f64")) {
        // 1) Clustered NB fit
        constexpr size_t G = 6, N = 24, F = 2;
        std::vector<double> Y(G * N), X(N * F), off(N, 0.0);
        std::vector<int32_t> grp(N), cl(N);
        const double c_vec[F] = {0.0, 1.0};
        for (size_t i = 0; i < N; ++i) {
            int arm = (i >= N / 2) ? 1 : 0;
            X[i * F + 0] = 1.0;
            X[i * F + 1] = static_cast<double>(arm);
            grp[i] = arm;
            cl[i] = static_cast<int32_t>(i / 3);
            for (size_t g = 0; g < G; ++g) {
                double base = (g % 2 == 0 && arm == 1) ? 80.0 : 20.0;
                Y[g * N + i] = base + static_cast<double>((g * 5 + i * 3) % 7);
            }
        }
        std::vector<double> beta(G * F), lfc(G), se(G), sem(G), t(G), df(G), p(G), phi(G * 2), sw(N);
        std::vector<uint8_t> conv(G);
        std::vector<int32_t> niter(G);
        int rc = fn(Y.data(), X.data(), off.data(), 0, c_vec, grp.data(), cl.data(),
                    G, N, F, 1.8, 0, 50, 1e-8, 8.0, 2, 1,
                    beta.data(), lfc.data(), se.data(), sem.data(), t.data(), df.data(), p.data(),
                    phi.data(), 2, sw.data(), conv.data(), niter.data());
        check(rc == 0 && std::isfinite(lfc[0]) && lfc[0] > 1.0 && std::isfinite(p[0]) && p[0] < 0.05,
              "core: fit_huber_nb_f64 clustered");

        // 2) High-F Schur FE path (F = 22 > 16)
        constexpr size_t N_s = 40, P2 = 20, F_s = P2 + 2;
        std::vector<double> Ys(4 * N_s), Xs(N_s * F_s, 0.0), offs(N_s, 0.0), cs(F_s, 0.0);
        cs[0] = 1.0;
        for (size_t i = 0; i < N_s; ++i) {
            size_t blk = i / 2;
            Xs[i * F_s + 0] = (i % 2 == 1) ? 1.0 : 0.0;
            Xs[i * F_s + 1] = 0.1 * static_cast<double>(i % 5);
            Xs[i * F_s + 2 + blk] = 1.0;
            for (size_t g = 0; g < 4; ++g) {
                Ys[g * N_s + i] = ((i % 2 == 1 && g < 2) ? 60.0 : 20.0) + static_cast<double>((i + g) % 5);
            }
        }
        std::vector<double> bs(4 * F_s), lfcs(4), ses(4), sems(4), ts(4), dfs(4), ps(4), phis(4), sws(N_s);
        std::vector<uint8_t> convs(4);
        std::vector<int32_t> niters(4);
        int rcs = fn(Ys.data(), Xs.data(), offs.data(), 0, cs.data(), nullptr, nullptr,
                     4, N_s, F_s, 1.8, 0, 50, 1e-8, 8.0, 2, 1,
                     bs.data(), lfcs.data(), ses.data(), sems.data(), ts.data(), dfs.data(), ps.data(),
                     phis.data(), 1, sws.data(), convs.data(), niters.data());
        check(rcs == 0 && std::isfinite(lfcs[0]) && lfcs[0] > 0.5 && std::isfinite(ps[0]),
              "core: fit_huber_nb_f64 Schur FE path");

        // 3) 64-bit biobank N = 60,000 smoke test (G=2, N=60,000, F=2)
        constexpr size_t Gb = 2, Nb = 60000, Fb = 2;
        std::vector<double> Yb(Gb * Nb), Xb(Nb * Fb), offb(Nb, 0.0);
        for (size_t i = 0; i < Nb; ++i) {
            double arm = (i >= Nb / 2) ? 1.0 : 0.0;
            Xb[i * Fb + 0] = 1.0;
            Xb[i * Fb + 1] = arm;
            Yb[0 * Nb + i] = (arm > 0.5 ? 30.0 : 15.0) + static_cast<double>(i % 5);
            Yb[1 * Nb + i] = 20.0 + static_cast<double>((i * 3) % 5);
        }
        std::vector<double> bb(Gb * Fb), lfcb(Gb), seb(Gb), semb(Gb), tb(Gb), dfb(Gb), pb(Gb), phib(Gb), swb(Nb);
        std::vector<uint8_t> convb(Gb);
        std::vector<int32_t> niterb(Gb);
        int rcb = fn(Yb.data(), Xb.data(), offb.data(), 0, c_vec, nullptr, nullptr,
                     Gb, Nb, Fb, 1.8, 0, 30, 1e-6, 8.0, 2, 1,
                     bb.data(), lfcb.data(), seb.data(), semb.data(), tb.data(), dfb.data(), pb.data(),
                     phib.data(), 1, swb.data(), convb.data(), niterb.data());
        check(rcb == 0 && std::isfinite(lfcb[0]) && lfcb[0] > 0.7 && std::isfinite(lfcb[1]) && std::abs(lfcb[1]) < 0.1,
              "core: fit_huber_nb_f64 64-bit N=60000");
    }

    if (auto fn = lib.sym<FnFitTmt>("quickmaffs_fit_tmt_cr2_f64")) {
        constexpr size_t G = 4, N = 16, F = 2;
        std::vector<double> Y(G * N), X(N * F);
        std::vector<int32_t> plex(N);
        const double c_vec[F] = {0.0, 1.0};
        for (size_t i = 0; i < N; ++i) {
            double arm = (i % 2 == 1) ? 1.0 : 0.0;
            X[i * F + 0] = 1.0;
            X[i * F + 1] = arm;
            plex[i] = static_cast<int32_t>(i / 4);
            for (size_t g = 0; g < G; ++g) {
                Y[g * N + i] = 15.0 + (g == 0 ? 1.5 * arm : 0.0) + 0.05 * static_cast<double>((i + g) % 4);
            }
        }
        Y[1 * N + 0] = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> beta(G * F), lfc(G), se(G), sem(G), t(G), df(G), p(G), sig(G);
        std::vector<int64_t> nobs(G), nplex(G);
        std::vector<uint8_t> valid(G), conv(G);
        std::vector<int32_t> niter(G);
        int rc = fn(Y.data(), X.data(), c_vec, plex.data(), G, N, F, 1.8, 50, 1e-8, 8.0, 1,
                    beta.data(), lfc.data(), se.data(), sem.data(), t.data(), df.data(), p.data(),
                    sig.data(), nobs.data(), nplex.data(), valid.data(), conv.data(), niter.data());
        check(rc == 0 && valid[0] == 1 && std::isfinite(lfc[0]) && lfc[0] > 1.0,
              "core: fit_tmt_cr2_f64");
    }
}

// ---------------------------------------------------------------------------
// 2. libquickmaffs_sparse
// ---------------------------------------------------------------------------
void test_sparse(const std::string& dir) {
    DynLib lib;
    if (!lib.open(lib_path(dir, "sparse"))) return;

    using FnRowSums = int (*)(const int64_t*, const double*, size_t, size_t, double*);
    using FnPB = int (*)(const int64_t*, const int32_t*, const double*, size_t, size_t,
                         const int32_t*, size_t, double*);
    using FnCsrFit = int (*)(const int64_t*, const int32_t*, const double*, const double*,
                             const double*, const double*, const int32_t*, const int32_t*,
                             size_t, size_t, size_t, double, int, size_t, double, double,
                             size_t, int, double*, double*, double*, double*, double*, double*,
                             double*, double*, size_t, double*, uint8_t*, int32_t*);
    using FnCsrGlm = int (*)(const int64_t*, const int32_t*, const double*, const double*,
                             const double*, const double*, const int32_t*, size_t, size_t, size_t,
                             double, size_t, double, size_t, int, double*, double*, uint8_t*, int32_t*);

    // 64-bit N = 60,000 cells CSR smoke test
    constexpr size_t G = 3, N = 60000;
    std::vector<int64_t> indptr(G + 1, 0);
    std::vector<int32_t> indices;
    std::vector<double> data;
    for (size_t g = 0; g < G; ++g) {
        for (size_t c = 0; c < N; c += 5) {
            indices.push_back(static_cast<int32_t>(c));
            data.push_back((g == 0 && c >= N / 2) ? 6.0 : 2.0);
        }
        indptr[g + 1] = static_cast<int64_t>(indices.size());
    }

    if (auto fn = lib.sym<FnRowSums>("quickmaffs_csr_row_sums_f64")) {
        std::vector<double> rsum(G, 0.0);
        int rc = fn(indptr.data(), data.data(), G, 2, rsum.data());
        check(rc == 0 && rsum[0] > rsum[1] && std::isfinite(rsum[0]),
              "sparse: csr_row_sums_f64 N=60000");
    }

    if (auto fn = lib.sym<FnPB>("quickmaffs_pseudobulk_csr_f64")) {
        constexpr size_t P = 6;
        std::vector<int32_t> grp(N);
        for (size_t c = 0; c < N; ++c) grp[c] = static_cast<int32_t>(c % P);
        std::vector<double> pb(G * P, 0.0);
        int rc = fn(indptr.data(), indices.data(), data.data(), G, N, grp.data(), P, pb.data());
        check(rc == 0 && pb[0] > 0.0 && std::isfinite(pb[G * P - 1]),
              "sparse: pseudobulk_csr_f64 N=60000");
    }

    // Small CSR fit + exact-copy path (ensures our indices[] bounds guard holds!)
    constexpr size_t Ns = 24, Fs = 2;
    std::vector<int64_t> ip_s(G + 1, 0);
    std::vector<int32_t> idx_s;
    std::vector<double> dat_s;
    for (size_t g = 0; g < G; ++g) {
        for (size_t c = 0; c < Ns; ++c) {
            if ((c + g) % 2 == 0) {
                idx_s.push_back(static_cast<int32_t>(c));
                dat_s.push_back((g == 0 && c >= Ns / 2) ? 18.0 : 5.0);
            }
        }
        ip_s[g + 1] = static_cast<int64_t>(idx_s.size());
    }
    std::vector<double> X(Ns * Fs), off(Ns, 0.0);
    std::vector<int32_t> cl(Ns);
    const double c_vec[Fs] = {0.0, 1.0};
    for (size_t i = 0; i < Ns; ++i) {
        X[i * Fs + 0] = 1.0;
        X[i * Fs + 1] = (i >= Ns / 2) ? 1.0 : 0.0;
        cl[i] = static_cast<int32_t>(i / 3);
    }

    if (auto fn = lib.sym<FnCsrFit>("quickmaffs_fit_huber_nb_csr_f64")) {
        std::vector<double> beta(G * Fs), lfc(G), se(G), sem(G), t(G), df(G), p(G), phi(G), sw(Ns);
        std::vector<uint8_t> conv(G);
        std::vector<int32_t> niter(G);
        int rc = fn(ip_s.data(), idx_s.data(), dat_s.data(), X.data(), off.data(), c_vec,
                    nullptr, cl.data(), G, Ns, Fs, 1.8, 0, 50, 1e-8, 8.0, 2, 1,
                    beta.data(), lfc.data(), se.data(), sem.data(), t.data(), df.data(), p.data(),
                    phi.data(), 1, sw.data(), conv.data(), niter.data());
        check(rc == 0 && std::isfinite(lfc[0]) && lfc[0] > 0.5,
              "sparse: fit_huber_nb_csr_f64");
    }

    if (auto fn = lib.sym<FnCsrGlm>("quickmaffs_fit_huber_nb_glm_only_csr_f64")) {
        std::vector<double> beta(G * Fs), phi(G);
        std::vector<uint8_t> conv(G);
        std::vector<int32_t> niter(G);
        int rc = fn(ip_s.data(), idx_s.data(), dat_s.data(), X.data(), off.data(), c_vec,
                    cl.data(), G, Ns, Fs, 1.8, 50, 1e-8, 2, 1,
                    beta.data(), phi.data(), conv.data(), niter.data());
        check(rc == 0 && std::isfinite(beta[1]) && beta[1] > 0.5,
              "sparse: fit_huber_nb_glm_only_csr_f64");
    }
}

// ---------------------------------------------------------------------------
// 3. libquickmaffs_linalg
// ---------------------------------------------------------------------------
void test_linalg(const std::string& dir) {
    DynLib lib;
    if (!lib.open(lib_path(dir, "linalg"))) return;

    using FnNnls = int (*)(const double*, const double*, size_t, size_t, size_t,
                           double, size_t, size_t, double*, double*);
    if (auto fn = lib.sym<FnNnls>("quickmaffs_huber_nnls_batch_f64")) {
        constexpr size_t M = 8, K = 3, N = 200;
        std::vector<double> A(M * K), B(M * N);
        for (size_t m = 0; m < M; ++m) {
            A[m * K + 0] = 1.0 + 0.1 * static_cast<double>(m);
            A[m * K + 1] = (m % 2 == 0) ? 2.0 : 0.2;
            A[m * K + 2] = (m % 3 == 0) ? 3.0 : 0.1;
            for (size_t s = 0; s < N; ++s) {
                B[m * N + s] = 0.5 * A[m * K + 0] + 1.2 * A[m * K + 1] + 0.3 * A[m * K + 2];
            }
        }
        std::vector<double> W(N * K, 0.0), R2(N, 0.0);
        int rc = fn(A.data(), B.data(), M, K, N, 1.345, 25, 2, W.data(), R2.data());
        check(rc == 0 && std::abs(W[0] - 0.5) < 1e-6 && std::abs(W[1] - 1.2) < 1e-6 && R2[0] > 0.999,
              "linalg: huber_nnls_batch_f64");

        // Overflow guard check: huge K * M should fail cleanly with -1 instead of UB/OOM
        int rc_ovf = fn(A.data(), B.data(), 1000000000ULL, 100000000000ULL, 1,
                        1.345, 5, 1, W.data(), R2.data());
        check(rc_ovf == -1, "linalg: huber_nnls_batch_f64 64-bit overflow guard");
    }
}

// ---------------------------------------------------------------------------
// 4. libquickmaffs_exact
// ---------------------------------------------------------------------------
void test_exact(const std::string& dir) {
    DynLib lib;
    if (!lib.open(lib_path(dir, "exact"))) return;

    using FnIsa = int (*)(void);
    using FnSignFlip = int (*)(const double*, size_t, size_t, size_t, uint64_t, double, size_t,
                               double*, double*, double*, uint64_t*, uint64_t*, uint64_t*, uint8_t*);
    using FnPerm2 = int (*)(const double*, const uint8_t*, size_t, size_t, size_t, uint64_t, double, size_t,
                            double*, double*, double*, double*, uint64_t*, uint64_t*, uint64_t*, uint8_t*);
    using FnSpa = int (*)(const double*, size_t, size_t, double, size_t, double, size_t,
                          double*, double*, double*, double*, double*, uint8_t*, uint8_t*);
    using FnGh16 = int (*)(const double*, const double*, const double*, const double*, size_t,
                           int, int, size_t, double*, double*, double*);

    if (auto fn = lib.sym<FnIsa>("quickmaffs_exact_isa_level")) {
        int isa = fn();
        check(isa >= 0 && isa <= 4, "exact: isa_level");
    }

    constexpr size_t P = 10, G = 4;
    std::vector<double> scores(P * G);
    for (size_t p = 0; p < P; ++p) {
        for (size_t g = 0; g < G; ++g) {
            scores[p * G + g] = (g == 0 ? 3.0 : 0.0) + (p % 2 == 0 ? 0.5 : -0.4);
        }
    }

    if (auto fn = lib.sym<FnSignFlip>("quickmaffs_exact_signflip_f64")) {
        std::vector<double> tobs(G), pe(G), pm(G);
        std::vector<uint64_t> bs(G), bt(G), nt(G);
        std::vector<uint8_t> ex(G);
        int rc = fn(scores.data(), P, G, 2048, 7ULL, 1e-12, 2,
                    tobs.data(), pe.data(), pm.data(), bs.data(), bt.data(), nt.data(), ex.data());
        check(rc == 0 && ex[0] == 1 && pe[0] < 0.01 && pe[1] > 0.5,
              "exact: exact_signflip_f64");
    }

    if (auto fn = lib.sym<FnPerm2>("quickmaffs_exact_perm_2arm_f64")) {
        std::vector<uint8_t> arm1(P, 0);
        for (size_t p = P / 2; p < P; ++p) arm1[p] = 1;
        std::vector<double> s2(P * G);
        for (size_t p = 0; p < P; ++p)
            for (size_t g = 0; g < G; ++g)
                s2[p * G + g] = (g == 0 && arm1[p] ? 5.0 : 0.0) + 0.1 * static_cast<double>(p);
        std::vector<double> dobs(G), tobs(G), pe(G), pm(G);
        std::vector<uint64_t> bs(G), bt(G), nt(G);
        std::vector<uint8_t> ex(G);
        int rc = fn(s2.data(), arm1.data(), P, G, 1000, 11ULL, 1e-12, 2,
                    dobs.data(), tobs.data(), pe.data(), pm.data(), bs.data(), bt.data(), nt.data(), ex.data());
        check(rc == 0 && ex[0] == 1 && pe[0] < 0.05,
              "exact: exact_perm_2arm_f64");
    }

    if (auto fn = lib.sym<FnSpa>("quickmaffs_spa_signflip_f64")) {
        std::vector<double> tobs(G), pspa(G), zhat(G), w(G), u(G);
        std::vector<uint8_t> sat(G), conv(G);
        int rc = fn(scores.data(), P, G, 1e-10, 60, 1e-12, 2,
                    tobs.data(), pspa.data(), zhat.data(), w.data(), u.data(), sat.data(), conv.data());
        check(rc == 0 && std::isfinite(pspa[0]) && pspa[0] > 0.0 && pspa[0] <= 1.0,
              "exact: spa_signflip_f64");
    }

    if (auto fn = lib.sym<FnGh16>("quickmaffs_gh16_mnar_eval_f64")) {
        const double mu[4] = {15.0, 16.0, 17.0, 18.0};
        const double sig[4] = {0.8, 0.8, 1.0, 1.0};
        const double a_s[1] = {-10.0}, b_s[1] = {0.7};
        double ll[4]{}, dmu[4]{}, dls[4]{};
        int rc = fn(mu, sig, a_s, b_s, 4, 0, 1, 1, ll, dmu, dls);
        check(rc == 0 && std::isfinite(ll[0]) && ll[0] <= 0.0 && std::isfinite(dmu[0]),
              "exact: gh16_mnar_eval_f64");
    }
}

// ---------------------------------------------------------------------------
// 5. libquickmaffs_survival
// ---------------------------------------------------------------------------
void test_survival(const std::string& dir) {
    DynLib lib;
    if (!lib.open(lib_path(dir, "survival"))) return;

    using FnIsa = int (*)();
    using FnMundlak = int (*)(const double*, const int64_t*, const double*, size_t, size_t, size_t,
                              double, size_t, double*, double*, double*, int64_t*);
    using FnElSpa = int (*)(const double*, const double*, const double*, const double*, const double*,
                            size_t, size_t, double, int, size_t,
                            double*, double*, double*, double*, double*, double*, double*);

    if (auto fn = lib.sym<FnIsa>("quickmaffs_survival_isa_level")) {
        int isa = fn();
        check(isa >= 0 && isa <= 4, "survival: isa_level");
    }

    if (auto fn = lib.sym<FnMundlak>("quickmaffs_survival_mundlak_winsorize_f64")) {
        // 64-bit biobank N = 60,000 smoke test (B=2, N=60,000, H=100)
        constexpr size_t B = 2, N = 60000, H = 100;
        std::vector<double> E_b(B * N), n_h(H, static_cast<double>(N / H));
        std::vector<int64_t> h_s(N);
        for (size_t i = 0; i < N; ++i) {
            h_s[i] = static_cast<int64_t>(i % H);
            E_b[0 * N + i] = static_cast<double>(h_s[i]) * 0.1 + 0.01 * static_cast<double>(i % 17);
            E_b[1 * N + i] = -static_cast<double>(h_s[i]) * 0.05 + 0.02 * static_cast<double>(i % 13);
        }
        std::vector<double> X_w(B * N), M_B(B * H), fscale(B);
        std::vector<int64_t> n_nonmed(B);
        int rc = fn(E_b.data(), h_s.data(), n_h.data(), B, N, H, 1.8, 2,
                    X_w.data(), M_B.data(), fscale.data(), n_nonmed.data());
        check(rc == 0 && std::isfinite(X_w[0]) && std::isfinite(M_B[0]) && fscale[0] > 0.0,
              "survival: mundlak_winsorize_f64 64-bit N=60000");
    }

    if (auto fn = lib.sym<FnElSpa>("quickmaffs_el_spa_cr2_f64")) {
        constexpr size_t H = 12, G = 4;
        std::vector<double> scores(H * G);
        for (size_t h = 0; h < H; ++h)
            for (size_t g = 0; g < G; ++g)
                scores[h * G + g] = (g == 0 ? 2.5 : 0.0) + (h % 2 == 0 ? 0.4 : -0.35);
        std::vector<double> pel(G), tau(G), nubm(G), nuref(G), vcr2(G), lemp(G), wadj(G);
        int rc = fn(scores.data(), nullptr, nullptr, nullptr, nullptr, H, G, 0.0, 1, 2,
                    pel.data(), tau.data(), nubm.data(), nuref.data(), vcr2.data(), lemp.data(), wadj.data());
        check(rc == 0 && std::isfinite(pel[0]) && pel[0] > 0.0 && pel[0] < 0.05 && std::isfinite(vcr2[0]),
              "survival: el_spa_cr2_f64");
    }
}

// ---------------------------------------------------------------------------
// 6. libquickmaffs_splicing
// ---------------------------------------------------------------------------
void test_splicing(const std::string& dir) {
    DynLib lib;
    if (!lib.open(lib_path(dir, "splicing"))) return;

    using FnIsa = int (*)();
    using FnBbMom = int (*)(const double*, const double*, const double*, size_t, double,
                            double*, double*, double*);
    using FnFitBb = int (*)(const double*, const double*, const double*, const double*,
                            const int32_t*, const int32_t*, size_t, size_t, size_t, double, int,
                            size_t, double, double, size_t, double*, double*, double*, double*,
                            double*, double*, double*, double*, double*, uint8_t*, int32_t*);
    using FnCondTail = int (*)(const int64_t*, const int64_t*, const double*, const double*,
                               size_t, size_t, double*);
    using FnGren = int (*)(const double*, size_t, double*, size_t*, double*, double*, double*);

    if (auto fn = lib.sym<FnIsa>("quickmaffs_splicing_isa_level")) {
        int isa = fn();
        check(isa >= 0 && isa <= 4, "splicing: isa_level");
    }

    if (auto fn = lib.sym<FnBbMom>("quickmaffs_bb_huber_moments_f64")) {
        const double nn[3] = {10.0, 50.0, 200.0};
        const double psi[3] = {0.2, 0.5, 0.8};
        const double rho[3] = {0.0, 0.05, 0.2};
        double a[3]{}, m[3]{}, q2[3]{};
        int rc = fn(nn, psi, rho, 3, 1.8, a, m, q2);
        check(rc == 0 && std::isfinite(a[1]) && a[1] > 0.0 && q2[1] > 0.0,
              "splicing: bb_huber_moments_f64");
    }

    if (auto fn = lib.sym<FnFitBb>("quickmaffs_fit_huber_bb_f64")) {
        constexpr size_t E = 4, N = 16, F = 2;
        std::vector<double> k_inc(E * N), n_tot(E * N, 40.0), X(N * F);
        std::vector<int32_t> grp(N), cl(N);
        const double c_vec[F] = {0.0, 1.0};
        for (size_t i = 0; i < N; ++i) {
            int arm = (i >= N / 2) ? 1 : 0;
            X[i * F + 0] = 1.0;
            X[i * F + 1] = static_cast<double>(arm);
            grp[i] = arm;
            cl[i] = static_cast<int32_t>(i / 2);
            for (size_t e = 0; e < E; ++e) {
                k_inc[e * N + i] = (e == 0 && arm == 1) ? 30.0 : 12.0;
            }
        }
        std::vector<double> beta(E * F), dl(E), se(E), sem(E), t(E), df(E), p(E), rho(E * 2), sw(N);
        std::vector<uint8_t> conv(E);
        std::vector<int32_t> niter(E);
        int rc = fn(k_inc.data(), n_tot.data(), X.data(), c_vec, grp.data(), cl.data(),
                    E, N, F, 1.8, 0, 50, 1e-8, 8.0, 2,
                    beta.data(), dl.data(), se.data(), sem.data(), t.data(), df.data(), p.data(),
                    rho.data(), sw.data(), conv.data(), niter.data());
        check(rc == 0 && std::isfinite(dl[0]) && dl[0] > 1.0 && std::isfinite(p[0]),
              "splicing: fit_huber_bb_f64");
    }

    if (auto fn = lib.sym<FnCondTail>("quickmaffs_bb_cond_tail_f64")) {
        const int64_t s1[2] = {35, 20}, stot[2] = {40, 40};
        const double q0[2] = {0.5, 0.5}, tau[2] = {0.05, 0.05};
        double out[2]{};
        int rc = fn(s1, stot, q0, tau, 2, 1, out);
        check(rc == 0 && out[0] > 0.0 && out[0] < 0.05 && out[1] > 0.5,
              "splicing: bb_cond_tail_f64");
    }

    if (auto fn = lib.sym<FnGren>("quickmaffs_grenander_lcm_f64")) {
        const double p_bin[5] = {0.01, 0.05, 0.20, 0.50, 0.90};
        double y0 = 0.0, dx[6]{}, dy[6]{}, sl[6]{};
        size_t nseg = 0;
        int rc = fn(p_bin, 5, &y0, &nseg, dx, dy, sl);
        check(rc == 0 && nseg >= 1 && nseg <= 6 && std::isfinite(sl[0]),
              "splicing: grenander_lcm_f64");
    }
}

// ---------------------------------------------------------------------------
// 7. libquickmaffs_manifold
// ---------------------------------------------------------------------------
void test_manifold(const std::string& dir) {
    DynLib lib;
    if (!lib.open(lib_path(dir, "manifold"))) return;

    using FnIsa = int (*)();
    using FnHodge = int (*)(int64_t, int64_t, int64_t, const double*, const double*,
                            const double*, const double*, const int32_t*, int, int,
                            double*, double*, double*, double*);
    using FnAccum = int (*)(int64_t, int, int, int64_t, int64_t, const double*, const int32_t*,
                            const int64_t*, const int32_t*, const int32_t*, const double*,
                            int, int, double*, double*, double*, double*, double*, double*, int64_t*);
    using FnPaired = int (*)(int64_t, int64_t, int, const double*, const double*,
                             const double*, const double*, const double*, const double*,
                             const double*, const double*, const double*, const double*,
                             double, int, int, double*, double*, double*, double*, double*,
                             int8_t*, double*, double*, double*);
    using FnAsh = int (*)(int64_t, int, const double*, const double*, const double*,
                          int, double, int, double*, double*, double*);

    if (auto fn = lib.sym<FnIsa>("quickmaffs_manifold_isa_level")) {
        int isa = fn();
        check(isa >= 0 && isa <= 4, "manifold: isa_level");
    }

    if (auto fn = lib.sym<FnHodge>("quickmaffs_pairwise_hodge_shifts_f64")) {
        constexpr int64_t D = 4, G = 20, NP = 2;
        std::vector<double> C(D * G, 50.0), L(D, 1000.0), k(D, 1.0), phi(D * G, 0.05);
        for (int64_t g = 0; g < G; ++g) C[1 * G + g] = 100.0;
        const int32_t pairs[NP * 2] = {0, 1, 2, 3};
        double deltas[NP]{}, curvs[NP]{}, pi0[NP]{}, asym[NP]{};
        int rc = fn(D, G, NP, C.data(), L.data(), k.data(), phi.data(), pairs, 40, 2,
                    deltas, curvs, pi0, asym);
        check(rc == 0 && std::isfinite(deltas[0]) && curvs[0] > 0.0,
              "manifold: pairwise_hodge_shifts_f64");
    }

    if (auto fn = lib.sym<FnAccum>("quickmaffs_accumulate_csr_strata_f64")) {
        // 64-bit N = 60,000 cells smoke test
        constexpr int64_t N = 60000, G = 4;
        constexpr int K = 2, D = 4;
        std::vector<int64_t> indptr(N + 1, 0);
        std::vector<int32_t> indices(N), donor(N), stratum(N);
        std::vector<double> data(N, 2.0), ell(N, 10.0);
        for (int64_t c = 0; c < N; ++c) {
            indptr[c + 1] = c + 1;
            indices[static_cast<size_t>(c)] = static_cast<int32_t>(c % G);
            donor[static_cast<size_t>(c)] = static_cast<int32_t>(c % D);
            stratum[static_cast<size_t>(c)] = static_cast<int32_t>((c / D) % K);
        }
        const size_t KD = static_cast<size_t>(K) * static_cast<size_t>(D);
        const size_t KDG = KD * static_cast<size_t>(G);
        std::vector<double> C_out(KDG), Q_out(KDG), CYe_out(KDG), L_out(KD), S2_out(KD), T3_out(KD);
        std::vector<int64_t> cnt_out(KD);
        int rc = fn(N, K, D, G, N, data.data(), indices.data(), indptr.data(),
                    donor.data(), stratum.data(), ell.data(), 1, 2,
                    C_out.data(), Q_out.data(), CYe_out.data(), L_out.data(),
                    S2_out.data(), T3_out.data(), cnt_out.data());
        int64_t tot_cnt = 0;
        for (size_t b = 0; b < KD; ++b) tot_cnt += cnt_out[b];
        check(rc == 0 && tot_cnt == N && C_out[0] > 0.0,
              "manifold: accumulate_csr_strata_f64 64-bit N=60000");
    }

    if (auto fn = lib.sym<FnPaired>("quickmaffs_paired_schur_cr2_f64")) {
        constexpr int64_t D = 8, G = 4;
        constexpr int P = 2;
        std::vector<double> Cn(D * G, 30.0), Cp(D * G, 30.0);
        std::vector<double> Ln(D, 500.0), Lp(D, 500.0), kn(D, 1.0), kp(D, 1.0);
        std::vector<double> phin(D * G, 0.05), phip(D * G, 0.05);
        std::vector<double> X(D * P);
        const double c_vec[P] = {0.0, 1.0};
        for (int64_t d = 0; d < D; ++d) {
            double arm = (d >= D / 2) ? 1.0 : 0.0;
            X[static_cast<size_t>(d) * P + 0] = 1.0;
            X[static_cast<size_t>(d) * P + 1] = arm;
            Cn[static_cast<size_t>(d) * G + 0] = 30.0 + static_cast<double>(d % 3) * 2.0;
            Cp[static_cast<size_t>(d) * G + 0] = (arm > 0.5 ? 150.0 : 30.0) + static_cast<double>((d + 1) % 3) * 3.0;
        }
        std::vector<double> beta(P * G), est(G), vm(G), vcr2(G), dfbm(G);
        std::vector<int8_t> testable(G);
        int rc = fn(D, G, P, Cn.data(), Cp.data(), Ln.data(), Lp.data(), kn.data(), kp.data(),
                    phin.data(), phip.data(), X.data(), c_vec, 0.0, 25, 2,
                    beta.data(), est.data(), vm.data(), vcr2.data(), dfbm.data(), testable.data(),
                    nullptr, nullptr, nullptr);
        check(rc == 0 && testable[0] == 1 && std::isfinite(est[0]) && est[0] > 0.5,
              "manifold: paired_schur_cr2_f64");
    }

    if (auto fn = lib.sym<FnAsh>("quickmaffs_asymmetric_ash_em_f64")) {
        constexpr int64_t NV = 32;
        constexpr int K = 5;
        std::vector<double> bv(NV), se(NV, 0.25);
        for (int64_t i = 0; i < NV; ++i) bv[static_cast<size_t>(i)] = (i % 4 == 0 ? 1.5 : 0.05);
        const double w_grid[K] = {0.1, 0.25, 0.5, 1.0, 2.0};
        std::vector<double> pm(NV), psd(NV), lfsr(NV);
        int rc = fn(NV, K, bv.data(), se.data(), w_grid, 200, 1e-7, 2, pm.data(), psd.data(), lfsr.data());
        check(rc == 0 && std::isfinite(pm[0]) && psd[0] >= 0.0 && lfsr[0] >= 0.0 && lfsr[0] <= 1.0,
              "manifold: asymmetric_ash_em_f64");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = (argc > 1 && argv[1] && argv[1][0] != '\0') ? argv[1] : "native";
    std::printf("QuickMAFFS v1.1.0 Native Host ASan/LSan/UBSan Suite (dir=%s)\n", dir.c_str());

    test_core(dir);
    test_sparse(dir);
    test_linalg(dir);
    test_exact(dir);
    test_survival(dir);
    test_splicing(dir);
    test_manifold(dir);

    std::printf("Summary: %d passed, %d failed\n", g_checks_passed, g_checks_failed);
    return (g_checks_failed == 0 && g_checks_passed > 0) ? 0 : 1;
}
