// Shared by the dense and CSR translation units after their SPD solver.
template<typename Groups, typename Mean>
void trended_model_variance(const std::vector<double>& mean, const std::vector<uint8_t>& apply,
    const std::vector<double>& phi, const Groups& group, const std::vector<double>& sw,
    const double* x, const double* contrast, size_t f, size_t k_count, Mean fitted,
    std::vector<double>& result) {
    std::vector<double> abundance;
    for (size_t g = 0; g < mean.size(); ++g)
        if (apply[g]) abundance.push_back(std::log1p(mean[g]));
    std::sort(abundance.begin(), abundance.end());
    const size_t bins = std::clamp<size_t>(abundance.size()/50, 1, 10);
    std::vector<double> edges;
    for (size_t j = 1; j < bins; ++j) {
        const double pos = double(j)*(abundance.size()-1)/bins;
        const size_t lo = static_cast<size_t>(pos);
        edges.push_back(abundance[lo] + (pos-lo)*(abundance[lo+1]-abundance[lo]));
    }
    std::vector<std::vector<size_t>> rows(bins);
    for (size_t g = 0; g < mean.size(); ++g)
        if (apply[g]) rows[std::lower_bound(edges.begin(), edges.end(), std::log1p(mean[g]))-edges.begin()].push_back(g);
    std::vector<double> gram(f*f), l(f*f), tmp(f), v(f), trend(k_count);
    for (const auto& genes : rows) {
        if (genes.empty()) continue;
        std::vector<double> values(genes.size());
        for (size_t k = 0; k < k_count; ++k) {
            for (size_t i = 0; i < genes.size(); ++i) values[i] = phi[genes[i]*k_count+k];
            trend[k] = median_vec(values);
        }
        for (size_t g : genes) {
            std::fill(gram.begin(), gram.end(), 0.);
            for (size_t i = 0; i < sw.size(); ++i) {
                const double mu = fitted(g,i), w = sw[i]*mu/(1+trend[group[i]]*mu);
                for (size_t j = 0; j < f; ++j)
                    for (size_t k = 0; k < f; ++k) gram[j*f+k] += w*x[i*f+j]*x[i*f+k];
            }
            solve_spd_with_ridge(gram.data(), contrast, f, 1e-8, l, tmp, v);
            result[g] = std::inner_product(v.begin(), v.end(), contrast, 0.);
        }
    }
}

// Compute smooth energy-weighted effective arm size for each dispersion group.
// For a group carrying fraction share = E_{k,s} / E_{tot,s} of side s contrast energy,
// its effective shape scale is (Kish_support_{k,s}) / share, which equals n_k when group k
// is the sole group on side s and smoothly diverges to +inf as its loading approaches 0.
inline std::vector<double> compute_active_arm_supports(
    const std::vector<double>& design_load,
    double total_energy,
    const std::vector<size_t>& group_inv,
    size_t k_count,
    double small_arm
) {
    std::vector<double> mass_pos(k_count, 0.0), energy_pos(k_count, 0.0);
    std::vector<double> mass_neg(k_count, 0.0), energy_neg(k_count, 0.0);
    double total_pos_e = 0.0, total_neg_e = 0.0;
    const size_t n = design_load.size();
    for (size_t i = 0; i < n; ++i) {
        const size_t kk = group_inv[i];
        const double dl = design_load[i];
        if (dl > 0.0) {
            mass_pos[kk] += dl;
            energy_pos[kk] += dl * dl;
            total_pos_e += dl * dl;
        } else if (dl < 0.0) {
            const double adl = -dl;
            mass_neg[kk] += adl;
            energy_neg[kk] += adl * adl;
            total_neg_e += adl * adl;
        }
    }
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> arm_eff(k_count, inf);
    const double side_thresh = 1e-12 * total_energy;
    bool any_finite = false;
    for (size_t kk = 0; kk < k_count; ++kk) {
        double arm_k = inf;
        if (energy_pos[kk] > 0.0 && total_pos_e > side_thresh) {
            const double share = energy_pos[kk] / total_pos_e;
            arm_k = std::min(arm_k, (mass_pos[kk] * mass_pos[kk]) / (energy_pos[kk] * share));
        }
        if (energy_neg[kk] > 0.0 && total_neg_e > side_thresh) {
            const double share = energy_neg[kk] / total_neg_e;
            arm_k = std::min(arm_k, (mass_neg[kk] * mass_neg[kk]) / (energy_neg[kk] * share));
        }
        arm_eff[kk] = arm_k;
        if (std::isfinite(arm_k)) any_finite = true;
    }
    if (!any_finite) {
        std::fill(arm_eff.begin(), arm_eff.end(), small_arm);
    }
    return arm_eff;
}

// The log of a Gamma(k) arm mean has exact variance trigamma(k) (vs delta-method 1/k)
// and excess kurtosis psi_3(k)/psi_1(k)^2 ~ 2/k, matching Student-t df = 4 + 3*k.
// For unmoderated single-gene small-N fits (kurtosis_bound=false), retain df <= max(1, k).
inline void correct_arm_variance(double k, double& variance, double& df, bool kurtosis_bound = true) {
    if (k < 20.) {
        variance *= std::max(1., k*trigamma_exact(k)/(20.*trigamma_exact(20.)));
        df = std::min(df, kurtosis_bound ? (4.0 + 3.0 * k) : std::max(1., k));
    }
}
