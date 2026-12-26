#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

// A dependency among column-scaled row differences gives a candidate
// constant. Eliminate on maximum residual row pivots, tracking coefficients.
template <typename Value>
static std::vector<double> implicit_intercept(size_t n, size_t f, Value x) {
    std::vector<bool> covered(n);
    std::vector<double> partition(f);
    for (size_t j = 0; j < f; ++j) {
        double level = 0.;
        bool disjoint = true;
        for (size_t i = 0; i < n; ++i) {
            double value = x(i,j);
            if (!value) continue;
            if (covered[i] || (level && level != value)) { disjoint = false; break; }
            level = value;
        }
        if (disjoint && level) {
            partition[j] = 1./level;
            for (size_t i = 0; i < n; ++i) if (x(i,j)) covered[i] = true;
        }
    }
    if (n && std::all_of(covered.begin(), covered.end(), [](bool v){ return v; })) return partition;
    std::vector<double> scales(f), origins(f);
    std::vector<size_t> order, pivots;
    std::vector<std::vector<double>> basis, coefficients;
    for (size_t j = 0; n && j < f; ++j) {
        for (size_t i = 0; i < n; ++i)
            scales[j] = std::max(scales[j], std::abs(x(i,j) - x(0,j)));
        if (scales[j] > 0.) {
            origins[j] = std::abs(x(0,j)) / scales[j];
            order.push_back(j);
        } else scales[j] = 1.;
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return origins[a] < origins[b]; });
    for (size_t j : order) {
        std::vector<double> v(n), u(f);
        for (size_t i = 0; i < n; ++i) v[i] = (x(i,j) - x(0,j)) / scales[j];
        u[j] = 1.;
        for (size_t k = 0; k < basis.size(); ++k) {
            double multiple = v[pivots[k]];
            for (size_t i = 0; i < n; ++i) v[i] -= multiple * basis[k][i];
            for (size_t h = 0; h < f; ++h) u[h] -= multiple * coefficients[k][h];
        }
        size_t pivot = std::max_element(v.begin(), v.end(),
            [](double a, double b){ return std::abs(a) < std::abs(b); }) - v.begin();
        const double divisor = v[pivot];
        if (std::abs(divisor) > std::numeric_limits<double>::epsilon() * std::max(n,f)) {
            for (auto &value : v) value /= divisor;
            for (auto &value : u) value /= divisor;
            pivots.push_back(pivot);
            basis.push_back(std::move(v));
            coefficients.push_back(std::move(u));
            continue;
        }
        double level = 0.;
        for (size_t h = 0; h < f; ++h) {
            u[h] /= scales[h];
            level += x(0,h) * u[h];
        }
        if (!level) continue;
        for (auto &value : u) value /= level;
        bool verified = true;
        for (size_t i = 0; i < n && verified; ++i) {
            double fitted = 0.;
            for (size_t h = 0; h < f; ++h) fitted += x(i,h) * u[h];
            verified = std::abs(fitted - 1.) <= 1e-10;
        }
        if (verified) return u;
    }
    return {};
}

inline double predictor_step(const double* x, size_t n, const std::vector<double>& delta) {
    double peak = 0.;
    for (size_t i = 0; i < n; ++i)
        peak = std::max(peak, std::abs(std::inner_product(delta.begin(), delta.end(), x+i*delta.size(), 0.)));
    return peak;
}

// Rank-revealing QR on the covered, equilibrated design. Track coefficient
// operations alongside each column so a dependent column gives an explicit
// null direction, both for estimability and for minimum-norm reconstruction.
struct ObservedBasis {
    size_t rank = 0;
    bool estimable = true;
    std::vector<size_t> dropped;
    std::vector<std::vector<double>> nulls;

    std::vector<std::vector<double>> coordinates;

    void restore(double* beta) const {
        std::vector<double> result(coordinates.size());
        for (size_t j = 0; j < coordinates.size(); ++j)
            for (size_t k = 0; k < coordinates[j].size(); ++k)
                result[k] += beta[j] * coordinates[j][k];
        std::copy(result.begin(), result.end(), beta);
    }

    void minimum_norm(double* beta) const {
        for (const auto& v : nulls) {
            const double a = std::inner_product(v.begin(), v.end(), beta, 0.);
            for (size_t j = 0; j < v.size(); ++j) beta[j] -= a*v[j];
        }
    }
};

template<typename Value>
ObservedBasis observed_basis(size_t n, size_t f, Value x, const std::vector<double>& c,
                            const std::vector<double>& scales, const std::vector<double>& shifts,
                            const std::vector<double>& constant) {
    ObservedBasis result;
    std::vector<std::vector<double>> columns, coefficients;
    std::vector<std::vector<double>> residuals(f, std::vector<double>(n));
    std::vector<size_t> remaining(f), independent;
    std::iota(remaining.begin(), remaining.end(), 0);
    for (size_t j = 0; j < f; ++j)
        for (size_t i = 0; i < n; ++i) residuals[j][i] = x(i,j);
    const double eps_mgs = 1024.0 * std::numeric_limits<double>::epsilon() * std::sqrt(double(std::max<size_t>(n, 1)));
    double c_max = 0.0;
    for (size_t h = 0; h < f; ++h) c_max = std::max(c_max, std::abs(c[h]));
    while (!remaining.empty()) {
        auto energy = [&](size_t j) {
            return std::inner_product(residuals[j].begin(), residuals[j].end(), residuals[j].begin(), 0.);
        };
        const auto pivot = std::max_element(remaining.begin(), remaining.end(),
            [&](size_t a, size_t b){ return energy(a) < energy(b); });
        const size_t j = *pivot;
        remaining.erase(pivot);
        std::vector<double> v(n), b(f), err_b(f, 0.0);
        b[j] = 1.;
        for (size_t i = 0; i < n; ++i) v[i] = x(i,j);
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t k = 0; k < columns.size(); ++k) {
                const double v_norm = std::sqrt(std::inner_product(v.begin(), v.end(), v.begin(), 0.));
                const double a = std::inner_product(v.begin(), v.end(), columns[k].begin(), 0.);
                const double step_err = eps_mgs * v_norm;
                for (size_t i = 0; i < n; ++i) v[i] -= a * columns[k][i];
                for (size_t h = 0; h < f; ++h) {
                    const double ck = std::abs(coefficients[k][h]);
                    err_b[h] += step_err * ck + eps_mgs * std::abs(a) * ck;
                    b[h] -= a * coefficients[k][h];
                }
            }
        }
        double norm = std::sqrt(std::inner_product(v.begin(), v.end(), v.begin(), 0.));
        if (norm > std::numeric_limits<double>::epsilon()*std::max(n,f)*std::sqrt(double(n))) {
            for (double& z : v) z /= norm;
            for (double& z : b) z /= norm;
            for (size_t other : remaining) {
                auto& r = residuals[other];
                const double proj = std::inner_product(v.begin(), v.end(), r.begin(), 0.);
                for (size_t i = 0; i < n; ++i) r[i] -= proj*v[i];
            }
            independent.push_back(j);
            columns.push_back(std::move(v));
            coefficients.push_back(std::move(b));
            continue;
        }
        result.dropped.push_back(j);
        double err = 0., bound = 0.;
        if (c_max > 0.0 && std::isfinite(c_max)) {
            for (size_t h = 0; h < f; ++h) {
                const double ch = c[h] / c_max;
                err += b[h] * ch;
                bound += (1e-8 * std::abs(b[h]) + err_b[h]) * std::abs(ch);
            }
            result.estimable &= std::abs(err) <= bound;
        } else if (!std::isfinite(c_max)) {
            result.estimable = false;
        }
        for (size_t h = 0; h < f; ++h) b[h] /= scales[h];
        const double correction = std::inner_product(b.begin(), b.end(), shifts.begin(), 0.);
        for (size_t h = 0; h < f; ++h) b[h] -= constant[h]*correction;
        result.minimum_norm(b.data());
        norm = 0.;
        for (double value : b) norm = std::hypot(norm, value);
        if (norm > 0.) {
            for (double& z : b) z /= norm;
            result.nulls.push_back(std::move(b));
        }
    }
    result.coordinates.resize(f);
    for (size_t k = 0; k < independent.size(); ++k) {
        const size_t j = independent[k];
        result.coordinates[j] = std::move(coefficients[k]);
        for (double& a : result.coordinates[j]) a *= std::sqrt(double(n));
    }
    result.rank = columns.size();
    return result;
}

// Test for a nonnegative predictor direction supported only on zero-count
// rows. Work in the orthonormal predictor basis from the leverage calculation.
inline bool empty_arm_direction(const std::vector<std::vector<double>>& q, const double* y, size_t n) {
    if (q.empty() || std::none_of(y,y+n,[](double v){ return v == 0.; })) return false;
    const size_t rank = q.size();
    std::vector<std::vector<double>> positive;
    std::vector<double> row(rank), direction(rank);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < rank; ++j) row[j] = q[j][i];
        if (y[i] == 0.) {
            for (size_t j = 0; j < rank; ++j) direction[j] += row[j];
            continue;
        }
        for (int pass = 0; pass < 2; ++pass) for (const auto& v : positive) {
            const double a = std::inner_product(row.begin(), row.end(), v.begin(), 0.);
            for (size_t j = 0; j < rank; ++j) row[j] -= a*v[j];
        }
        const double norm = std::sqrt(std::inner_product(row.begin(), row.end(), row.begin(), 0.));
        if (norm > 1e-10) {
            for (double& z : row) z /= norm;
            positive.push_back(row);
            if (positive.size() == rank) return false;
        }
    }
    for (const auto& v : positive) {
        const double a = std::inner_product(direction.begin(), direction.end(), v.begin(), 0.);
        for (size_t j = 0; j < rank; ++j) direction[j] -= a*v[j];
    }
    double lo = 0., hi = 0.;
    for (size_t i = 0; i < n; ++i) {
        double eta = 0.;
        for (size_t j = 0; j < rank; ++j) eta += q[j][i]*direction[j];
        lo = std::min(lo, eta);
        hi = std::max(hi, eta);
    }
    return hi > 1e-9 && lo >= -1e-8*hi;
}
