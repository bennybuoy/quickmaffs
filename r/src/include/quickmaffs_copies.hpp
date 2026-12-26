// Exact-copy reduction shared by the dense and CSR NB entry points.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <numeric>
#include <utility>
#include <vector>

namespace nb_copies {
using Index = std::vector<size_t>;

template<class Field>
Index refine(const Index& strata, Field value) {
    std::map<std::pair<size_t, uint64_t>, size_t> classes;
    Index out(strata.size());
    for (size_t i = 0; i < out.size(); ++i) {
        const double v = value(i);
        uint64_t bits = 0;
        if (v != 0) std::memcpy(&bits, &v, sizeof(bits));
        out[i] = classes.emplace(std::make_pair(strata[i], bits), classes.size()).first->second;
    }
    return out;
}

inline size_t copies(const Index& ids) {
    Index freq(*std::max_element(ids.begin(), ids.end()) + 1);
    for (auto id : ids) ++freq[id];
    return std::accumulate(freq.begin(), freq.end(), size_t(0),
                           [](auto a, auto b) { return std::gcd(a, b); });
}

inline Index select(const Index& ids, Index* inverse = nullptr) {
    const auto m = copies(ids);
    if (m == 1) return {};
    Index keep, seen(ids.size()), representative(ids.size());
    if (inverse) inverse->resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const size_t id = ids[i];
        if (seen[id]++ % m == 0) {
            representative[id] = keep.size();
            keep.push_back(i);
        }
        if (inverse) (*inverse)[i] = representative[id];
    }
    return keep;
}

template<class T>
std::vector<T> take(const T* src, const Index& keep, size_t width = 1) {
    std::vector<T> out;
    if (src) {
        out.reserve(keep.size()*width);
        for (size_t i : keep) out.insert(out.end(), src+i*width, src+(i+1)*width);
    }
    return out;
}

// Pilot IRLS weights may differ within a tied final-weight profile. Preserve
// their empirical distribution if it fits, or its mean if it does not.
inline std::vector<double> pilot_weights(const Index& ids, const Index& keep,
        const Index& inverse, const std::vector<double>& initial) {
    if (keep.empty() || initial.empty()) return {};
    auto pilot = take(initial.data(), keep);
    std::map<size_t, Index> affected;
    for (size_t i = 0; i < ids.size(); ++i)
        if (pilot[inverse[i]] != initial[i]) affected.try_emplace(ids[i]);
    if (affected.empty()) return pilot;
    for (size_t i = 0; i < ids.size(); ++i) {
        auto pos = affected.find(ids[i]);
        if (pos != affected.end()) pos->second.push_back(i);
    }
    const size_t copies = ids.size()/keep.size();
    for (const auto& entry : affected) {
        const Index& samples = entry.second;
        std::map<double, size_t> freq;
        Index targets;
        for (auto i : samples) {
            ++freq[initial[i]];
            if (keep[inverse[i]] == i) targets.push_back(inverse[i]);
        }
        if (std::all_of(freq.begin(), freq.end(), [&](const auto& v){ return v.second % copies == 0; })) {
            std::map<double, size_t> seen;
            size_t j = 0;
            for (auto i : samples)
                if (seen[initial[i]]++ % copies == 0) pilot[targets[j++]] = initial[i];
        } else {
            double mean = 0.;
            for (auto [w, count] : freq) mean += w*(double(count)/samples.size());
            for (auto j : targets) pilot[j] = mean;
        }
    }
    return pilot;
}

// Replay only as far as the next population statistic. Each contributing gene
// supplies its own fit. Common-layout panels bypass all checkpoints.
struct Captured {};
struct Stage {
    std::vector<std::vector<double>> numbers;
    std::vector<std::vector<uint8_t>> flags;
    std::vector<std::vector<int32_t>> integers;
};
struct Context {
    std::vector<Stage> stages;
    size_t pass = 0, step = 0, genes = 0;
    const Index* rows = nullptr;
    std::vector<uint8_t> owned;
    bool owns(size_t g) const { return !mixed || owned[g]; }
    bool mixed = false, pilot = false;
    std::vector<double> first_weights, final_weights;

    bool cached() const { return mixed && step < pass; }

    void pool(std::initializer_list<std::vector<double>*> numbers,
              std::initializer_list<std::vector<uint8_t>*> flags = {},
              std::initializer_list<std::vector<int32_t>*> integers = {}) {
        if (!mixed) return;
        auto& stage = stages[step];
        auto exchange = [&](auto fields, auto& store) {
            store.resize(fields.size());
            size_t j = 0;
            for (auto field : fields) {
                auto& column = store[j++];
                if (step == pass) {
                    column.resize(field->size());
                    const size_t width = field->size() / genes;
                    for (size_t g : *rows)
                        std::copy_n(field->begin()+g*width, width, column.begin()+g*width);
                } else {
                    *field = column;
                }
            }
        };
        exchange(numbers, stage.numbers);
        exchange(flags, stage.flags);
        exchange(integers, stage.integers);
        if (step++ == pass) throw Captured{};
    }
};

struct Outputs {
    double *beta, *lfc, *se, *model, *t, *df, *p, *phi, *sw;
    uint8_t *converged;
    int32_t *iterations;
    uint8_t *testable;
};

template<class Profiles, class Fit>
int reduced(const double* x, const int32_t* donor, const int32_t* group,
            size_t n, size_t f, size_t genes, size_t k, bool weighted,
            Profiles profiles, Fit fit, Outputs out) {
    Index strata(n), all(n);
    std::iota(all.begin(), all.end(), 0);
    strata = refine(strata, [&](size_t i){ return donor[i]; });
    if (group) strata = refine(strata, [&](size_t i){ return group[i]; });
    for (size_t j = 0; j < f && copies(strata) > 1; ++j)
        strata = refine(strata, [&](size_t i){ return x[i*f+j]; });
    if (copies(strata) == 1) return 1;  // ordinary kernel

    std::vector<double> initial, final;
    using Layout = std::pair<Index, std::vector<double>>;
    std::map<Layout, Index> layouts;
    auto partition = [&] {
        layouts.clear();
        for (size_t g = 0; g < genes; ++g) {
            Index inverse;
            auto ids = profiles(strata, g);
            auto keep = select(ids, initial.empty() ? nullptr : &inverse);
            auto pilot = pilot_weights(ids, keep, inverse, initial);
            layouts[{std::move(keep), std::move(pilot)}].push_back(g);
        }
    };
    partition();
    if (layouts.size() == 1 && layouts.begin()->first.first.empty()) return 1;

    Context context;
    context.genes = genes;
    if (weighted) {
        auto joint = strata;
        for (size_t g = 0; g < genes && copies(joint) > 1; ++g) joint = profiles(joint, g);
        Index inverse;
        auto keep = select(joint, &inverse);
        if (!keep.empty() && layouts.size() == 1 && layouts.begin()->first.first == keep) {
            std::vector<double> sw(keep.size());
            Outputs compact = out;
            compact.sw = sw.data();
            int rc = fit(keep, context, compact);
            if (rc == 0 && out.sw)
                for (size_t i = 0; i < n; ++i) out.sw[i] = sw[inverse[i]];
            return rc;
        }
        context.pilot = true;
        int rc = fit(keep.empty() ? all : keep, context, out);
        if (rc) return rc;
        initial = inverse.empty() ? context.first_weights : take(context.first_weights.data(), inverse);
        final = inverse.empty() ? context.final_weights : take(context.final_weights.data(), inverse);
        context.pilot = false;
        strata = refine(strata, [&](size_t i){ return final[i]; });
        partition();
    }

    context.mixed = layouts.size() > 1;
    std::vector<double> beta(genes*f), lfc(genes), se(genes), model(genes), t(genes),
                        df(genes), p(genes), phi(genes*k);
    std::vector<uint8_t> converged(genes), testable(genes);
    std::vector<int32_t> iterations(genes);
    Outputs tmp{beta.data(), lfc.data(), se.data(), model.data(), t.data(), df.data(),
                p.data(), phi.data(), nullptr, converged.data(), iterations.data(), testable.data()};
    for (;; ++context.pass) {
        if (context.mixed) context.stages.emplace_back();
        bool captured = false;
        for (const auto& [layout, rows] : layouts) {
            const auto& keep = layout.first.empty() ? all : layout.first;
            context.rows = &rows;
            if (context.mixed) {
                context.owned.assign(genes, 0);
                for (auto g : rows) context.owned[g] = 1;
            }
            context.step = 0;
            if (weighted) {
                context.first_weights = layout.first.empty() ? initial : layout.second;
                context.final_weights = take(final.data(), keep);
            }
            try {
                int rc = fit(keep, context, tmp);
                if (rc) return rc;
            } catch (const Captured&) {
                captured = true;
                continue;
            }
            for (size_t g : rows) {
                std::copy_n(beta.data()+g*f, f, out.beta+g*f);
                if (out.phi) std::copy_n(phi.data()+g*k, k, out.phi+g*k);
                out.lfc[g] = lfc[g]; out.se[g] = se[g]; out.model[g] = model[g];
                out.t[g] = t[g]; out.df[g] = df[g]; out.p[g] = p[g];
                if (out.converged) out.converged[g] = converged[g];
                if (out.iterations) out.iterations[g] = iterations[g];
                if (out.testable) out.testable[g] = testable[g];
            }
        }
        if (!captured) break;
    }
    if (out.sw) {
        if (weighted) std::copy(final.begin(), final.end(), out.sw);
        else std::fill_n(out.sw, n, 1.);
    }
    return 0;
}
}  // namespace nb_copies
