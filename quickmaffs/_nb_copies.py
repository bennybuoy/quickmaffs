"""Exact-copy sample selection for the vectorized NB fitter."""
import numpy as np


def _classes(fields):
    values = np.column_stack(fields).astype(np.float64, copy=False)
    values[values == 0] = 0.0
    # Comparing bits also keeps identical copies of invalid (NaN) observations
    # together, so they cannot change the weight pilot for valid genes.
    return np.unique(values.view(np.uint64), axis=0, return_inverse=True)[1].ravel()


def _pilot_weights(ids, keep, inverse, initial):
    if initial is None or keep is None:
        return initial
    pilot = initial[keep]
    copies = len(ids) // len(keep)
    for label in np.unique(ids[pilot[inverse] != initial]):
        samples = initial[ids == label]
        values, subtype, freq = np.unique(samples, return_inverse=True, return_counts=True)
        # Preserve the pilot-weight distribution whenever it fits on the
        # retained observations. Otherwise preserve its total score weight.
        if np.all(freq % copies == 0):
            seen = np.zeros_like(freq)
            selected = []
            for j in subtype:
                if seen[j] % copies == 0:
                    selected.append(values[j])
                seen[j] += 1
            pilot[ids[keep] == label] = selected
        else:
            pilot[ids[keep] == label] = sum(values * (freq / len(samples)))
    return pilot


def _selection(ids):
    freq = np.bincount(ids)
    copies = np.gcd.reduce(freq)
    if copies == 1:
        return None, None
    seen = np.zeros_like(freq)
    representative = np.empty_like(freq)
    keep = []
    inverse = np.empty_like(ids)
    for i, label in enumerate(ids):
        if seen[label] % copies == 0:
            representative[label] = len(keep)
            keep.append(i)
        inverse[i] = representative[label]
        seen[label] += 1
    return np.array(keep), inverse


class _Captured(Exception):
    """Stop a rectangular fit when it reaches the next population estimate."""


class _PopulationFit:
    """Collect each gene on its own samples and resume at the shared prior."""

    def __init__(self, stages, collecting, rows):
        self.stages = stages
        self.collecting = collecting
        self.rows = rows
        self.step = 0

    def cached(self):
        return self.step < len(self.stages)

    def __call__(self, *values):
        if self.cached():
            result = tuple(a.copy() for a in self.stages[self.step])
            self.step += 1
            return result
        if not self.collecting:
            self.collecting.extend(np.empty_like(a) for a in values)
        for dest, value in zip(self.collecting, values):
            dest[self.rows] = value[self.rows]
        raise _Captured


def fit_reduced_panel(y, x, offset, groups, clusters, use_weights, fit):
    genes, n = y.shape
    design = _classes([clusters, x] if groups is None else [clusters, x, groups])
    if np.gcd.reduce(np.bincount(design)) == 1:
        return None

    def profiles(g, strata):
        return _classes((strata, offset[g], y[g]))

    layouts = {}
    all_samples = np.arange(n)

    def select(strata, initial=None):
        layouts.clear()
        for g in range(genes):
            ids = profiles(g, strata)
            keep, inverse = _selection(ids)
            indices = all_samples if keep is None else keep
            pilot = _pilot_weights(ids, keep, inverse, initial)
            key = (None if keep is None else keep.tobytes(), None if pilot is None else pilot.tobytes())
            if key not in layouts:
                layouts[key] = (indices, pilot, [])
            layouts[key][2].append(g)

    strata = design
    select(strata)
    if len(layouts) == 1 and (None, None) in layouts:
        return None

    weights = None
    if use_weights:
        # Weight estimation is a panel statistic. Evaluate its two existing
        # pilots on whole-sample replicates, then freeze the weights before
        # defining each gene's own profile.
        joint = design
        for g in range(genes):
            joint = profiles(g, joint)
            if np.gcd.reduce(np.bincount(joint)) == 1:
                break
        keep, expand = _selection(joint)
        if keep is not None and len(layouts) == 1 and (keep.tobytes(), None) in layouts:
            result = fit(keep)
            for key in ('sample_weights', 'mu', 'phi_mat'):
                result[key] = result[key][..., expand]
            result['_copy_keep'] = keep.copy()
            result['_copy_expand'] = expand.copy()
            return result
        weights = fit(all_samples if keep is None else keep, weight_pilot=True)
        if expand is not None:
            weights = tuple(w[expand] for w in weights)
        strata = _classes((design, weights[1]))
        select(strata, weights[0])

    # Each checkpoint collects only the training rows fitted on their own
    # sample lists. Feed those rows back to the ordinary dispersion, variance
    # and Firth prior code, in original gene order.
    history = []
    while True:
        collected = []
        merged = {}
        for keep, pilot, rows in layouts.values():
            mixed = len(layouts) > 1
            pool = _PopulationFit(history, collected, rows) if mixed else None
            owned = None
            if mixed:
                owned = np.zeros(genes, dtype=bool)
                owned[rows] = True
            try:
                result = fit(keep, owned=owned, pool=pool, fixed_weights=(
                    None if weights is None else (pilot, weights[1][keep])))
            except _Captured:
                continue
            for key, value in result.items():
                if key in ('sample_weights', 'mu', 'phi_mat', 'n_clusters'):
                    continue
                if key not in merged:
                    merged[key] = np.empty_like(value)
                merged[key][rows] = value[rows]
            for g in rows:
                # Expand through this gene's own profiles, including when
                # different genes retain the same indices for different reasons.
                _, inverse = _selection(profiles(g, strata))
                for key in ('mu', 'phi_mat'):
                    if key not in merged:
                        merged[key] = np.empty((genes, n))
                    merged[key][g] = result[key][g] if inverse is None else result[key][g, inverse]
        if not collected:
            merged['n_clusters'] = np.array([len(np.unique(clusters))])
            merged['sample_weights'] = np.ones(n) if weights is None else weights[1]
            merged['_copy_reduced_per_gene'] = True
            return merged
        history.append(collected)
