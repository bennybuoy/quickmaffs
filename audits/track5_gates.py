"""Paired protein-matrix simulations. Run with PYTHONPATH=. and OMP_NUM_THREADS=2."""
import json
import argparse
import sys

sys.modules["scipy"] = None
import numpy as np
from quickmaffs._special import t_sf_two_sided
from quickmaffs import run_bridge_tmt_proteomics as bridge, run_glmm_dataframe as mixed


def simulate(seed, g=32):
    rng = np.random.default_rng(seed)
    b = 12
    plex = np.repeat(np.arange(b), 9)
    ref = np.arange(len(plex)) % 9 == 8
    # Alternate 6:2 and 2:6 allocations, with a pooled reference in slot 9.
    arm = np.tile([0]*6+[1]*2+[0]+[0]*2+[1]*6+[0], b//2)
    design = np.column_stack((np.ones(len(arm)), arm))
    y = 20 + rng.normal(size=(g, b))[:, plex] + rng.normal(0, .35, (g, len(plex)))
    y[:, ref] += rng.normal(0, 1, (g, b))
    def fit(a):
        return bridge(a, design, [0, 1], plex, ref)
    null = fit(y)
    dropout_null = y.copy()
    dropout_null[:,ref & (plex < 3)] = np.nan
    missing = fit(dropout_null)
    truth = rng.normal(size=g)
    y += truth[:, None]*arm
    y[:, ref & (plex < 3)] = np.nan
    res = fit(y)
    norm = y - y[:, ref][:, plex]
    naive = np.nanmean(norm[:, arm == 1], 1) - np.nanmean(norm[:, ~ref & (arm == 0)], 1)
    row = dict(bridge_bh_fwer=bool(null['q_bh'].min() <= .05), bridge_fwer=bool(null['p_fwer'].min() <= .05),
               missing_bridge_fwer=bool(missing['p_fwer'].min() <= .05),
               bridge_true_positives=int(((res['p_fwer']<=.05) & (abs(truth)>=1)).sum()),
               bridge_strong_effects=int((abs(truth)>=1).sum()),
               retained=int(res['n_obs_clinical'].min()), total=int((~ref).sum()),
               mse=float(np.mean((res['delta']-truth)**2)),
               naive=float(np.mean((naive-truth)**2)),
               bridge_masked=int(null['status'].sum()+res['status'].sum()+missing['status'].sum()))
    k = 24
    ids = np.repeat(np.arange(k), 6)
    t = np.tile([-1., -1., 0., 0., 1., 1.], k)
    x = np.column_stack((np.ones(len(ids)), t))
    plate = (np.arange(len(t)) + ids) % 6
    u, v = rng.normal(size=(2, g, k))
    noise = rng.normal(0, .5, (g, len(t)))
    for case, kw in [('slope', dict(Z=x)), ('nested', dict(batch_id=ids//4, topology='nested')),
                     ('crossed', dict(batch_id=plate, topology='crossed'))]:
        y = u[:, ids] + noise
        if case == 'slope':
            y += (.7*u+.7*v)[:, ids]*t
            coef = y@t/(t@t)
            residual = y - y.mean(1, keepdims=True) - coef[:, None]*t
            se = np.sqrt((residual**2).sum(1)/(len(t)-2)/(t@t))
            row['iid_fwer'] = bool(t_sf_two_sided(coef/se,len(t)-2).min() <= .05/g)
        else:
            y += rng.normal(size=(g, 6))[:, kw['batch_id']]
        def fit_model(ix, scale):
            opts = {key: val[ix] if isinstance(val, np.ndarray) else val for key, val in kw.items()}
            return mixed(y[:, ix], x[ix]*scale, np.array([0., 1.])*scale, ids[ix], **opts)
        a = fit_model(slice(None), 1.)
        row[case+'_bh_fwer'] = bool(a['q_bh'].min() <= .05)
        row[case+'_fwer'] = bool(a['p_fwer'].min() <= .05)
        row[case+'_masked'] = int(a['status'].sum())
        # Positive control reuses exactly the null draws and adds a slope of two.
        baseline = y
        y = baseline + 2*t
        positive = fit_model(slice(None), 1.)
        row[case+'_positive'] = int((positive['p_fwer'] <= .05).sum())
        y = baseline
        if seed == 0:
            for label, ix, scale in [('scale', slice(None), [1e-6, 1e6]),
                                     ('permute', rng.permutation(len(ids)), 1.)]:
                other = fit_model(ix, scale)
                row[case+'_'+label] = max(float(np.max(abs(a[key]-other[key])))
                                          for key in a['summary_dict'])
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    start = parser.parse_args().start
    rows = [simulate(i) for i in range(start,start+20)]
    summary = {k: float(np.mean([r[k] for r in rows])) if k.endswith('_fwer') or k in ('mse','naive')
               else sum(r.get(k, 0) for r in rows) for k in rows[0]}
    summary['mse_reduction'] = 1-summary['mse']/summary['naive']
    print(json.dumps(dict(start=start, summary=summary, seeds=rows), indent=2, allow_nan=False))
    for key in ["bridge", "missing_bridge", "slope", "nested", "crossed"]:
        assert summary[key+"_fwer"] <= .05
    assert summary["retained"] == summary["total"] and summary["mse_reduction"] >= .5
    assert not any(v for k,v in summary.items() if k.endswith(("_masked","_scale","_permute")))
