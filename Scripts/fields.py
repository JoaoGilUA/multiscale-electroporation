"""Regional electric-field comparison for the two four-domain simulations."""
from pathlib import Path
import os

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data'
OUTPUT = ROOT / 'Output'
INPUT = DATA / 'four_domain'
OUT = OUTPUT / 'fields'
OUT.mkdir(parents=True, exist_ok=True)
DOM = ['outer', 'outer_middle', 'inner_middle', 'core']
EXPECTED = np.r_[np.arange(51) / 10, np.arange(6, 995), np.arange(9950, 10051) / 10, np.arange(1006, 1201)]



def phase(t):
    return np.select([t <= 0, t <= 2, t < 999, t <= 1005], ['zero', 'rise', 'active', 'switch'], default='post')

series = []
checks = []
for case in ['predicted', 'explicit']:
    for p in sorted((INPUT / case / 'exports').glob('*.txt')):
        header = []
        with p.open(encoding='utf-8-sig') as f:
            for l in f:
                if not l.startswith('%'):
                    break
                header.append(l.strip())
        if 'domain_averages_' not in p.name:
            continue
        domain = p.stem.split('averages_')[1]
        a = np.loadtxt(p, comments='%')
        assert a.shape == (1336, 11), (p, a.shape)
        hl = header[-1]
        unit = 'us' if 'µs' in hl or 'μs' in hl else 's' if 'Time (s)' in hl else None
        assert unit, (p, hl[:40])
        t = np.round(a[:, 0] * (1 if unit == 'us' else 1000000.0), 9)
        assert np.array_equal(t, EXPECTED), (p, 'time grid')
        assert len(set(t)) == 1336 and np.isfinite(a).all()
        refpath = ROOT / 'COMSOL' / 'Activation' / case.capitalize() / (domain + '.txt')
        ref = np.loadtxt(refpath)
        assert np.array_equal(np.round(ref[:, 0] * 1000000.0, 9), t)
        sigma = 0.2 + 0.4 * ref[:, 1]
        error = abs(a[:, 10] - sigma)
        assert error.max() < 1e-10 and a[:, 2].min() >= 0 and (a[:, 6].min() >= 0)
        assert a[:, 10].min() >= 0.2 - 1e-10 and a[:, 10].max() <= 0.6 + 1e-10
        gap = a[:, 2] - np.linalg.norm(a[:, 3:6], axis=1)
        assert gap.min() > -1e-07
        checks.append(dict(case=case, domain=domain, rows=len(a), unique_times=len(set(t)), unit=unit, missing_times=0, duplicate_times=0, max_sigma_error_S_m=float(error.max()), sigma_zero=a[0, 10], sigma_min=a[:, 10].min(), sigma_max=a[:, 10].max(), mean_norm_minus_norm_mean_min=float(gap.min())))
        z = pd.DataFrame(a[:, 1:], columns=['V_mean', 'E_mean', 'Ex_mean', 'Ey_mean', 'Ez_mean', 'J_mean', 'Jx_mean', 'Jy_mean', 'Jz_mean', 'sigma_mean'])
        z.insert(0, 'time_us', t)
        z.insert(0, 'domain', domain)
        z.insert(0, 'case', case)
        z['activation'] = ref[:, 1]
        z['sigma_prescribed'] = sigma
        z['phase'] = phase(t)
        series.append(z)
data = pd.concat(series, ignore_index=True)
data.to_csv(OUT / 'regional_timeseries.csv', index=False)
comparison = []
for d in DOM:
    p = data[(data.case == 'predicted') & (data.domain == d)].set_index('time_us')
    e = data[(data.case == 'explicit') & (data.domain == d)].set_index('time_us')
    assert p.index.equals(e.index)
    q = pd.DataFrame(dict(time_us=p.index, domain=d, E_predicted=p.E_mean.values, E_explicit=e.E_mean.values))
    q['explicit_minus_predicted_V_m'] = q.E_explicit - q.E_predicted
    q['N3_percent_explicit_minus_predicted_over_predicted'] = np.where(q.E_predicted.abs() > 1, 100 * q.explicit_minus_predicted_V_m / q.E_predicted, np.nan)
    q['relative_predicted_minus_explicit_over_explicit_percent'] = np.where(q.E_explicit.abs() > 1, -100 * q.explicit_minus_predicted_V_m / q.E_explicit, np.nan)
    q['phase'] = phase(q.time_us.to_numpy())
    comparison.append(q)
comp = pd.concat(comparison, ignore_index=True)
comp.to_csv(OUT / 'matched_case_field_comparison.csv', index=False)
ratios = []
for c in ['predicted', 'explicit']:
    p = data[data.case == c].pivot(index='time_us', columns='domain', values='E_mean')
    q = p.copy()
    for d in DOM:
        q[d + '_over_outer'] = np.where(p.outer.abs() > 1, p[d] / p.outer, np.nan)
    q['spread_percent_over_outer'] = np.where(p.outer.abs() > 1, 100 * (p.max(axis=1) - p.min(axis=1)) / p.outer, np.nan)
    q['case'] = c
    ratios.append(q.reset_index())
rat = pd.concat(ratios, ignore_index=True)
rat.to_csv(OUT / 'regional_field_ratios.csv', index=False)
sel = comp[comp.time_us.isin([0, 1, 2, 5, 500, 999, 1000, 1005, 1200])]
sel.to_csv(OUT / 'selected_times.csv', index=False)
phase_summary = comp.groupby(['domain', 'phase']).agg(n_times=('time_us', 'size'), max_absolute_difference_V_m=('explicit_minus_predicted_V_m', lambda x: abs(x).max()), mean_absolute_difference_V_m=('explicit_minus_predicted_V_m', lambda x: abs(x).mean()), max_meaningful_N3_abs_percent=('N3_percent_explicit_minus_predicted_over_predicted', lambda x: abs(x).max())).reset_index()
phase_summary.to_csv(OUT / 'phase_field_differences.csv', index=False)
active = comp[(comp.time_us > 0) & (comp.time_us < 1000)]
key = 'N3_percent_explicit_minus_predicted_over_predicted'
peak = active.loc[active[key].abs().idxmax()]
ab = comp.loc[comp.explicit_minus_predicted_V_m.abs().idxmax()]
pr = rat[(rat.case == 'predicted') & (rat.time_us > 0) & (rat.time_us < 1000)]
sp = pr.loc[pr.spread_percent_over_outer.idxmax()]

def largest(t):
    q = comp[comp.time_us == t]
    r = q.loc[q[key].abs().idxmax()]
    return dict(time_us=t, domain=r.domain, abs_N3_percent=float(abs(r[key])))
summary = dict(n_times=1336, max_sigma_error_S_m=max((x['max_sigma_error_S_m'] for x in checks)), N3_pulse_max=dict(domain=peak.domain, time_us=float(peak.time_us), signed_percent=float(peak[key]), absolute_difference_V_m=float(peak.explicit_minus_predicted_V_m)), N3_at500=largest(500), N3_at999=largest(999), maximum_absolute_case_field_difference=dict(domain=ab.domain, time_us=float(ab.time_us), difference_V_m=float(ab.explicit_minus_predicted_V_m)), predicted_pulse_max_field_spread=dict(time_us=float(sp.time_us), percent=float(sp.spread_percent_over_outer)), core_outer_500=float(pr.loc[pr.time_us == 500, 'core_over_outer'].iloc[0]))
ind = []
for d in DOM:
    p = np.loadtxt(INPUT / 'predicted/exports' / ('surrogate_domain_averages_' + d + '.txt'), comments='%')
    e = np.loadtxt(INPUT / 'explicit/exports' / ('surrogate_domain_averages_' + d + '.txt'), comments='%')
    for i in range(1336):
        t = round(float(p[i, 0]), 9)
        assert t == round(float(e[i, 0]), 9)
        if 0 < t < 1000 and abs(float(p[i, 2])) > 1:
            ind.append((abs(100 * (float(e[i, 2]) - float(p[i, 2])) / float(p[i, 2])), d, t))
mx = max(ind)
assert abs(mx[0] - abs(peak[key])) < 1e-12 and mx[1] == peak.domain and (mx[2] == peak.time_us)

print(json.dumps(summary, indent=2))
