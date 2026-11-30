"""Sensitivity of membrane descriptors to the occupied-area cutoff."""
from pathlib import Path
import os

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data'
OUTPUT = ROOT / 'Output'
DATASETS = ['21_1mm', '71_1mm', '131_1mm', '205_1mm', '277_1mm', '405_1mm', '653_1mm', '1007_1mm']
from scipy.stats import spearmanr, rankdata, ConstantInputWarning
import warnings
warnings.filterwarnings('ignore', category=ConstantInputWarning)
OUT = OUTPUT / 'threshold'
DS = DATASETS
PUB = DS[4:]
METRICS = ['A_phi_ge_1e_5', 'A_phi_ge_1e_4', 'A_phi_ge_1e_3', 'A1V', 'phi_cell_mean', 'sigma_cell_mean', 'ne_cell_mean', 'nstar_cell_mean', 'N_cell_mean', 'TMV_cell_mean', 'rp_cell_mean_nm', 'cap_area_fraction']
THRESH = [1e-05, 0.0001, 0.001]
COMMON = np.r_[np.arange(51) / 10, np.arange(6, 995), np.arange(9950, 10051) / 10, np.arange(1006, 1201)].astype(float)
PHASES = [('rise_onset_0_2us', 0, 2, True, True), ('early_pulse_2_10us', 2, 10, False, True), ('active_pulse_10_100us', 10, 100, False, True), ('late_pulse_100_995us', 100, 995, False, False), ('turnoff_995_1005us', 995, 1005, True, True), ('post_pulse_1005_1200us', 1005, 1200, False, True)]

def read(p):
    return pd.read_csv(p, float_precision='round_trip')

def save(name, d):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(p, index=False, float_format='%.17g')


def rho(x, y):
    return float(spearmanr(x, y).statistic) if len(x) > 2 and np.ptp(x) > 0 and (np.ptp(y) > 0) else np.nan

def manual_rho(x, y):
    a = rankdata(x, method='average')
    b = rankdata(y, method='average')
    a -= a.mean()
    b -= b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den else np.nan

def load(ds):
    p = DATA / f'native_descriptors/{ds}_family_native.npz'
    with np.load(p, allow_pickle=False) as z:
        a = z['values']
        t = z['times_us']
        metrics = z['metrics'].tolist()
        methods = z['methods'].tolist()
        scenarios = z['scenarios'].tolist()
    assert metrics == METRICS and methods[0] == 'T' and (scenarios == ['lower', 'upper'])
    a = a[:1]
    c = read(DATA / f'native_descriptors/{ds}_cells.csv')
    fam = c.family.to_numpy(int)
    mult = np.bincount(fam, minlength=a.shape[2])
    return (a, t, c, fam, mult)

def means(v, mult):
    return np.einsum('f,ftk->tk', mult, v) / mult.sum()

def phase(t, ph):
    _, a, b, ia, ib = ph
    return (t >= a if ia else t > a) & (t <= b if ib else t < b)

def time_average(v, t, mask):
    tt = t[mask]
    return np.trapezoid(v[:, mask], tt, axis=1) / (tt[-1] - tt[0])

def quartiles(x):
    if len(np.unique(x)) < 4:
        return (np.full(len(x), np.nan), 'INSUFFICIENT_UNIQUE_VALUES')
    q = pd.qcut(pd.Series(x), 4, labels=False, duplicates='drop').to_numpy(float) + 1
    if len(np.unique(q)) < 4:
        return (np.full(len(x), np.nan), 'FEWER_THAN_FOUR_BINS_AFTER_TIES')
    return (q, 'OK')

def pair(x, y):
    qx, sx = quartiles(x)
    qy, sy = quartiles(y)
    valid = sx == sy == 'OK'
    n = len(x)
    nx = np.array([(qx == i).sum() for i in range(1, 5)])
    ny = np.array([(qy == i).sum() for i in range(1, 5)])
    cross = np.array([[((qx == i) & (qy == j)).sum() for j in range(1, 5)] for i in range(1, 5)]) if valid else np.full((4, 4), np.nan)
    r = {'spearman': rho(x, y), 'quartile_status': sx + ';' + sy, 'changed_quartile_percent': 100 * np.mean(qx != qy) if valid else np.nan, 'top_quartile_retention_percent': 100 * cross[3, 3] / nx[3] if valid and nx[3] else np.nan, 'quartile_agreement_percent': 100 * np.trace(cross) / n if valid else np.nan, 'independent_marginal_expected_agreement_percent': 100 * (nx @ ny) / n ** 2 if valid else np.nan, 'independent_marginal_expected_top_retention_percent': 100 * ny[3] / n if valid else np.nan, 'left_unique_values': len(np.unique(x)), 'right_unique_values': len(np.unique(y)), 'left_tied_excess_cells': n - len(np.unique(x)), 'right_tied_excess_cells': n - len(np.unique(y))}
    for i in range(4):
        r[f'left_Q{i + 1}_cells'] = int(nx[i]) if valid else np.nan
        r[f'right_Q{i + 1}_cells'] = int(ny[i]) if valid else np.nan
    return (r, cross, qx, qy)

def selected_times(ds, t, weights):
    out = []
    for win in ['late', 'post']:
        d = weights[(weights.dataset == ds) & (weights.window == win)]
        if d.empty:
            out.append(None)
            continue
        tt = np.repeat(d.time_us.to_numpy(), d.source_time_row_multiplicity.to_numpy(int))
        ix = np.searchsorted(t, tt)
        assert np.array_equal(t[ix], tt)
        out.append(ix)
    return out
weights = pd.DataFrame([dict(dataset=ds, window=window, time_us=t, source_time_row_multiplicity=m) for ds in DATASETS[4:] for window, t, m in [('late', 995, 2), ('late', 1000, 1), ('post', 1100, 2 if ds == '653_1mm' else 1), ('post', 1200, 1)]])
mag = []
ranking = []
transitions = []
depthrows = []
temporal = []
retention = []
continuous = []
cellpeaks = []
profiles = []
ties = []
assignments = []
phase_rows = []
common = []
independent = []

def desc(x):
    q = np.quantile(x, [0.25, 0.5, 0.75])
    return dict(mean=float(np.mean(x)), median=float(q[1]), sd_sample=(float(np.std(x, ddof=1)) if len(x) > 1 else np.nan), sd_population=float(np.std(x)), q25=float(q[0]), q75=float(q[2]), iqr=float(q[2] - q[0]), minimum=float(min(x)), maximum=float(max(x)))

def peak_time_desc(x):
    return {'cell_peak_time_' + k + '_us': v for k, v in desc(x).items()}

def quotient(a, b):
    return a / b if b != 0 else np.nan
for ds in DS:
    a, t, c, fam, mult = load(ds)
    v = a[0, 0]
    mean = means(v, mult)
    pk = v.max(axis=1)[fam]
    pt = t[v.argmax(axis=1)][fam]
    n = len(c)
    depth = c.shell_index.to_numpy(int)
    ids = c.cell_id.to_numpy(int)
    expanded = v[fam, :, :5]
    mean2 = expanded.mean(axis=0)
    independent.append(dict(dataset=ds, test='expanded_equal_cell_mean_vs_family_weighted_mean', max_abs_difference=float(np.max(abs(mean2 - mean[:, :5]))), pass_check=bool(np.allclose(mean2, mean[:, :5], atol=1e-14, rtol=1e-12))))
    del expanded
    for k in range(5):
        metric = METRICS[k]
        base = dict(dataset=ds, aggregate_cells=n, metric=metric, threshold=THRESH[k] if k < 3 else np.nan, method='T', scenario='lower', grid='native', native_times=len(t), units='dimensionless')
        x = pk[:, k]
        summary = desc(x)
        bp = desc(pk[:, 1])
        pmean = mean[:, k].max()
        ptime = float(t[mean[:, k].argmax()])
        depthrho = rho(depth, x)
        row = {**base, **{'cellwise_peak_' + key: value for key, value in summary.items()}, 'peak_aggregate_mean': float(pmean), 'first_sampled_peak_aggregate_mean_us': ptime, 'depth_spearman': depthrho, 'n_boundary': int(sum(depth == 0)), 'n_interior': int(sum(depth > 0)), 'boundary_mean_peak': x[depth == 0].mean(), 'interior_mean_peak': x[depth > 0].mean(), 'interior_minus_boundary_mean_peak': x[depth > 0].mean() - x[depth == 0].mean()}
        if k < 3:
            for name, val in summary.items():
                row['absolute_change_' + name + '_vs_1e4'] = val - bp[name]
                row['relative_change_' + name + '_vs_1e4_percent'] = 100 * quotient(val - bp[name], bp[name])
            row['absolute_change_peak_aggregate_mean_vs_1e4'] = pmean - mean[:, 1].max()
            row['relative_change_peak_aggregate_mean_vs_1e4_percent'] = 100 * quotient(pmean - mean[:, 1].max(), mean[:, 1].max())
            mag.append(row)
        early = time_average(v[:, :, k], t, (t > 2) & (t <= 10))[fam]
        late = time_average(v[:, :, k], t, (t > 100) & (t < 995))[fam]
        earlyv = v[:, t <= 2, 3].max(axis=1)[fam]
        tr = {**base, 'first_sampled_peak_aggregate_mean_us': ptime, 'first_sampled_peak_A1V_aggregate_mean_us': float(t[mean[:, 3].argmax()]), 'aggregate_mean_peak_time_minus_A1V_us': ptime - float(t[mean[:, 3].argmax()]), 'median_paired_cell_peak_time_minus_A1V_us': float(np.median(pt[:, k] - pt[:, 3])), **peak_time_desc(pt[:, k]), 'early_same_vs_late_same_spearman': rho(early, late), 'early_A1V_vs_late_metric_spearman': rho(earlyv, late), 'median_sample_count_at_exact_cell_maximum': float(np.median((v[:, :, k] == v[:, :, k].max(axis=1)[:, None]).sum(axis=1)[fam]))}
        temporal.append(tr)
        for ci, cr in c.iterrows():
            rr = {**base, 'cell_id': int(cr.cell_id), 'raw_cell_id': cr.raw_cell_id, 'family': int(cr.family), 'depth': int(cr.shell_index), 'peak': x[ci], 'first_sampled_peak_us': pt[ci, k], 'peak_time_minus_cell_A1V_us': pt[ci, k] - pt[ci, 3], 'exact_peak_sample_ties': int(np.sum(v[fam[ci], :, k] == x[ci]))}
            if k < 3:
                rr.update(absolute_peak_change_vs_1e4=x[ci] - pk[ci, 1], relative_peak_change_vs_1e4_percent=100 * quotient(x[ci] - pk[ci, 1], pk[ci, 1]))
            cellpeaks.append(rr)
        for ti, time in enumerate(t):
            profiles.append({**base, 'time_us': time, 'equal_cell_mean': mean[ti, k], 'normalized_to_own_peak': quotient(mean[ti, k], pmean)})
        unique, counts = np.unique(x, return_counts=True)
        for value, count in zip(unique, counts):
            ties.append({**base, 'peak_value': value, 'n_cells_at_value': int(count), 'tied': bool(count > 1)})
        for d in np.unique(depth):
            xx = x[depth == d]
            depthrows.append({**base, 'boundary_depth': int(d), 'n_cells': len(xx), 'adequately_populated_n_ge10': len(xx) >= 10, **desc(xx), 'whole_aggregate_depth_spearman': depthrho, 'boundary_interior_contrast_definition': 'all depth>0 vs depth0; sparse levels separately flagged'})
        for ph in PHASES:
            mask = phase(t, ph)
            xx = time_average(v[:, :, k], t, mask)[fam]
            pp = v[:, mask, k].max(axis=1)[fam]
            phase_rows.append({**base, 'phase': ph[0], 'observed_times': int(mask.sum()), 'equal_cell_mean_time_weighted_response': xx.mean(), 'equal_cell_mean_phase_peak': pp.mean(), 'depth_vs_phase_mean_spearman': rho(depth, xx), 'depth_vs_phase_peak_spearman': rho(depth, pp)})
        rr_local = []
        for operator in ['SELECTED_SAMPLES', 'UNIQUE_WINDOW_TIMES']:
            if operator == 'SELECTED_SAMPLES':
                li, pi = selected_times(ds, t, weights)
            else:
                li = np.flatnonzero((t >= 995) & (t <= 1000))
                pi = np.flatnonzero((t >= 1100) & (t <= 1200))
            if li is None:
                rr = {**base, 'operator': operator, 'status': 'NOT_APPLICABLE', 'late_rows': np.nan, 'post_rows': np.nan, 'late_equal_cell_mean': np.nan, 'post_equal_cell_mean': np.nan, 'post_over_late': np.nan, 'median_cellwise_post_over_late': np.nan, 'undefined_cell_ratios': n}
            else:
                lv = mean[li, k].mean()
                pv = mean[pi, k].mean()
                fl = v[:, li, k].mean(axis=1)[fam]
                fp = v[:, pi, k].mean(axis=1)[fam]
                ratio = np.divide(fp, fl, out=np.full(n, np.nan), where=fl != 0)
                rr = {**base, 'operator': operator, 'status': 'DEFINED' if lv else 'UNDEFINED_ZERO_DENOMINATOR', 'late_rows': len(li), 'post_rows': len(pi), 'late_equal_cell_mean': lv, 'post_equal_cell_mean': pv, 'post_over_late': quotient(pv, lv), 'median_cellwise_post_over_late': float(np.nanmedian(ratio)) if np.isfinite(ratio).any() else np.nan, 'undefined_cell_ratios': int(np.isnan(ratio).sum())}
            retention.append(rr)
            rr_local.append(rr)
        independent.append(dict(dataset=ds, test='Spearman_scipy_vs_average_rank_Pearson_' + metric, max_abs_difference=abs(depthrho - manual_rho(depth, x)), pass_check=bool(np.isclose(depthrho, manual_rho(depth, x), atol=1e-13, rtol=0, equal_nan=True))))
        if k == 4:
            continuous.append({**row, **{key: val for key, val in tr.items() if key not in base}, 'selected_post_over_late': rr_local[0]['post_over_late'], 'unique_native_window_post_over_late': rr_local[1]['post_over_late'], 'interpretation': 'modeled continuous area mean;not molecular permeability'})
    pairs = [('peak_A1V_vs_peak_' + METRICS[k], 3, k) for k in [0, 1, 2, 4]] + [(METRICS[x] + '_vs_' + METRICS[y], x, y) for x, y in [(0, 1), (0, 2), (1, 2), (4, 0), (4, 1), (4, 2)]]
    for name, l, r in pairs:
        x, y = (pk[:, l], pk[:, r])
        stats, cross, qx, qy = pair(x, y)
        base = dict(dataset=ds, aggregate_cells=n, comparison=name, left_metric=METRICS[l], right_metric=METRICS[r], method='T', scenario='lower', grid='native')
        ranking.append({**base, **stats, 'expected_agreement_interpretation': 'descriptive random-assignment context with fixed observed margins;not a significance/biological-independence test'})
        for i in range(4):
            for j in range(4):
                transitions.append({**base, 'left_quartile': i + 1, 'right_quartile': j + 1, 'n_cells': cross[i, j], 'expected_independent_cells': np.sum(qx == i + 1) * np.sum(qy == j + 1) / n if stats['quartile_status'] == 'OK;OK' else np.nan, 'left_group_n': int(sum(qx == i + 1)), 'right_group_n': int(sum(qy == j + 1)), 'status': stats['quartile_status']})
        for i, cid in enumerate(ids):
            assignments.append({**base, 'cell_id': cid, 'family': fam[i], 'left_peak': x[i], 'right_peak': y[i], 'left_quartile': qx[i], 'right_quartile': qy[i]})
        independent.append(dict(dataset=ds, test='pair_Spearman_manual_' + name, max_abs_difference=abs(stats['spearman'] - manual_rho(x, y)), pass_check=bool(np.isclose(stats['spearman'], manual_rho(x, y), atol=1e-13, rtol=0, equal_nan=True))))
    if ds == '131_1mm':
        ix = np.searchsorted(t, COMMON)
        assert np.array_equal(t[ix], COMMON)
        vv = v[:, ix, :]
        pp = vv.max(axis=1)[fam]
        mm = means(vv, mult)
        for k in range(5):
            sr, _, _, _ = pair(pp[:, 3], pp[:, k])
            common.append(dict(dataset=ds, metric=METRICS[k], native_times=len(t), common_times=len(COMMON), excluded_native_times=len(t) - len(COMMON), mean_peak_native=pk[:, k].mean(), mean_peak_common=pp[:, k].mean(), maximum_cell_peak_change=float(max(abs(pp[:, k] - pk[:, k]))), rank_native_common=rho(pk[:, k], pp[:, k]), A1V_rank_common=sr['spearman'], depth_spearman_common=rho(depth, pp[:, k]), peak_time_native=t[mean[:, k].argmax()], peak_time_common=COMMON[mm[:, k].argmax()], cell_peak_time_changed_percent=100 * np.mean(pt[:, k] != COMMON[vv.argmax(axis=1)[:, k]][fam])))
    print('analyzed', ds, flush=True)
for name, data in [('threshold_magnitude_summary.csv', mag), ('threshold_ranking_summary.csv', ranking), ('quartile_transitions.csv', transitions), ('threshold_depth_summary.csv', depthrows), ('threshold_temporal_summary.csv', temporal), ('threshold_retention_summary.csv', retention), ('continuous_phi_summary.csv', continuous), ('cellwise_peaks.csv', cellpeaks), ('aggregate_temporal_trajectories.csv', profiles), ('tied_value_distributions.csv', ties), ('cell_quartile_assignments.csv', assignments), ('phase_resolved_summary.csv', phase_rows), ('native_common_grid_sensitivity.csv', common)]:
    save(name, pd.DataFrame(data))
assert all((x['pass_check'] for x in independent))
tm = pd.DataFrame(temporal)
cross = []
for metricscope, datasets in [('PUBLISHED_FOUR', PUB), ('ALL_EIGHT', DS)]:
    for m in METRICS[:3] + ['phi_cell_mean']:
        q = tm[(tm.metric == m) & tm.dataset.isin(datasets)]
        cross.append(dict(scope=metricscope, metric=m, n_aggregates=len(q), median_A1V_mean_profile_peak_time_us=q.first_sampled_peak_A1V_aggregate_mean_us.median(), median_metric_mean_profile_peak_time_us=q.first_sampled_peak_aggregate_mean_us.median(), difference_of_median_mean_profile_peak_times_us=q.first_sampled_peak_aggregate_mean_us.median() - q.first_sampled_peak_A1V_aggregate_mean_us.median(), median_of_aggregate_paired_peak_time_differences_us=q.aggregate_mean_peak_time_minus_A1V_us.median()))
save('cross_aggregate_timing.csv', pd.DataFrame(cross))
