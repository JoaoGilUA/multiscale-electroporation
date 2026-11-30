"""Cell-level and aggregate membrane descriptors."""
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
from scipy.stats import spearmanr, kendalltau

def main():
    (OUTPUT / 'physical').mkdir(parents=True, exist_ok=True)
    summaries = []
    profiles = []
    peaks = []
    depth = []
    retention = []
    timing = []
    rank = []
    expanded = []
    selected_retention = []
    for ds in DATASETS:
        z = np.load(DATA / f'native_descriptors/{ds}_family_native.npz')
        a = z['values']
        time = z['times_us']
        metrics = z['metrics'].tolist()
        cells = pd.read_csv(DATA / f'native_descriptors/{ds}_cells.csv')
        families = cells.family.to_numpy(int)
        weights = np.bincount(families, minlength=a.shape[2])
        count = len(cells)
        means = np.einsum('f,sftk->stk', weights, a[0]) / count
        pk = a[0, 0].max(axis=1)[families]
        ids = cells.cell_id.to_numpy()
        names = metrics
        depths = cells.shell_index.to_numpy()
        for j, name in enumerate(names):
            mean_peak = float(pk[:, j].mean())
            first = int(np.argmax(means[0, :, j]))
            row = {'dataset': ds, 'metric': name, 'n_cells': count, 'native_times': len(time), 'mean_cellwise_peak': mean_peak, 'median_cellwise_peak': float(np.median(pk[:, j])), 'peak_aggregate_mean': float(means[0, :, j].max()), 'first_peak_aggregate_mean_us': float(time[first]), 'first95_aggregate_mean_us': float(time[np.argmax(means[0, :, j] >= 0.95 * means[0, :, j].max())])}
            summaries.append(row)
            for d in np.unique(depths):
                m = depths == d
                depth.append({'dataset': ds, 'metric': name, 'depth': int(d), 'n_cells': int(m.sum()), 'mean_cellwise_peak': float(pk[m, j].mean()), 'low_n_lt10': int(m.sum()) < 10})
            for i, cid in enumerate(ids):
                peaks.append({'dataset': ds, 'cell_id': int(cid), 'metric': name, 'depth': int(depths[i]), 'peak': float(pk[i, j])})
            if ds in ['277_1mm', '405_1mm', '653_1mm', '1007_1mm']:
                li = np.searchsorted(time, [995, 995, 1000])
                post_times = [1100, 1100, 1200] if ds == '653_1mm' else [1100, 1200]
                pi = np.searchsorted(time, post_times)
                assert np.array_equal(time[li], [995, 995, 1000])
                assert np.array_equal(time[pi], post_times)
                selected_mean = np.einsum('f,ftk->tk', weights, a[0, 0]) / count
                lv = selected_mean[li, j].mean()
                pv = selected_mean[pi, j].mean()
                selected_retention.append(dict(dataset=ds, method="T", scenario="lower", metric=name, selected_late_mean=lv,
                    selected_post_mean=pv, selected_post_over_late=pv/lv if lv else np.nan,
                    n_late_time_rows=len(li), n_post_time_rows=len(pi),
                    operator="Mean over selected time rows of equal-cell means; late 995,995,1000 us; post 1100,1200 us (1100 repeated for 653 cells)."))
                late = (time >= 995) & (time <= 1000)
                post = (time >= 1100) & (time <= 1200)
                ratio = float(means[0, post, j].mean() / means[0, late, j].mean()) if means[0, late, j].mean() else np.nan
                retention.append({'dataset': ds, 'metric': name, 'late_unique_time_count': int(late.sum()), 'post_unique_time_count': int(post.sum()), 'late_mean': float(means[0, late, j].mean()), 'post_mean': float(means[0, post, j].mean()), 'post_over_late': ratio, 'operator': 'Equal-cell mean, then equal-weight mean over ALL UNIQUE observed times995..1000 and1100..1200us; no duplicate row weighting'})
                for it, t in enumerate(time):
                    profiles.append({'dataset': ds, 'metric': name, 'time_us': t, 'mean': float(means[0, it, j]), 'self_normalized_mean': float(means[0, it, j] / means[0, :, j].max()) if means[0, :, j].max() else 0})
        x = pk[:, names.index('A1V')]
        y = pk[:, names.index('A_phi_ge_1e_4')]
        qx = pd.qcut(pd.Series(x), 4, labels=False, duplicates='drop')
        qy = pd.qcut(pd.Series(y), 4, labels=False, duplicates='drop')
        topx = set(np.flatnonzero(qx == 3))
        topy = set(np.flatnonzero(qy == 3))
        k = int(np.ceil(count * 0.25))
        sx = set(np.lexsort((ids, -x))[:k])
        sy = set(np.lexsort((ids, -y))[:k])
        rank.append({'dataset': ds, 'n_cells': count, 'spearman': float(spearmanr(x, y).statistic), 'kendall_tau_b': float(kendalltau(x, y, variant='b').statistic), 'changed_value_quartile_percent': float(np.mean(qx != qy) * 100), 'top_value_quartile_overlap_percent': 100 * len(topx & topy) / len(topx), 'top_stable_id_25percent_overlap_percent': 100 * len(sx & sy) / k, 'top_value_group_size_A1V': len(topx), 'top_value_group_size_Aphi': len(topy), 'ties_A1V': count - len(np.unique(x)), 'ties_Aphi': count - len(np.unique(y)), 'local_1V_crossing_cell_fraction': float(np.mean(x > 0))})
        if ds in ['277_1mm', '405_1mm', '653_1mm', '1007_1mm']:
            vm = int(np.argmax(means[0, :, names.index('A1V')]))
            phi = int(np.argmax(means[0, :, names.index('A_phi_ge_1e_4')]))
            timing.append({'dataset': ds, 'A1V_first_peak_aggregate_mean_us': float(time[vm]), 'Aphi_first_peak_aggregate_mean_us': float(time[phi]), 'separation_us': float(time[phi] - time[vm]), 'operator': 'Difference of earliest observed peaks of each aggregate equal-cell-mean trajectory'})
            pi = names.index('phi_cell_mean')
            ns = names.index('nstar_cell_mean')
            small = np.pi * 6.5e-10 ** 2
            elo = np.maximum(0, means[0, :, pi] - means[1, :, ns] * small)
            ehi = np.maximum(0, means[1, :, pi] - means[0, :, ns] * small)
            late = (time >= 995) & (time <= 1000)
            post = (time >= 1100) & (time <= 1200)
            expanded.append({'dataset': ds, 'lower_post_over_late': float(elo[post].mean() / ehi[late].mean()), 'upper_post_over_late': float(ehi[post].mean() / elo[late].mean()), 'operator': 'Unique observed-time windows; conservative phi/Ns component-envelope subtraction, not a product of meanNe and meanrp squared'})
    pd.DataFrame(selected_retention).to_csv(OUTPUT / 'physical/retention.csv', index=False)
    for name, data in [('physical_descriptor_summary', summaries), ('physical_cell_peaks', peaks), ('physical_boundary_depth', depth), ('physical_temporal_profiles', profiles), ('physical_unique_window_retention', retention), ('physical_peak_timing', timing), ('physical_rank_comparison', rank), ('physical_expanded_area_retention_bounds', expanded)]:
        pd.DataFrame(data).to_csv(OUTPUT / 'physical' / (name + '.csv' + ('.gz' if name in ['physical_cell_peaks', 'physical_temporal_profiles'] else '')), index=False)
if __name__ == '__main__':
    main()
