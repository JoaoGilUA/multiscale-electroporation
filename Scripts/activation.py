from pathlib import Path
import os

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data'
OUTPUT = ROOT / 'Output'
DEV = ['21_1mm', '71_1mm', '131_1mm', '205_1mm', '277_1mm']
VAL = ['405_1mm', '653_1mm']
TARGETS = ['A_phi_ge_1e_4', 'A1V', 'phi_cell_mean', 'sigma_cell_mean', 'ne_cell_mean', 'nstar_cell_mean']
from evaluate import prediction_file

def bundle_predictions(ds):
    columns = []
    for target in TARGETS[:1]:
        design = 'ET_balanced'
        p = np.load(prediction_file(ds, design))
        columns.append(p['predictions'][:, list(p['targets']).index(target)])
    return np.column_stack(columns)

def main():
    functions = OUTPUT / 'four_domain'
    functions.mkdir(parents=True, exist_ok=True)
    values = []
    for ds in DEV + VAL:
        z = np.load(DATA / f'native_descriptors/{ds}_family_native.npz')
        cells = pd.read_csv(DATA / f'native_descriptors/{ds}_cells.csv')
        a = z['values'][0, 0, :, :, list(z['metrics']).index(TARGETS[0])]
        values.append(a[cells.family.to_numpy(int)].ravel())
    reference = float(np.percentile(np.concatenate(values), 95))
    assert abs(reference - 0.19324541855411345) < 1e-12
    refs = {'R': reference}
    del values
    z = np.load(DATA / 'fullgrid/1007_1mm_fullgrid.npz')
    p = bundle_predictions('1007_1mm')
    ids = z['cell_id']
    t = z['time_us']
    depth = z['depth']
    lo = z['y_lower'][:, 0]
    hi = z['y_upper'][:, 0]
    times = np.unique(t)
    domains = {'outer': depth == 0, 'outer_middle': np.isin(depth, [1, 2]), 'inner_middle': depth == 3, 'core': depth >= 4}
    expected = {'outer': 386, 'outer_middle': 466, 'inner_middle': 116, 'core': 39}
    rows = []
    summaries = []
    for name, mask in domains.items():
        assert len(np.unique(ids[mask])) == expected[name]
    for normal, ref in refs.items():
        for name, mask in domains.items():
            index = np.flatnonzero(mask)
            order = np.lexsort((t[index], ids[index]))
            index = index[order]
            P = np.clip(p[index, 0] / ref, 0, 1).reshape(expected[name], len(times))
            L = np.clip(lo[index] / ref, 0, 1).reshape(P.shape)
            H = np.clip(hi[index] / ref, 0, 1).reshape(P.shape)
            med = np.median(P, axis=0)
            med[times == 0] = 0
            sig = 0.2 + 0.4 * med
            assert np.all((sig >= 0.2) & (sig <= 0.6))
            mean = P.mean(axis=0)
            lowmean = L.mean(axis=0)
            highmean = H.mean(axis=0)
            active = (times > 0) & (times < 1000)
            table = pd.DataFrame({'time_s': times * 1e-06, 'activation': med, 'conductivity_S_per_m': sig})
            table.to_csv(functions / f'{normal}_{name}_prescribed.csv', index=False)
            for j, time in enumerate(times):
                rows.append({'normalization': normal, 'reference': ref, 'domain': name, 'n_cells': expected[name], 'time_us': time, 'predicted_mean_normalized_activation': float(mean[j]), 'explicit_T_lower_mean_normalized_activation': float(lowmean[j]), 'explicit_T_upper_mean_normalized_activation': float(highmean[j]), 'prescribed_median_activation': float(med[j]), 'prescribed_conductivity_S_per_m': float(sig[j]), 'explicit_T_lower_median_activation': float(np.median(L[:, j])) if time else 0.0, 'explicit_T_upper_median_activation': float(np.median(H[:, j])) if time else 0.0})
            summaries.append({'normalization': normal, 'domain': name, 'n_cells': expected[name], 'reference': ref, 'peak_prescribed_activation': float(med.max()), 'mean_active_prescribed_activation': float(med[active].mean()), 'activation_at1000us': float(med[times == 1000][0]), 'peak_conductivity_S_per_m': float(sig.max()), 'peak_explicit_regional_mean': float(lowmean.max()), 'peak_predicted_regional_mean': float(mean.max()), 'active_mean_regional_bias': float((mean - lowmean)[active].mean()), 'active_definition': '0<t<1000us, equal UNIQUE observed-time weights'})
    curves = pd.DataFrame(rows)
    curves.to_csv(functions / 'four_domain_curves.csv.gz', index=False)
    pd.DataFrame(summaries).to_csv(functions / 'four_domain_summary.csv', index=False)
if __name__ == '__main__':
    main()
