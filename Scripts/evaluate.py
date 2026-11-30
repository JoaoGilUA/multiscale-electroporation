"""Global, phase, spatial and temporal surrogate metrics."""
import argparse
import gc
from scipy.stats import spearmanr, kendalltau, pearsonr
from pathlib import Path
import os

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data'
RESULTS = ROOT / 'Results'
OUTPUT = ROOT / 'Output'
MODELS = OUTPUT / 'models'
EVAL = ['405_1mm', '653_1mm', '1007_1mm']
VAL = ['405_1mm', '653_1mm']
TARGETS = ['A_phi_ge_1e_4', 'A1V', 'phi_cell_mean', 'sigma_cell_mean', 'ne_cell_mean', 'nstar_cell_mean']
def phase(t):
    return np.select([t <= 0, t <= 2, t < 999, t <= 1005], [0, 1, 2, 3], default=4).astype(int)
from forest_stream import load_proxy_forest, predict_proxy_forest

def scores(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    assert y.shape == p.shape and len(y) > 0 and np.isfinite(y).all() and np.isfinite(p).all()
    err = p - y
    v = float(np.mean((y - y.mean()) ** 2))
    m = float(y.mean())
    ae = np.abs(err)
    q = np.quantile(ae, [0.5, 0.9, 0.95])
    return {'n': len(y), 'r2': 1 - float(np.mean(err ** 2)) / v if np.ptp(y) > 0 else np.nan, 'mae': float(ae.mean()), 'rmse': float(np.sqrt(np.mean(err ** 2))), 'relative_mae_percent': float(100 * ae.mean() / abs(m)) if m else np.nan, 'bias': float(err.mean()), 'median_absolute_error': float(q[0]), 'p90_absolute_error': float(q[1]), 'p95_absolute_error': float(q[2]), 'target_mean': m, 'target_sd': float(np.sqrt(v)), 'target_variance': v, 'reference_min': float(y.min()), 'reference_max': float(y.max()), 'prediction_min': float(p.min()), 'prediction_max': float(p.max())}

def spatial(y, p):
    r = scores(y, p)
    yr = np.ptp(y) > 0
    pr = np.ptp(p) > 0
    r.update({'spearman': float(spearmanr(y, p).statistic) if yr and pr else np.nan, 'kendall_tau_b': float(kendalltau(y, p, variant='b').statistic) if yr and pr else np.nan, 'n_unique_reference': len(np.unique(y)), 'n_unique_prediction': len(np.unique(p)), 'constant_reference': not yr, 'constant_prediction': not pr, 'unstable_small_spatial_variance': bool(yr and r['target_sd'] <= max(1e-06, 0.01 * abs(r['target_mean']))), 'target_cv': r['target_sd'] / abs(r['target_mean']) if r['target_mean'] else np.nan, 'rmse_over_target_sd': r['rmse'] / r['target_sd'] if yr else np.nan})
    if yr:
        r['mse_over_target_variance'] = r['rmse'] ** 2 / r['target_variance']
        r['bias_squared_over_target_variance'] = r['bias'] ** 2 / r['target_variance']
        r['centered_error_variance_over_target_variance'] = float(np.var(np.asarray(p) - np.asarray(y))) / r['target_variance']
    else:
        for key in ['mse_over_target_variance', 'bias_squared_over_target_variance', 'centered_error_variance_over_target_variance']:
            r[key] = np.nan
    return r

def summary(d):
    out = {'n_observations': len(d)}
    for key in ['r2', 'spearman', 'kendall_tau_b', 'mae', 'rmse', 'bias', 'correlation', 'peak_error', 'peak_time_error_us', 'absolute_peak_error', 'absolute_peak_time_error_us']:
        if key not in d:
            continue
        a = d[key].dropna().to_numpy()
        out[key + '_median'] = float(np.median(a)) if len(a) else np.nan
        out[key + '_q25'] = float(np.quantile(a, 0.25)) if len(a) else np.nan
        out[key + '_q75'] = float(np.quantile(a, 0.75)) if len(a) else np.nan
        out[key + '_undefined_fraction'] = float(d[key].isna().mean())
        if key == 'r2':
            out.update(r2_negative_fraction_all=float((d.r2 < 0).mean()), r2_positive_fraction_all=float((d.r2 > 0).mean()), r2_negative_fraction_defined=float(np.mean(a < 0)) if len(a) else np.nan, r2_minimum=float(np.min(a)) if len(a) else np.nan)
    return out

def prediction_file(ds, design):
    path = OUTPUT / f'predictions/{design}_{ds}.npz'
    if path.exists():
        return path
    return RESULTS / f'predictions/{design}_{ds}.npz'


def predict_selected(ds, design):
    z = np.load(DATA / f'fullgrid/{ds}_fullgrid.npz')
    names = TARGETS[:1] if design == 'ET_balanced' else TARGETS[1:]
    predictions = []
    for target in names:
        path = MODELS / design / (target + '.joblib')
        model = load_proxy_forest(path)
        p = predict_proxy_forest(model, z['X'], list(model.feature_names_in_), path)
        if target in TARGETS[:2]:
            p = np.clip(p, 0, 1)
        predictions.append(p)
        del model
        gc.collect()
    destination = OUTPUT / f'predictions/{design}_{ds}.npz'
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, predictions=np.column_stack(predictions),
                        targets=np.array(names), cell_id=z['cell_id'], time_us=z['time_us'])

def analyse(ds, design, ntimes=1336):
    z = np.load(DATA / f'fullgrid/{ds}_fullgrid.npz')
    pn = np.load(prediction_file(ds, design))
    assert np.array_equal(pn['cell_id'], z['cell_id'])
    assert np.array_equal(pn['time_us'], z['time_us'])
    ids = z['cell_id']
    t = z['time_us']
    mask = np.ones(len(t), bool)
    assert len(np.unique(t[mask])) == ntimes
    ids = ids[mask]
    t = t[mask]
    depth = z['depth'][mask]
    order = np.lexsort((t, ids))
    times = np.unique(t)
    cells = np.unique(ids)
    records = []
    per_time = []
    per_cell = []
    group = []
    summaries = []
    variances = []
    for j, target in enumerate(pn['targets'].tolist()):
        k = TARGETS.index(target)
        lo = z['y_lower'][mask, k]
        hi = z['y_upper'][mask, k]
        p = pn['predictions'][mask, j]
        Y = lo[order].reshape(len(cells), ntimes)
        P = p[order].reshape(Y.shape)
        common = {'dataset': ds, 'design': design, 'target': target, 'n_times': ntimes, 'n_cells': len(cells), 'evaluation_status': 'validation' if ds in VAL else 'post_selection'}
        for scenario, y in [('lower', lo), ('upper', hi)]:
            records.append({**common, 'scenario': scenario, 'negative_predictions': int(np.count_nonzero(p < 0)), **scores(y, p)})
        for typ, a in [('phase', phase(t)), ('depth', depth)]:
            for value in np.unique(a):
                ii = a == value
                group.append({**common, 'group': typ, 'group_value': int(value), 'n_cells_in_group': len(np.unique(ids[ii])), 'n_times_in_group': len(np.unique(t[ii])), 'low_n_lt10': len(np.unique(ids[ii])) < 10, **scores(lo[ii], p[ii])})
        spatial_target = []
        for it, time in enumerate(times):
            yy = Y[:, it]
            pp = P[:, it]
            r = scores(yy, pp)
            r.update(spearman=float(__import__('scipy').stats.spearmanr(yy, pp).statistic) if np.ptp(yy) > 0 and np.ptp(pp) > 0 else np.nan, constant_reference=np.ptp(yy) == 0, constant_prediction=np.ptp(pp) == 0, phase_code=int(phase(np.array([time]))[0]), unstable_small_spatial_variance=bool(np.ptp(yy) > 0 and r['target_sd'] <= max(1e-06 if k < 2 else 0, 0.01 * abs(r['target_mean']))))
            variance = r['target_variance']
            r['centered_error_variance'] = float(np.var(pp - yy))
            r['mse_over_target_variance'] = r['rmse'] ** 2 / variance if np.ptp(yy) > 0 else np.nan
            r['bias_squared_over_target_variance'] = r['bias'] ** 2 / variance if np.ptp(yy) > 0 else np.nan
            r['centered_error_variance_over_target_variance'] = float(np.var(pp - yy)) / variance if np.ptp(yy) > 0 else np.nan
            row = {**common, 'time_us': time, **r}
            per_time.append(row)
            spatial_target.append(row)
        temporal_target = []
        for ic, cid in enumerate(cells):
            yy = Y[ic]
            pp = P[ic]
            rt = times[np.argmax(yy)]
            pt = times[np.argmax(pp)]
            r = {**common, 'cell_id': int(cid), 'depth': int(depth[np.flatnonzero(ids == cid)[0]]), 'correlation': float(pearsonr(yy, pp).statistic) if np.ptp(yy) > 0 and np.ptp(pp) > 0 else np.nan, 'peak_error': float(pp.max() - yy.max()), 'absolute_peak_error': float(abs(pp.max() - yy.max())), 'peak_time_error_us': float(pt - rt), 'absolute_peak_time_error_us': float(abs(pt - rt)), 'reference_peak_us': float(rt), 'prediction_peak_us': float(pt), 'reference_peak_ties': int(np.count_nonzero(yy == yy.max())), 'prediction_peak_ties': int(np.count_nonzero(pp == pp.max())), **scores(yy, pp)}
            per_cell.append(r)
            temporal_target.append(r)
        sp = pd.DataFrame(spatial_target)
        tm = pd.DataFrame(temporal_target)
        for label, frame in [('spatial_all', sp), ('spatial_active', sp[(sp.time_us > 2) & (sp.time_us < 999)]), ('spatial_switch', sp[(sp.time_us >= 999) & (sp.time_us <= 1005)]), ('temporal_all', tm)]:
            if len(frame):
                summaries.append({**common, 'summary_group': label, **summary(frame)})
        for d, frame in tm.groupby('depth'):
            summaries.append({**common, 'summary_group': 'temporal_depth_' + str(d), 'low_n_lt10': len(frame) < 10, **summary(frame)})
        total = float(Y.var())
        between = float(np.var(Y.mean(axis=0)))
        within = float(np.mean(np.var(Y, axis=0)))
        assert abs(total - between - within) < 1e-12 * max(total, 1)
        variances.append({**common, 'total_variance': total, 'between_time_variance': between, 'within_time_variance': within, 'between_time_fraction': between / total if total else np.nan, 'within_time_fraction': within / total if total else np.nan})
    prefix = OUTPUT / f'metrics/{design}_{ds}_{ntimes}'
    for suffix, data in [('global', records), ('spatial', per_time), ('temporal', per_cell), ('groups', group), ('summaries', summaries), ('variance', variances)]:
        pd.DataFrame(data).to_csv(str(prefix) + '_' + suffix + '.csv.gz', index=False)


def performance_tables():
    records = []
    for design, targets in [('ET_balanced', TARGETS[:1]), ('ET_full', TARGETS[1:])]:
        for target in targets:
            pairs = []
            for ds in EVAL:
                with np.load(DATA / f'fullgrid/{ds}_fullgrid.npz') as z, np.load(prediction_file(ds, design)) as pred:
                    assert np.array_equal(z['cell_id'], pred['cell_id'])
                    assert np.array_equal(z['time_us'], pred['time_us'])
                    y = z['y_lower'][:, TARGETS.index(target)]
                    p = pred['predictions'][:, list(pred['targets']).index(target)]
                    record = dict(dataset=ds, design=design, target=target, n_times=1336,
                                  n_cells=len(np.unique(z['cell_id'])),
                                  evaluation_status='validation' if ds in VAL else 'post_selection',
                                  scenario='lower', negative_predictions=int(np.count_nonzero(p < 0)),
                                  **scores(y, p))
                    records.append(record)
                    if ds in VAL:
                        pairs.append((y, p))
            y = np.concatenate([a for a, _ in pairs])
            p = np.concatenate([b for _, b in pairs])
            records.append(dict(dataset='+'.join(VAL), design=design, target=target,
                                n_times=1336, n_cells=len(y)//1336, evaluation_status='validation',
                                scenario='lower', negative_predictions=int(np.count_nonzero(p < 0)), **scores(y, p)))
    table = pd.DataFrame(records)
    primary = table[table.target == TARGETS[0]]
    primary.to_csv(OUTPUT / 'surrogate_performance.csv', index=False)
    table[table.dataset.isin(['+'.join(VAL), EVAL[-1]])].to_csv(OUTPUT / 'six_target_performance.csv', index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predict', action='store_true', help='Evaluate fitted estimators instead of saved predictions')
    args = parser.parse_args()
    (OUTPUT / 'metrics').mkdir(parents=True, exist_ok=True)
    for ds in EVAL:
        for design in ('ET_balanced', 'ET_full'):
            if args.predict:
                predict_selected(ds, design)
            analyse(ds, design)
    performance_tables()

if __name__ == '__main__':
    main()
