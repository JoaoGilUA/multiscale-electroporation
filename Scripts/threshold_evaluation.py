"""Performance of the matched-sample threshold surrogates."""
from pathlib import Path
import os

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'Results'
OUTPUT = ROOT / 'Output'
EVAL = ['405_1mm', '653_1mm', '1007_1mm']
EXPECTED = np.r_[np.arange(51)/10, np.arange(6,995), np.arange(9950,10051)/10, np.arange(1006,1201)].astype(float)
def phase(t):
    return np.select([t <= 0, t <= 2, t < 999, t <= 1005], [0, 1, 2, 3], default=4).astype(int)
from threshold_surrogate import aligned, THRESHOLDS
from evaluate import prediction_file
import gc
from scipy.stats import spearmanr, pearsonr
TARGETS = THRESHOLDS
COMMON = EXPECTED
OUT = OUTPUT / 'threshold_surrogate'

def read(path):
    return pd.read_csv(path, float_precision='round_trip', dtype={'dataset': str})

def save(name, table):
    path = OUT / name.lower()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format='%.17g')

def primary_prediction(ds):
    with np.load(prediction_file(ds, 'ET_balanced')) as z:
        return (z['predictions'][:, 0], z['cell_id'], z['time_us'])

def threshold_prediction(ds, target):
    path = OUT / f'{target}_{ds}.npz'
    if path.exists():
        return path
    return RESULTS / f'threshold_predictions/{target}_{ds}.npz'

def scores(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    assert y.shape == p.shape and len(y) > 0 and np.isfinite(y).all() and np.isfinite(p).all()
    er = p - y
    v = float(np.mean((y - y.mean()) ** 2))
    m = float(y.mean())
    ae = np.abs(er)
    return dict(n=len(y), r2=1 - float(np.mean(er ** 2)) / v if np.ptp(y) > 0 else np.nan, mae=float(ae.mean()), rmse=float(np.sqrt(np.mean(er ** 2))), relative_mae_percent=float(100 * ae.mean() / abs(m)) if m else np.nan, bias=float(er.mean()), median_absolute_error=float(np.median(ae)), p90_absolute_error=float(np.quantile(ae, 0.9)), p95_absolute_error=float(np.quantile(ae, 0.95)), target_mean=m, target_variance=v, target_sd=float(np.sqrt(v)), target_min=float(y.min()), target_max=float(y.max()), prediction_min=float(p.min()), prediction_max=float(p.max()), constant_target=bool(np.ptp(y) == 0))

def rho(x, y):
    return float(spearmanr(x, y).statistic) if np.ptp(x) > 0 and np.ptp(y) > 0 else np.nan

def quartiles(x):
    if len(np.unique(x)) < 4:
        return (np.full(len(x), np.nan), 'INSUFFICIENT_UNIQUE_VALUES')
    q = pd.qcut(pd.Series(x), 4, labels=False, duplicates='drop').to_numpy(float) + 1
    if len(np.unique(q)) < 4:
        return (np.full(len(x), np.nan), 'FEWER_THAN_FOUR_BINS')
    return (q, 'OK')

def matrix(y, p, ids, t):
    cells = np.unique(ids)
    times = np.unique(t)
    order = np.lexsort((t, ids))
    assert len(order) == len(cells) * len(times)
    return (y[order].reshape(len(cells), len(times)), p[order].reshape(len(cells), len(times)), cells, times, order)
G = []
PH = []
SP = []
PE = []
PK = []
CS = []
SS = []
OR = []
VAR = []
continuous = []
pool = {}
poolphase = {}
ordering_pool = []
timebase = read(OUT / 'development_time_mean.csv').set_index('time_us')

def ordering(ds, t, p):
    for ph in [-1, 0, 1, 2, 3, 4]:
        mask = np.ones(len(t), bool) if ph == -1 else phase(t) == ph
        if not mask.any():
            continue
        dd = np.column_stack([p[mask, 1] - p[mask, 0], p[mask, 2] - p[mask, 1]])
        for j, label in [(0, 'Aphi1e4_exceeds_Aphi1e5'), (1, 'Aphi1e3_exceeds_Aphi1e4'), (2, 'ANY_ORDERING_VIOLATION')]:
            z = dd[:, j] if j < 2 else dd.max(axis=1)
            vi = z > 0
            material = z > 1e-12
            v = z[vi]
            OR.append(dict(dataset=ds, phase_code=ph, n_rows=int(mask.sum()), comparison=label, violating_rows=int(vi.sum()), violation_frequency=float(vi.mean()), rows_exceeding_1e_minus12_tolerance=int(material.sum()), maximum_violation=float(max(0, z.max())), mean_violation_among_violations=float(v.mean()) if len(v) else np.nan, p95_among_violations=float(np.quantile(v, 0.95)) if len(v) else np.nan, postprocessing='[0,1] clipping only; no ordering correction'))
for ds in EVAL:
    z, Y = aligned(ds)
    ids = z['cell_id']
    t = z['time_us']
    depth = z['depth']
    ph = z['phase']
    predictions = []
    for target in TARGETS:
        if target == TARGETS[1]:
            p, pi, pt = primary_prediction(ds)
        else:
            with np.load(threshold_prediction(ds, target)) as q:
                p = q['prediction']
                pi = q['cell_id']
                pt = q['time_us']
        assert np.array_equal(pi, ids) and np.array_equal(pt, t)
        predictions.append(p)
    pred = np.column_stack(predictions)
    ordering(ds, t, pred)
    if ds in ['405_1mm', '653_1mm']:
        ordering_pool.append((t, pred))
    for k, target in enumerate(TARGETS):
        for predictor, p in [('ET_balanced', pred[:, k]), ('DEV_TRAIN_SAMPLE_TIME_MEAN', timebase.loc[t, target].to_numpy())]:
            y = Y[:, k]
            base = dict(dataset=ds, target=target, predictor=predictor, n_times=1336, n_cells=int(ds.split("_")[0]), population='RETROSPECTIVE_405_653_EVALUATION' if ds != '1007_1mm' else 'RETROSPECTIVE_1007_POSTSELECTION_SENSITIVITY', training_rows=188056)
            G.append({**base, **scores(y, p)})
            key = (target, predictor)
            if ds != '1007_1mm':
                pool.setdefault(key, []).append((y, p))
            for phasecode in np.unique(ph):
                mask = ph == phasecode
                PH.append({**base, 'phase_code': int(phasecode), 'n_phase_times': len(np.unique(t[mask])), **scores(y[mask], p[mask])})
                if ds != '1007_1mm':
                    poolphase.setdefault((target, predictor, int(phasecode)), []).append((y[mask], p[mask]))
            ym, pm, cells, times, order = matrix(y, p, ids, t)
            cell_depth = depth[order].reshape(ym.shape)[:, 0]
            sp = []
            for it, time in enumerate(times):
                yy = ym[:, it]
                pp = pm[:, it]
                r = scores(yy, pp)
                row = {**base, 'time_us': time, 'phase_code': int(phase(np.array([time]))[0]), **r, 'spearman': rho(yy, pp), 'constant_prediction': bool(np.ptp(pp) == 0), 'unstable_small_spatial_variance': bool(np.ptp(yy) > 0 and r['target_sd'] <= max(1e-06, 0.01 * abs(r['target_mean'])))}
                SP.append(row)
                sp.append(row)
            sp = pd.DataFrame(sp)
            for scope, mask in [('all_times', np.ones(len(sp), bool)), ('active_2_lt_t_lt999', sp.phase_code == 2), ('switch_999_to1005', sp.phase_code == 3), ('post_gt1005', sp.phase_code == 4)]:
                h = sp[mask]
                vals = h.r2.dropna()
                SS.append({**base, 'scope': scope, 'n_time_steps': len(h), 'median_spatial_r2': float(vals.median()) if len(vals) else np.nan, 'q25_spatial_r2': float(vals.quantile(0.25)) if len(vals) else np.nan, 'q75_spatial_r2': float(vals.quantile(0.75)) if len(vals) else np.nan, 'negative_fraction_defined': float((vals < 0).mean()) if len(vals) else np.nan, 'undefined_spatial_r2_fraction': float(h.r2.isna().mean()), 'median_spatial_spearman': float(h.spearman.median()) if h.spearman.notna().any() else np.nan, 'undefined_spatial_spearman_fraction': float(h.spearman.isna().mean()), 'median_target_spatial_variance': float(h.target_variance.median())})
            yp = ym.max(axis=1)
            pp = pm.max(axis=1)
            yt = times[ym.argmax(axis=1)]
            pt = times[pm.argmax(axis=1)]
            for i, cid in enumerate(cells):
                CS.append({**base, 'cell_id': int(cid), 'depth': int(cell_depth[i]), **scores(ym[i], pm[i]), 'temporal_pearson': float(pearsonr(ym[i], pm[i]).statistic) if np.ptp(ym[i]) > 0 and np.ptp(pm[i]) > 0 else np.nan, 'explicit_peak': yp[i], 'prediction_peak': pp[i], 'peak_error': pp[i] - yp[i], 'absolute_peak_error': abs(pp[i] - yp[i]), 'explicit_first_peak_time_us': yt[i], 'prediction_first_peak_time_us': pt[i], 'peak_time_error_us': pt[i] - yt[i], 'absolute_peak_time_error_us': abs(pt[i] - yt[i]), 'explicit_peak_ties': int(np.sum(ym[i] == yp[i])), 'prediction_peak_ties': int(np.sum(pm[i] == pp[i]))})
            qx, sx = quartiles(yp)
            qy, sy = quartiles(pp)
            valid = sx == sy == 'OK'
            top = qx == 4
            ret = np.mean(qy[top] == 4) * 100 if valid and top.any() else np.nan
            PK.append({**base, 'peak_r2': scores(yp, pp)['r2'], 'peak_magnitude_mae': float(np.mean(abs(pp - yp))), 'peak_magnitude_bias': float(np.mean(pp - yp)), 'median_abs_peak_error': float(np.median(abs(pp - yp))), 'median_absolute_cell_peak_time_error_us': float(np.median(abs(pt - yt))), 'median_signed_cell_peak_time_error_us': float(np.median(pt - yt)), 'explicit_vs_prediction_peak_spearman': rho(yp, pp), 'peak_quartile_status': sx + ';' + sy, 'changed_peak_quartile_percent': float(np.mean(qx != qy) * 100) if valid else np.nan, 'explicit_peak_Q4_size': int(top.sum()) if valid else np.nan, 'prediction_peak_Q4_size': int(sum(qy == 4)) if valid else np.nan, 'explicit_to_prediction_top_quartile_retention_percent': ret, 'expected_independent_top_retention_percent': float(np.mean(qy == 4) * 100) if valid else np.nan, 'median_within_cell_temporal_r2': float(np.nanmedian([scores(ym[i], pm[i])['r2'] for i in range(len(cells))]))})
            for kind, level, mask in [('aggregate_mean_profile', -1, np.ones(len(cells), bool))] + [('depth_mean_profile', int(d), cell_depth == d) for d in np.unique(cell_depth)]:
                yy = ym[mask].mean(axis=0)
                zz = pm[mask].mean(axis=0)
                stats = scores(yy, zz)
                PE.append({**base, 'profile_kind': kind, 'depth': level, 'profile_cells': int(mask.sum()), 'sparse_n_lt10': int(mask.sum()) < 10, **stats, 'explicit_mean_profile_peak': float(yy.max()), 'predicted_mean_profile_peak': float(zz.max()), 'mean_profile_peak_time_error_us': float(times[zz.argmax()] - times[yy.argmax()])})
            for d in np.unique(cell_depth):
                mask = depth == d
                PE.append({**base, 'profile_kind': 'pooled_celltime_at_depth', 'depth': int(d), 'profile_cells': int(sum(cell_depth == d)), 'sparse_n_lt10': int(sum(cell_depth == d)) < 10, **scores(y[mask], p[mask])})
            save(f'predictions/{target}_{ds}_{predictor}_mean_profile.csv', pd.DataFrame(dict(time_us=times, explicit_mean=ym.mean(axis=0), prediction_mean=pm.mean(axis=0))))
            total = float(np.var(ym))
            between = float(np.var(ym.mean(axis=0)))
            within = float(np.mean(np.var(ym, axis=0)))
            assert np.isclose(total, between + within, rtol=1e-12, atol=1e-16)
            VAR.append({**base, 'total_target_variance': total, 'between_time_mean_variance': between, 'within_time_cell_variance': within, 'between_time_fraction': between / total if total else np.nan, 'within_time_fraction': within / total if total else np.nan})
    phi = RESULTS / f'predictions/ET_full_{ds}.npz'
    with np.load(phi) as q:
        assert np.array_equal(q['cell_id'], ids)
        assert np.array_equal(q['time_us'], t)
        p = q['predictions'][:, list(q['targets']).index('phi_cell_mean')]
    y = z['y_lower'][:, z['targets'].tolist().index('phi_cell_mean')]
    ym, pm, cc, tt, _ = matrix(y, p, ids, t)
    rs = [scores(ym[:, i], pm[:, i])['r2'] for i in range(1336)]
    active = (tt > 2) & (tt < 999)
    continuous.append(dict(dataset=ds, target='phi_cell_mean', design='ET_full', training_rows=941880, **scores(y, p), active_pooled_r2=scores(y[ph == 2], p[ph == 2])['r2'], median_spatial_r2_all=float(np.nanmedian(rs)), median_spatial_r2_active=float(np.nanmedian(np.array(rs)[active])), comparison='full development sample'))
    z.close()
    gc.collect()
for (target, predictor), parts in pool.items():
    G.append(dict(dataset='405_1mm+653_1mm', target=target, predictor=predictor, n_times=1336, n_cells=1058, population='RETROSPECTIVE_405_653_POOLED', training_rows=188056, **scores(np.concatenate([x[0] for x in parts]), np.concatenate([x[1] for x in parts]))))
for (target, predictor, phasecode), parts in poolphase.items():
    PH.append(dict(dataset='405_1mm+653_1mm', target=target, predictor=predictor, phase_code=phasecode, n_times=1336, n_phase_times=int(sum(phase(COMMON) == phasecode)), n_cells=1058, population='RETROSPECTIVE_405_653_POOLED', training_rows=188056, **scores(np.concatenate([x[0] for x in parts]), np.concatenate([x[1] for x in parts]))))
ordering('405_1mm+653_1mm', np.concatenate([x[0] for x in ordering_pool]), np.concatenate([x[1] for x in ordering_pool]))
for name, rows in [('THRESHOLD_SURROGATE_PERFORMANCE.csv', G), ('PHASE_RESOLVED_PERFORMANCE.csv', PH), ('SPATIAL_PERFORMANCE.csv', SP), ('TEMPORAL_AND_DEPTH_PROFILE_ERRORS.csv', PE), ('CELLWISE_PEAK_AND_RANK_PERFORMANCE.csv', PK), ('cross_threshold_ordering.csv', OR), ('CONTINUOUS_PHI_REFERENCE_METRICS.csv', continuous), ('SPATIAL_SKILL_SUMMARY.csv', SS), ('CELLWISE_TEMPORAL_METRICS.csv', CS), ('TARGET_VARIANCE_DECOMPOSITION.csv', VAR)]:
    save(name, pd.DataFrame(rows))
