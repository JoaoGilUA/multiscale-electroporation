"""Matched-sample ExtraTrees fits for the two additional area thresholds."""
import argparse
import gc
import joblib
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from pathlib import Path
import os

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pandas as pd
from features import FEATURES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Data'
OUTPUT = ROOT / 'Output'
DEV = ['21_1mm', '71_1mm', '131_1mm', '205_1mm', '277_1mm']
EVAL = ['405_1mm', '653_1mm', '1007_1mm']
EXPECTED = np.r_[np.arange(51)/10, np.arange(6,995), np.arange(9950,10051)/10, np.arange(1006,1201)].astype(float)
from train import ET

THRESHOLDS = ['A_phi_ge_1e_5', 'A_phi_ge_1e_4', 'A_phi_ge_1e_3']


def aligned(ds):
    z = np.load(DATA / f'fullgrid/{ds}_fullgrid.npz')
    f = np.load(DATA / f'native_descriptors/{ds}_family_native.npz')
    family = z['family']
    native = z['native_time_index']
    assert np.array_equal(f['times_us'][native], z['time_us'])
    Y = f['values'][0, 0, family, native][:, :3]
    assert np.array_equal(Y[:, 1], z['y_lower'][:, 0])
    assert np.all(Y[:, 0] >= Y[:, 1]) and np.all(Y[:, 1] >= Y[:, 2])
    return z, Y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fit', action='store_true')
    args = parser.parse_args()
    out = OUTPUT / 'threshold_surrogate'
    out.mkdir(parents=True, exist_ok=True)
    X, Y, times = [], [], []
    for ds in DEV:
        z, y = aligned(ds)
        X.append(z['X']); Y.append(y); times.append(z['time_us'])
    ix = np.load(DATA / 'fullgrid/training_indices.npz')['balanced']
    X = np.concatenate(X)[ix]; Y = np.concatenate(Y)[ix]; times = np.concatenate(times)[ix]
    assert X.shape == (188056, 45)
    baseline = []
    for t in EXPECTED:
        mask = times == t
        assert mask.any()
        baseline.append([t, int(mask.sum()), *Y[mask].mean(axis=0)])
    pd.DataFrame(baseline, columns=['time_us', 'training_rows_at_time'] + THRESHOLDS).to_csv(out / 'development_time_mean.csv', index=False)
    if not args.fit:
        return
    for k in (0, 2):
        target = THRESHOLDS[k]
        model = ExtraTreesRegressor(**ET)
        with threadpool_limits(limits=1):
            model.fit(pd.DataFrame(X, columns=FEATURES), Y[:, k])
        joblib.dump(model, out / (target + '.joblib'))
        for ds in EVAL:
            z, _ = aligned(ds)
            XX = z['X']; parts = []
            for start in range(0, len(XX), 40000):
                with threadpool_limits(limits=1):
                    parts.append(model.predict(pd.DataFrame(XX[start:start+40000], columns=FEATURES)))
            raw = np.concatenate(parts)
            np.savez_compressed(out / f'{target}_{ds}.npz', prediction=np.clip(raw, 0, 1), raw_prediction=raw, cell_id=z['cell_id'], time_us=z['time_us'])
        del model
        gc.collect()

if __name__ == '__main__':
    main()
