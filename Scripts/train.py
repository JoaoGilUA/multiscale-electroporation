"""Fit the six selected ExtraTrees estimators."""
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
MODELS = OUTPUT / 'models'
TARGETS = ['A_phi_ge_1e_4', 'A1V', 'phi_cell_mean', 'sigma_cell_mean', 'ne_cell_mean', 'nstar_cell_mean']
DEV = ['21_1mm', '71_1mm', '131_1mm', '205_1mm', '277_1mm']

ET = dict(
    n_estimators=120,
    criterion='squared_error',
    max_depth=None,
    max_features=1.0,
    min_samples_split=2,
    min_samples_leaf=2,
    bootstrap=False,
    n_jobs=1,
    random_state=42,
)


def development():
    parts = {k: [] for k in ['X', 'y_lower', 'cell_id', 'time_us', 'phase', 'depth', 'cap']}
    labels = []
    for ds in DEV:
        z = np.load(DATA / f'fullgrid/{ds}_fullgrid.npz')
        for k in parts:
            parts[k].append(z[k])
        labels.extend([ds] * len(z['cell_id']))
    d = {k: np.concatenate(v) for k, v in parts.items()}
    d['dataset'] = np.array(labels)
    return d

def main():
    data = development()
    with np.load(DATA / 'fullgrid/training_indices.npz') as samples:
        for k, target in enumerate(TARGETS):
            design = 'ET_balanced' if k == 0 else 'ET_full'
            ix = samples['balanced' if k == 0 else 'full']
            assert len(ix) == (188056 if k == 0 else 941880)
            X = data['X'][ix][:, [FEATURES.index(c) for c in FEATURES]]
            y = data['y_lower'][ix, k]
            model = ExtraTreesRegressor(**ET)
            with threadpool_limits(limits=1):
                model.fit(pd.DataFrame(X, columns=FEATURES), y, sample_weight=None)
            directory = MODELS / design
            directory.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, directory / (target + '.joblib'))
            del model, X, y
            gc.collect()

if __name__ == '__main__':
    main()
