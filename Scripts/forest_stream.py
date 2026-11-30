"""Evaluate one fitted tree at a time to limit memory use."""
from pathlib import Path
import gc
import numpy as np
from features import FEATURES
from joblib.numpy_pickle import NumpyUnpickler
from sklearn.tree._tree import Tree
from threadpoolctl import threadpool_limits

class TreeState:

    def __init__(self, *args):
        self.args = args
        self.state = None

    def __setstate__(self, state):
        self.state = state
        for name in ['nodes', 'values']:
            if state[name].nbytes > 1024 ** 2:
                assert isinstance(state[name], np.memmap), 'Large tree state was not mapped read-only'

class StateUnpickler(NumpyUnpickler):

    def find_class(self, module, name):
        if module == 'sklearn.tree._tree' and name == 'Tree':
            return TreeState
        return super().find_class(module, name)

def load_proxy_forest(path):
    path = Path(path)
    with path.open('rb') as handle:
        assert handle.read(1) == b'\x80', 'Streaming adapter requires the uncompressed joblib format'
        handle.seek(0)
        model = StateUnpickler(str(path), handle, ensure_native_byte_order=False, mmap_mode='r').load()
    assert model.n_outputs_ == 1 and len(model.estimators_) == model.n_estimators
    assert all((isinstance(est.tree_, TreeState) for est in model.estimators_))
    return model

def materialize(proxy):
    tree = Tree(*proxy.args)
    tree.__setstate__(proxy.state)
    check = tree.__getstate__()
    assert check['node_count'] == proxy.state['node_count'] and check['max_depth'] == proxy.state['max_depth']
    assert np.array_equal(check['nodes'], proxy.state['nodes']) and np.array_equal(check['values'], proxy.state['values']), 'Rebuilt tree state differs from source'
    return tree

def predict_proxy_forest(model, X, names, path):
    columns = [FEATURES.index(name) for name in names]
    base = X if names == FEATURES else X[:, columns]
    checked = np.asarray(base, dtype=np.float32, order='C')
    assert checked.ndim == 2 and checked.shape[1] == model.n_features_in_ and np.isfinite(checked).all()
    result = np.zeros(len(checked), dtype=np.float64)
    ntrees = len(model.estimators_)
    for index in range(ntrees):
        estimator = model.estimators_[index]
        proxy = estimator.tree_
        estimator.tree_ = materialize(proxy)
        with threadpool_limits(limits=1):
            result += estimator.predict(checked, check_input=False)
        estimator.tree_ = None
        model.estimators_[index] = None
        del estimator, proxy
        gc.collect()
    result /= ntrees
    return result
