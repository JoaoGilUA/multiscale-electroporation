"""Spherical membrane quadrature and coincident-node reduction."""
import gc
import re
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

def angles(u, tri):
    a, b, c = (u[tri[:, i]] for i in range(3))
    return 2 * np.arctan2(abs(np.einsum('ij,ij->i', a, np.cross(b, c))), 1 + np.einsum('ij,ij->i', a, b) + np.einsum('ij,ij->i', b, c) + np.einsum('ij,ij->i', c, a))

def geometry(x, metadata_center):
    """Each raw row owns an observation of one unique site, never another weight."""
    unique, inv, counts = np.unique(np.round(x, 8), axis=0, return_inverse=True, return_counts=True)
    cuts = [a for a in [0, 1] if abs(metadata_center[a]) < 0.01]
    free = [a for a in range(3) if a not in cuts]
    origin = np.asarray(metadata_center, float).copy()
    origin[cuts] = 0
    dx = unique - origin
    fit = np.linalg.lstsq(np.c_[2 * dx[:, free], np.ones(len(dx))], np.sum(dx * dx, axis=1), rcond=None)[0]
    c = origin.copy()
    c[free] += fit[:-1]
    radius = np.sqrt(fit[-1] + np.sum(fit[:-1] ** 2))
    u = unique - c
    radial = np.linalg.norm(u, axis=1)
    u /= radial[:, None]
    for axis in cuts:
        u[np.abs(unique[:, axis]) < 1e-06, axis] = 0
    u /= np.linalg.norm(u, axis=1)[:, None]
    hull = ConvexHull(u)
    tri = hull.simplices
    closure = np.zeros(len(tri), bool)
    for axis in cuts:
        closure |= np.max(abs(u[tri, axis]), axis=1) < 1e-10
    tri = tri[~closure]
    areas = angles(u, tri) * radius ** 2
    w = np.zeros(len(unique))
    np.add.at(w, tri.ravel(), np.repeat(areas / 3, 3))
    expected = 4 * np.pi * radius ** 2 / 2 ** len(cuts)
    assert np.all(w > 0)
    assert abs(w.sum() / expected - 1) < 1e-09
    return {'unique': unique, 'inverse': inv, 'counts': counts, 'u': u, 'tri': tri, 'weights': np.stack([w / w.sum()]), 'center': c, 'radius': radius, 'area_T': w.sum(), 'fitted_reference_area': expected, 'nominal_reference_area': 4 * np.pi * 100 / 2 ** len(cuts), 'max_radial_residual': float(max(abs(radial - radius))), 'cuts': cuts, 'closure_faces_excluded': int(closure.sum())}

def envelopes(g, states):
    """states[node,time,scalar]; phi was computed per complete source row."""
    shape = (len(g['unique']),) + states.shape[1:]
    lo = np.full(shape, np.inf)
    hi = np.full(shape, -np.inf)
    np.minimum.at(lo, g['inverse'], states)
    np.maximum.at(hi, g['inverse'], states)
    return (lo, hi)

def reduce(g, lo, hi):
    nt = lo.shape[1]
    out = np.zeros((1, 2, nt, 12))
    for scenario, z in enumerate([lo, hi]):
        fields = [z[:, :, 0] >= t for t in [1e-05, 0.0001, 0.001]] + [z[:, :, 1] >= 1]
        fields += [z[:, :, i] for i in [0, 5, 3, 4, 2, 1, 6]] + [z[:, :, 0] >= 0.01]
        weights = np.repeat(g['weights'], 2, axis=0)
        for k, f in enumerate(fields):
            out[:, scenario, :, k] = (weights @ f)[:1]
    assert np.isfinite(out).all()
    assert out[:, :, :, :4].min() > -1e-12 and out[:, :, :, :4].max() < 1 + 1e-12
    assert np.all(out[:, :, :, 2] <= out[:, :, :, 1] + 1e-12) and np.all(out[:, :, :, 1] <= out[:, :, :, 0] + 1e-12)
    assert np.all(out[:, 0] <= out[:, 1] + 1e-08 * np.maximum(1, abs(out[:, 1])))
    return out


def row_states(v):
    """Convert one exported membrane row to the scalar fields used in the quadrature."""
    ns = np.maximum(v[:, 2] - v[:, 3], 0)
    ne = np.maximum(v[:, 3], 0)
    rp = np.maximum(v[:, 1], 0)
    phi = np.maximum(ns * np.pi * (.65e-9)**2 + ne * np.pi * (rp * 1e-6)**2, 0)
    return np.stack([phi, v[:, 0], v[:, 2], ne, ns, v[:, 4], rp * 1000], axis=1)



def reduce_export(source, centers, variables_per_time, times_s, temporary_path):
    """Reduce a COMSOL surface export using the prescribed quarter-cell centers."""
    source = Path(source)
    temporary_path = Path(temporary_path)
    header = []
    with source.open('rb') as handle:
        for line in handle:
            if not line.startswith(b'%'):
                break
            header.append(line.decode('utf-8').rstrip())
    vpt = variables_per_time
    tags = re.findall(r'@ t=([\deE.+-]+)', header[-1])
    times = np.array(tags, float)[::vpt] * 1e6
    assert vpt in (5, 9) and len(tags) % vpt == 0
    assert np.array_equal(np.round(times, 9), np.round(np.array(times_s) * 1e6, 9))
    nodes = int(next(re.search(r'Nodes:\s*(\d+)', line).group(1)
                     for line in header if 'Nodes:' in line))
    nt = len(times)
    states = np.memmap(temporary_path, mode='w+', dtype='float64', shape=(nodes, nt, 7))
    xyz = np.empty((nodes, 3))
    nrow = 0
    try:
        with source.open('rb', buffering=8 * 1024**2) as handle:
            for line in handle:
                if line.startswith(b'%') or not line.strip():
                    continue
                a = np.fromstring(line, sep=' ')
                if len(a) != 3 + vpt * nt:
                    raise ValueError(f'Invalid columns at row {nrow}: {len(a)}')
                assert nrow < nodes
                xyz[nrow] = a[:3]
                v = a[3:].reshape(nt, vpt)
                assert np.isfinite(a[:3]).all() and np.isfinite(v[:, :5]).all()
                states[nrow] = row_states(v)
                nrow += 1
        assert nrow == nodes
        states.flush()
        dist, assignment = cKDTree(centers).query(xyz)
        assert max(abs(dist - 10)) < .03
        out = np.empty((1, 2, len(centers), nt, 12))
        for j, center in enumerate(centers):
            ids = np.flatnonzero(assignment == j)
            g = geometry(xyz[ids], center)
            raw = np.array(states[ids])
            lo, hi = envelopes(g, raw)
            out[:, :, j] = reduce(g, lo, hi)
            del raw, lo, hi
        return dict(values=out, times_us=times, xyz=xyz, assignment=assignment)
    finally:
        del states
        gc.collect()
        if temporary_path.exists():
            temporary_path.unlink()


def combine(parts):
    """Combine observed export times; retain the lower and upper values at seams."""
    times = np.unique(np.concatenate([np.round(p['times_us'], 9) for p in parts]))
    nf = parts[0]['values'].shape[2]
    a = np.empty((1, 2, nf, len(times), 12))
    a[:, 0] = np.inf
    a[:, 1] = -np.inf
    for part in parts:
        ix = np.searchsorted(times, np.round(part['times_us'], 9))
        v = part['values'][:1]
        for q, k in enumerate(ix):
            a[:, 0, :, k] = np.minimum(a[:, 0, :, k], v[:, 0, :, q])
            a[:, 1, :, k] = np.maximum(a[:, 1, :, k], v[:, 1, :, q])
    assert np.isfinite(a).all()
    assert a[:, :, :, :, :4].min() >= -1e-12 and a[:, :, :, :, :4].max() <= 1 + 1e-12
    assert np.all(a[:, :, :, :, 2] <= a[:, :, :, :, 1] + 1e-12)
    assert np.all(a[:, :, :, :, 1] <= a[:, :, :, :, 0] + 1e-12)
    return times, a
