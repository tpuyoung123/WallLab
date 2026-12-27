"""Fit frozen linear readouts on training families only and replay paired effects."""
from collections import defaultdict

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .core import file_sha, need, read, write

BINARY = ('strength', 'pad_far', 'contact')
CONTINUOUS = ('d', 'normal', 'vertical', 'height')


def targets(rows):
    return np.asarray([[r['strength'], int(r['pad'] == 'FAR'), int(r['gold']),
                        *(r['obs'][k] for k in CONTINUOUS)] for r in rows], dtype=float)


def probe(rows, features, layers, regions, seed=721):
    """M_mid-trained ridge classifiers/regressors. Fixed alpha; no test selection."""
    families = {}
    for r in rows:
        need(families.setdefault(r['family'], r['split']) == r['split'], 'family leakage')
    need(features.shape[:3] == (len(rows), len(layers), len(regions)) and
         features.ndim == 4 and np.isfinite(features).all(), 'bad features')
    y = targets(rows)
    def mask(split, view):
        ix = np.array([r['split'] == split and r['view'] == view for r in rows])
        need(ix.any(), 'empty split')
        return ix
    train = mask('train', 'M_mid')
    labels = y[train]
    # Shuffle whole scene labels, then shuffle cells within each
    # scene. Pure permutations of identically ordered factorials leave labels fixed.
    groups = defaultdict(list)
    for i, r in enumerate(r for r in rows if r['split'] == 'train' and r['view'] == 'M_mid'):
        groups[r['family']].append(i)
    rng = np.random.default_rng(seed)
    shuffled = np.empty_like(labels)
    for dest, src in zip(groups.values(), rng.permutation(list(groups.values()))):
        shuffled[dest] = labels[rng.permutation(src)]
    outputs = []
    for il, layer in enumerate(layers):
        for ir, region in enumerate(regions):
            x = features[train, il, ir].astype(float)
            scale = StandardScaler().fit(x)
            fit = Ridge(alpha=1., solver='cholesky').fit(scale.transform(x), np.hstack([labels, shuffled]))
            for jr, dest in enumerate(regions):
                if ir != jr and region != 'early':
                    continue
                for split in ('dev', 'test'):
                    for view in ('M_mid', 'B3'):
                        ix = mask(split, view)
                        pred = fit.predict(scale.transform(features[ix, il, jr].astype(float)))
                        for control, est in zip(('true', 'shuffled'), np.hsplit(pred, 2)):
                            accuracy = (est[:, :3] >= .5) == y[ix, :3]
                            mae = np.abs(est[:, 3:] - y[ix, 3:])
                            outputs.append(dict(layer=layer, trained_on=region, read_at=dest, split=split,
                                                view=view, labels=control, n=int(ix.sum()),
                                                accuracy=dict(zip(BINARY, accuracy.mean(0).tolist())),
                                                mae=dict(zip(CONTINUOUS, mae.mean(0).tolist()))))
    return outputs


def summarize(effects, seed=721):
    cells = defaultdict(lambda: defaultdict(list))
    for e in effects:
        def margin(pair):
            return pair[0] - pair[1]
        need(e['self_patch'] == e['fixed_early'] == e['baseline'], 'identity control failed')
        sign = 1 if e['donor_gold'] else -1
        delta = sign * (margin(e['patched']) - margin(e['baseline']))
        need(delta == e['signed_delta'] and np.isfinite(delta), 'effect drift')
        need(e['view'] != 'B3' or delta == 0, 'B3 drift')
        total = sign * (margin(e['donor_baseline']) - margin(e['baseline']))
        control = sign * (margin(e['shuffled']) - margin(e['baseline']))
        need(e['view'] != 'B3' or control == 0, 'B3 control drift')
        cells[e['layer'], e['view'], e['pad']][e['family']].append((delta, total, delta - control))
    out = []
    for (layer, view, pad), groups in cells.items():
        need(all(len(x) == 2 for x in groups.values()), 'missing reverse direction')
        x = np.array(list(groups.values())).mean(1)
        rng = np.random.default_rng(seed)
        draws = x[rng.integers(len(x), size=(10000, len(x)))].mean(1)
        out.append(dict(layer=layer, view=view, pad=pad, scenes=len(groups),
                        signed_patch=float(x[:, 0].mean()), signed_input=float(x[:, 1].mean()),
                        minus_shuffled=float(x[:, 2].mean()),
                        ci95_minus_shuffled=np.quantile(draws[:, 2], [.025, .975]).tolist(),
                        ci95_patch=np.quantile(draws[:, 0], [.025, .975]).tolist(),
                        ci95_input=np.quantile(draws[:, 1], [.025, .975]).tolist()))
    return out


def replay(d):
    hashes = read(d/'hashes.json')
    for name in ('run.json', 'samples.json', 'effects.json', 'features.npy'):
        need(file_sha(d/name) == hashes[name], f'changed {name}')
    meta = read(d/'run.json')
    rows, effects = read(d/'samples.json'), read(d/'effects.json')
    x = np.load(d/'features.npy', allow_pickle=False)
    n = sum(r['split'] == 'test' for r in rows)
    need(len(rows) == 8 * len(meta['groups']) and len(effects) == n * len(meta['patch_layers']),
         'incomplete experiment')
    scores = probe(rows, x, meta['layers'], meta['regions'])
    summary = summarize(effects)
    write(d/'report.json', dict(smoke=meta['smoke'], source=hashes, seed=721, alpha=1.,
                                probes=scores, patching=summary))
    print('samples', len(rows), 'readouts', len(scores), 'bidirectional patch calls', len(effects))
