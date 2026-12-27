"""Strict single-factor video pairs for residual-stream experiments."""
from collections import defaultdict
import numpy as np

from .backend import prepare
from .cohort import pixels
from .core import HOME, digest, file_sha, need, read
from .flow import align_video
from .mechanism import token_map_from_processor_inputs
from .v5_transfer import specification

ROOT = HOME.parent / 'outputs'
SOURCES = {
    'training_v5': (60, '0e2a0565dd0ed5ac300de003dab5c28899b650575a56764d867109d082220c2f'),
    'wall_dynamics_v8': (16, '2b892e966237524ac9529906e6bce17f17f7be22ae263ee820d9fe33b7e499b4'),
}
PROMPT = ('A red ball bounces off a wall in the first trial. Some frames may be hidden. '
          'After the gray interval, the ball is launched again with the same initial conditions '
          'and elasticity. A yellow pad is now flush with the floor. In the second trial, '
          'will the ball first land on the yellow pad? Answer YES or NO.')
VIEWS = ('M_mid', 'B3')


def screen_transfer():
    specification('Wall45')  # verifies frozen metadata
    d = ROOT / 'wall_v5_transfer'
    groups = defaultdict(list)
    for c in read(d / 'clips.json'):
        rgb = np.load(d / 'videos' / f"{c['clip']}.npy", allow_pickle=False)
        need(pixels(rgb) == c['hashes']['B0'], 'transfer video changed')
        groups[c['pool'], c['pair']].append((c, pixels(rgb[24:])))
    checks = {}
    singles = 0
    for (pool, pair), items in groups.items():
        if pool == 'readout':
            need(len(items) == 1, 'unexpected readout pair')
            singles += 1
            continue
        (a, x), (b, y) = items
        checks[pair] = dict(late=x == y, timing=a['indices'] == b['indices'],
                            pad=a['pad'] == b['pad'], early_flip=a['early'] != b['early'],
                            contact_flip=a['contact'] != b['contact'])
    return dict(readout_unpaired=singles, wall45=checks, eligible=sum(all(v.values()) for v in checks.values()))


def load_video(row, view):
    need(view in VIEWS, 'unsupported view')
    path = ROOT / row['source'] / 'media' / f"{row['i']}.npy"
    x = np.load(path, allow_pickle=False)
    need(x.shape == (32, 256, 256, 3) and x.dtype == np.uint8 and
         pixels(x) == row['sha'] and np.all(x[16:24] == 127), f'invalid pixels {path}')
    if view == 'B3':
        x[:16] = 127
    return x


def encode(proc, row, view):
    rgb = load_video(row, view)
    inp = dict(media=[dict(kind='video', rgb=rgb, local=row['indices'], fps=150)],
               prompt=PROMPT, labels=[''], separator='\n', tokens=['YES', 'NO'])
    feed, receipt = prepare(proc, inp)
    tm = token_map_from_processor_inputs(feed, proc)
    spans = align_video(tm, row['indices'], (16, 24), proc.video_processor.temporal_patch_size,
                        (16 if view == 'M_mid' else 0, 24))
    data = feed['pixel_values_videos'].numpy().reshape(len(spans), -1)
    signature = dict(raw=[pixels(rgb[:16]), pixels(rgb[16:24]), pixels(rgb[24:])],
                     processed=[pixels(data[:8]), pixels(data[8:12]), pixels(data[12:])],
                     receipt=digest(receipt), layout=digest([receipt['input_ids_sha256'],
                         receipt['tags'], receipt['grid'], receipt['answer_ids'], row['indices'], PROMPT]))
    return feed, receipt['answer_ids'], spans, signature


def verify_block(rows):
    grid = {(r['strength'], r['pad']): r for r in rows}
    need(len(rows) == len(grid) == 4 and set(grid) == {(s, p) for s in (0, 1) for p in ('NEAR', 'FAR')},
         'incomplete factorial')
    need(len({r['family'] for r in rows}) == len({r['split'] for r in rows}) == 1, 'mixed scene')
    need(len({r['inputs'][v]['layout'] for r in rows for v in VIEWS}) == 1, 'prompt or timing mismatch')
    for r in rows:
        need(r['gold'] == (r['strength'] == int(r['pad'] == 'FAR')), 'contact label mismatch')
    for s in (0, 1):
        need(grid[s, 'NEAR']['e'] == grid[s, 'FAR']['e'], 'elasticity mismatch')
    need(grid[0, 'NEAR']['e'] < grid[1, 'NEAR']['e'], 'reversed intervention')
    for kind in ('raw', 'processed'):
        for r in rows:
            visible, blank = [r['inputs'][v][kind] for v in VIEWS]
            need(visible[1:] == blank[1:] and visible[0] != blank[0], 'B3 mismatch')
        need(len({r['inputs']['B3'][kind][0] for r in rows}) == 1, 'early leakage')
        for pad in ('NEAR', 'FAR'):
            a, b = [grid[s, pad]['inputs']['M_mid'][kind] for s in (0, 1)]
            need(a[0] != b[0] and a[1:] == b[1:], 'late mismatch or no early change')
        for s in (0, 1):
            a, b = [grid[s, p]['inputs']['M_mid'][kind] for p in ('NEAR', 'FAR')]
            need(a[:2] == b[:2] and a[2] != b[2], 'early mismatch or no pad change')


def audit(proc):
    transfer = screen_transfer()
    groups = defaultdict(list)
    owners = {}
    for source, (count, sha) in SOURCES.items():
        path = ROOT / source / 'scenes.json'
        need(file_sha(path) == sha, f'changed source {source}')
        scenes = read(path)
        need(len(scenes['rows']) == count * 4, 'wrong scene count')
        for x in scenes['rows']:
            block = x['block']
            split = 'test' if source == 'wall_dynamics_v8' else ('train' if block < 48 else 'dev')
            need(x['gold'] == x['check']['gold'] and x['impact'] > 18/150, 'physics mismatch')
            row = dict(source=source, split=split, indices=scenes['indices'], family=digest(x['params']),
                       **{k: x[k] for k in ('i', 'block', 'strength', 'pad', 'gold', 'sha', 'e', 'obs')})
            row['inputs'] = {v: encode(proc, row, v)[-1] for v in VIEWS}
            group = f'{source}/{block}'
            for token in (row['family'], row['sha'], row['inputs']['M_mid']['raw'][0],
                          row['inputs']['M_mid']['raw'][2]):
                need(owners.setdefault(token, group) == group, 'duplicate scene across groups')
            groups[group].append(row)
        print('checked', source, count, flush=True)
    for rows in groups.values():
        verify_block(rows)
    need(len(groups) == sum(n for n, _ in SOURCES.values()), 'wrong block count')
    return dict(schema=1, transfer=transfer, prompt=PROMPT, fps=150, groups=groups)
