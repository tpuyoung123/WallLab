"""Cohort subsetting and ROI schedule builders for WallLab experiments."""
import argparse
from pathlib import Path
import numpy as np
from . import cohort as data
from .cohort import pixels
from .core import digest, file_sha, need, read, write


def build_wall45(audit_path, clips_dir, out_path, array_prefix):
    """Original 45 accepted pairs from outputs/wall_rerun_16 (32x256x256 pinned arrays)."""
    audit = read(Path(audit_path))
    accepted = audit['accepted']
    need(len(accepted) == 90 and len({r['pair_id'] for r in accepted}) == 45, 'unexpected original audit')
    by = {}
    for r in accepted:
        by.setdefault(r['pair_id'], []).append(r)
    pairs = []
    for pid in sorted(by):
        rr = sorted(by[pid], key=lambda x: x['copy'])
        need([x['copy'] for x in rr] == [0, 1] and rr[0]['label'] != rr[1]['label'], 'bad pair')
        clips = []
        for r in rr:
            arr = np.load(Path(clips_dir) / r['artifact'], allow_pickle=False)
            need(arr.shape == (32, 256, 256, 3) and arr.dtype == np.uint8, 'bad clip array')
            idx = list(map(int, r['source_indices']))
            need(len(idx) == 32 and len(set(idx)) == 32 and idx[-1] == int(r['cutoff']) == int(r['cue_frame']), 'bad source indices')
            clips.append(dict(video=r['path'], impact=int(r['early_collision']), array=array_prefix + r['artifact'],
                              indices=idx, rgb_sha256=pixels(arr), schedules={'original': {'indices': idx}}))
        pairs.append(dict(pair_id=pid, clips=clips))
    write(Path(out_path), dict(pairs=pairs))
    return dict(pairs=len(pairs), clips=2 * len(pairs), sha256=file_sha(Path(out_path)))


def build_mid_v2_cohort(src_path, out_path, early_end=110, n_early=16, n_mid=8, n_late=8, include_key2=False):
    """Add mid_v2 32-slot schedule (full early rebound+landing, middle occlusion, late reset..cutoff)."""
    doc = read(Path(src_path))
    pairs = doc['pairs']
    need(n_early + n_mid + n_late == 32, 'schedule must total 32 slots')
    out_pairs = []
    for pair in pairs:
        clips = []
        for c in pair['clips']:
            orig = c['indices']
            need(len(orig) == 32, 'expected 32 original indices')
            reset, cutoff = int(orig[22]), int(orig[-1])
            need(early_end + 5 < reset < cutoff, f'invalid reset/cutoff for early_end={early_end}: {reset}/{cutoff}')
            early = np.rint(np.linspace(0, early_end, n_early)).astype(int).tolist()
            mid = np.rint(np.linspace(early_end + 5, reset - 1, n_mid)).astype(int).tolist()
            late = np.rint(np.linspace(reset, cutoff, n_late)).astype(int).tolist()
            ix = early + mid + late
            need(len(ix) == 32 and len(set(ix)) == 32 and ix == sorted(ix) and ix[-1] == cutoff,
                 f'invalid mid_v2 schedule: {ix}')
            cc = dict(c)
            scheds = dict(c.get('schedules', {}))
            scheds['mid_v2'] = {'indices': ix}
            if include_key2:
                scheds['key2_t66'] = {'indices': [int(c['impact']) + 66, cutoff]}
                scheds['key2_f110'] = {'indices': [int(early_end), cutoff]}
            cc['schedules'] = scheds
            clips.append(cc)
        out_pairs.append(dict(pair, clips=clips))
    write(Path(out_path), dict(pairs=out_pairs))
    return dict(pairs=len(out_pairs), clips=2 * len(out_pairs), early_end=early_end,
                slots=[n_early, n_mid, n_late], sha256=file_sha(Path(out_path)))


def subset_pairs(all_path, exclude_path, out_path, root=None, require_horizontal=False):
    pairs = read(Path(all_path))['pairs']
    exclude = {p['pair_id'] for p in read(Path(exclude_path))['pairs']}
    keep = [p for p in pairs if p['pair_id'] not in exclude]
    skipped = []
    if require_horizontal:
        need(root is not None, 'require root for horizontal-normal filter')
        root = Path(root).resolve()
        kept = []
        for p in keep:
            src = data.native(root, p['clips'][0])
            if abs(src['normal'][0]) > .99:
                kept.append(p)
            else:
                skipped.append(p['pair_id'])
        keep = kept
    need(keep and len({p['pair_id'] for p in keep}) == len(keep), 'empty or duplicate holdout')
    write(Path(out_path), dict(pairs=keep))
    return dict(pairs=len(keep), skipped=skipped, sha256=file_sha(Path(out_path)))


def _bbox(mask):
    ys, xs = np.where(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _clip_stats(src, k):
    m = src['masks'][f'{k:04d}']
    tm = data.mask(m, src['target'])
    wm = data.mask(m, src['wall'])
    need(tm is not None and wm is not None and tm.any() and wm.any(), 'missing target/wall mask')
    tb = _bbox(tm)
    cy, cx = np.where(tm)
    ys, xs = np.where(wm)
    return dict(target_bbox=tb, touches_border=bool(tb[0] == 0 or tb[1] == 0 or tb[2] == 256 or tb[3] == 256),
                wall_bbox=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                target_mask=tm, wall_mask=wm, dist=float(data.measure(src, dict(measure='wall_normal_distance'), k)),
                centroid=[float(cx.mean()), float(cy.mean())])


def _pair_crop(stats):
    tx0 = min(s['target_bbox'][0] for s in stats)
    ty0 = min(s['target_bbox'][1] for s in stats)
    tx1 = max(s['target_bbox'][2] for s in stats)
    ty1 = max(s['target_bbox'][3] for s in stats)
    wall = stats[0]['wall_mask'] | stats[1]['wall_mask']
    object_left = (tx0 + tx1) / 2 < (stats[0]['wall_bbox'][0] + stats[0]['wall_bbox'][2]) / 2
    wy = np.arange(256)[:, None]
    band = wall & (wy >= max(0, ty0 - 48)) & (wy <= min(255, ty1 + 48))
    if not band.any():
        band = wall
    ys, xs = np.where(band)
    wx0, wx1 = int(xs.min()), int(xs.max()) + 1
    strip = band & ((np.arange(256)[None, :] < wx0 + 64) if object_left else (np.arange(256)[None, :] >= wx1 - 64))
    sy, sx = np.where(strip)
    ux0, uy0 = min(tx0, int(sx.min())), min(ty0, int(sy.min()))
    ux1, uy1 = max(tx1, int(sx.max()) + 1), max(ty1, int(sy.max()) + 1)
    ux0, uy0, ux1, uy1 = max(0, ux0 - 8), max(0, uy0 - 8), min(256, ux1 + 8), min(256, uy1 + 8)
    x0, y0 = (ux0 // 32) * 32, (uy0 // 32) * 32
    x1, y1 = -(-ux1 // 32) * 32, -(-uy1 // 32) * 32
    box = [int(x0), int(y0), int(min(256, x1)), int(min(256, y1))]
    x, y, u, b = box
    for s in stats:
        need(s['target_mask'][y:b, x:u].sum() == s['target_mask'].sum(), 'target cut by ROI crop')
        need(s['wall_mask'][y:b, x:u].any(), 'wall missing from ROI crop')
    return box, object_left


def build_c1_crops(root, cohort_path, out_dir, prefix, offsets=(('t21', 21), ('t66', 66))):
    root = Path(root).resolve()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = read(Path(cohort_path))['pairs']
    schedules = {name: {} for name, _ in offsets}
    stats_out = {name: [] for name, _ in offsets}
    for pair in pairs:
        pid = pair['pair_id']
        srcs = [data.native(root, c) for c in pair['clips']]
        for name, off in offsets:
            k = pair['clips'][0]['impact'] + off
            stats = [_clip_stats(s, k) for s in srcs]
            box, object_left = _pair_crop(stats)
            x, y, u, b = box
            sep_x = abs(stats[0]['centroid'][0] - stats[1]['centroid'][0])
            sep_m = abs(stats[0]['dist'] - stats[1]['dist'])
            pos = [(s['centroid'][0] - (s['wall_bbox'][0] + s['wall_bbox'][2]) / 2) for s in stats]
            order_consistent = (stats[0]['dist'] - stats[1]['dist']) * (pos[0] - pos[1]) < 0
            schedules[name][pid] = box
            stats_out[name].append(dict(pair_id=pid, box=box, object_left=object_left, sep_x_px=round(sep_x, 3),
                                        sep_m=round(sep_m, 4), order_consistent=bool(order_consistent),
                                        small_gap=bool(sep_x < 10 or sep_m < 0.1),
                                        border=bool(any(s['touches_border'] for s in stats))))
    written = []
    for name, crops in schedules.items():
        body = {'format': 1, 'window': name, 'crops': crops, 'sha256': digest(crops)}
        out = out_dir / f'{prefix}_{name}_roi.json'
        write(out, body)
        written.append(dict(path=str(out), sha256=body['sha256'], crops=len(crops)))
    return dict(pairs=len(pairs), written=written,
                summary={name: dict(pairs=len(rows),
                                    order_consistent=sum(r['order_consistent'] for r in rows),
                                    object_left=sum(r['object_left'] for r in rows),
                                    small_gap=sum(r['small_gap'] for r in rows),
                                    border=sum(r['border'] for r in rows),
                                    sep_x_px_min=min(r['sep_x_px'] for r in rows),
                                    sep_x_px_median=float(np.median([r['sep_x_px'] for r in rows])),
                                    sep_x_px_max=max(r['sep_x_px'] for r in rows))
                         for name, rows in stats_out.items()})


def parser():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('wall45')
    p.add_argument('--audit', required=True)
    p.add_argument('--clips', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--array-prefix', default='../outputs/wall_rerun_16/clips/')
    p = sp.add_parser('subset')
    p.add_argument('--all', required=True)
    p.add_argument('--exclude', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--root')
    p.add_argument('--require-horizontal', action='store_true')
    p = sp.add_parser('c1-crops')
    p.add_argument('--root', required=True)
    p.add_argument('--cohort', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--prefix', required=True)
    p = sp.add_parser('mid-v2')
    p.add_argument('--src', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--early-end', type=int, default=110)
    p.add_argument('--include-key2', action='store_true')
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd == 'wall45':
        print(build_wall45(a.audit, a.clips, a.out, a.array_prefix))
    elif a.cmd == 'subset':
        print(subset_pairs(a.all, a.exclude, a.out, a.root, a.require_horizontal))
    elif a.cmd == 'mid-v2':
        print(build_mid_v2_cohort(a.src, a.out, early_end=a.early_end, include_key2=a.include_key2))
    else:
        print(build_c1_crops(a.root, a.cohort, a.out_dir, a.prefix))


if __name__ == '__main__':
    main()
