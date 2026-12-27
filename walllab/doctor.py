"""Read-only config audit and optional V5 evidence replay. Never schedules a job."""
import argparse
import json
import math
from pathlib import Path

from . import core, train
from .core import HOME, digest, file_sha, need, read

CONFIGS = HOME / 'configs'
OUTPUTS = HOME.parent / 'outputs'


def configs():
    counts = {}
    for name, folder, loader in [('evaluation', CONFIGS, core.config),
                                 ('training', CONFIGS / 'train', train.config)]:
        paths = sorted(folder.glob('*.yaml'))
        need(paths, f'no {name} configs under {folder}')
        for path in paths:
            try:
                loader(path)
            except Exception as exc:
                raise ValueError(f'{path}: {exc}') from exc
        counts[name] = len(paths)
    return counts


def check_steps(log, steps):
    need(len(log) == steps, 'incomplete training log')
    for i, row in enumerate(log, 1):
        need(row['global_step'] == i and row['total_steps'] == steps, f'step mismatch at {i}')
        need(all(math.isfinite(row[k]) for k in ('loss', 'loss_avg', 'grad_norm', 'lr')),
             f'nonfinite training value at {i}')


def training():
    cfg = train.config(CONFIGS / 'train/wall_stage2_mid_v5_instruct_lora.yaml')
    train.preflight(cfg, check_tokens=False, check_model_hashes=False)
    run = OUTPUTS / 'training_v5/runs' / cfg['run_id']
    summary = read(run / 'train_summary.json')
    need(summary['status'] == 'complete' and summary['config_sha256'] == digest(cfg),
         'training status or config mismatch')
    tr = summary['training']
    ds = cfg['dataset']
    epochs = cfg['training']['epochs']
    batch = cfg['training']['per_device_train_batch_size'] * cfg['training']['gradient_accumulation_steps']
    steps = epochs * math.ceil(ds['expect_train'] / batch)
    need(tr['global_step'] == tr['total_steps'] == steps and tr['epochs'] == epochs,
         'unexpected training length')
    check_steps([json.loads(s) for s in (run / 'train_log.jsonl').read_text().splitlines()], steps)
    sel = read(OUTPUTS / 'wall_v5_transfer/selection.json')
    dev = {r['id']: r['answer_token'] for r in map(json.loads, train.resolve(ds['pilot']).read_text().splitlines())
           if r['split'] == ds['eval_split']}
    need(len(dev) == ds['expect_eval'], 'dev set mismatch')
    need([r['epoch'] for r in sel['epochs']] == list(range(1, epochs + 1)), 'epoch list mismatch')
    for e in range(1, epochs + 1):
        path = run / f'eval_epoch{e}.jsonl'
        need(file_sha(path) == sel['dev_digests'][e - 1], f'epoch {e} predictions changed')
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        need(len(rows) == len(dev) and {r['id']: r['gold'] for r in rows} == dev, 'dev labels mismatch')
        need((run / f'checkpoints/epoch_{e}/adapter_model.safetensors').stat().st_size > 0,
             f'empty adapter {e}')
    best = max(sel['epochs'], key=lambda r: r['primary'])['epoch']
    need(best == sel['epoch'] and
         file_sha(run / f'checkpoints/epoch_{best}/adapter_model.safetensors') == sel['sha256'],
         'selected adapter mismatch')
    return dict(steps=steps, dev_per_epoch=len(dev), selected_epoch=best)


def check_run(path, expected):
    from .__main__ import replay
    result = replay(path)
    need(result['new'] + result['reused'] == expected, f'{path}: unexpected call count')
    need(digest(result) == digest(read(path / 'metrics.json')), f'{path}: metrics drift')
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alignment', action='store_true', help='map the original smoke videos to temporal tokens')
    parser.add_argument('--archives', action='store_true', help='replay stored behavior archives')
    parser.add_argument('--workspace', action='store_true', help='require V5 training and evaluation artifacts')
    parser.add_argument('--smoke', type=Path, help='completed wall_smoke_v5_e2 run directory')
    check(parser.parse_args())


def check(args):
    from .config_tree import verify_migration
    report = dict(configs=configs(), layered=verify_migration())
    if args.archives:
        from .__main__ import replay
        root = HOME.parent / 'test_results/wall_eval_yaml'
        archives = sorted(f.parent for f in root.glob('*/config.resolved.json'))
        need(archives, 'no behavior archives')
        for path in archives:
            need(digest(replay(path)) == digest(read(path/'metrics.json')), f'{path}: archive drift')
        report['archives'] = len(archives)
    if args.alignment:
        from .flow import smoke_alignment
        report['alignment'] = smoke_alignment()
    if args.workspace:
        report['training'] = training()
        runs = OUTPUTS / 'wall_v5_transfer/runs'
        report['replay'] = {
            'Wall45': check_run(runs / 'wall_v5_transfer_Wall45', 1620),
            'readout': check_run(runs / 'wall_v5_transfer_readout', 1728),
            'original': check_run(OUTPUTS / 'wall_v5_original/wall_v5_original', 270),
        }
    if args.smoke:
        need(read(args.smoke / 'config.resolved.json') == core.config(CONFIGS / 'wall_smoke.yaml'),
             'smoke config mismatch')
        report['smoke'] = check_run(args.smoke, 12)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
