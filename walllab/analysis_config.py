"""Validation and orchestration of a frozen physical cohort with configurable readouts."""
import re
from types import SimpleNamespace

from .core import HOME, digest, fields, need, read, write


def unique(items, allowed, empty=False):
    need(isinstance(items, list) and (items or empty) and len(items) == len(set(items))
         and set(items) <= set(allowed), f'invalid selection {items}')


def validate(c):
    from .counterfactual import PROMPT, SOURCES, VIEWS
    from .trace import REGIONS, SPLITS
    from .linear_probe import BINARY, CONTINUOUS
    fields(c, 'run_id models dataset smoke hidden_states linear_probe activation_patching attention_knockout statistics')
    need(re.fullmatch(r'[\w-]+', c['run_id']) and type(c['smoke']) is bool, 'invalid run settings')
    dataset = dict(protocol='physics76_v1', sources={k: dict(groups=n, sha256=h) for k, (n,h) in SOURCES.items()},
                   splits=SPLITS, views=list(VIEWS), fps=150, cuts=[16, 24], prompt=PROMPT)
    need(digest(c['dataset']) == digest(dataset), 'frozen physics76_v1 changed')
    need(isinstance(c['models'], dict) and c['models'], 'models missing')
    for name, m in c['models'].items():
        fields(m, 'path dtype attention min_free_gib', 'adapter')
        need(re.fullmatch(r'[a-zA-Z0-9_-]+', name) and m['attention'] == 'sdpa' and
             m['dtype'] == 'bfloat16' and 8 <= m['min_free_gib'] <= 80 and
             m['path'] == '../models/Qwen3-VL-4B-Instruct', 'invalid analysis model')
        if 'adapter' in m:
            need(isinstance(m['adapter'], str) and m['adapter'], 'invalid adapter')
    h, p, a, k, s = [c[x] for x in ('hidden_states','linear_probe','activation_patching',
                                     'attention_knockout','statistics')]
    fields(h, 'layers regions')
    fields(a, 'layers region bidirectional controls')
    fields(k, 'layers target')
    for section in (h, a, k):
        unique(section['layers'], range(36), empty=section is not h)
        need(all(type(i) is int for i in section['layers']), 'invalid layer')
    unique(h['regions'], REGIONS)
    need(set(a['layers']) <= set(h['layers']) and a['region'] == 'early' and a['bidirectional'] is True
         and a['controls'] == ['identity','fixed_early','shuffled','B3'], 'invalid patch contract')
    need(k['target'] in ('video-to-last','video-to-question','question-to-last','cross-frame'),
         'unsupported knockout')
    fields(p, 'enabled method alpha threshold targets cross_time')
    unique(p['targets'], BINARY + CONTINUOUS)
    need(p['method'] == 'ridge' and type(p['enabled']) is bool and type(p['cross_time']) is bool
         and type(p['alpha']) in (float, int) and 0 < p['alpha'] < float('inf')
         and 0 < p['threshold'] < 1, 'invalid linear probe')
    fields(s, 'seed bootstrap confidence')
    need(type(s['bootstrap']) is int and 1 <= s['bootstrap'] <= 1000000 and 0 < s['confidence'] < 1
         and type(s['seed']) is int and 0 <= s['seed'] < 2**32, 'invalid statistics')


def execute(c, command, d, supplied):
    from . import trace, linear_probe
    from .counterfactual import audit
    from transformers import AutoProcessor
    plan_path = d / 'plan.json'
    cached = supplied or plan_path.exists()
    if supplied:
        plan = read(supplied)
    elif plan_path.exists():
        plan = read(plan_path)
    else:
        proc = AutoProcessor.from_pretrained(HOME / next(iter(c['models'].values()))['path'],
                                             local_files_only=True)
        plan = audit(proc)
    groups = trace.select(plan, c['smoke'])
    need(not plan_path.exists() or digest(read(plan_path)) == digest(plan), 'changed plan')
    write(plan_path, plan)
    print('selected scenes', len(groups), 'models', list(c['models']))
    if command == 'plan':
        return
    if command == 'preflight':
        from .backend import model_receipt
        from .counterfactual import encode, VIEWS
        proc = AutoProcessor.from_pretrained(HOME / next(iter(c['models'].values()))['path'],
                                             local_files_only=True)
        if cached:
            for block in groups.values():
                for row in block:
                    for view in VIEWS:
                        need(encode(proc, row, view)[-1] == row['inputs'][view], 'processor drift')
        receipts = {key: model_receipt(HOME / m['path'], HOME / m['adapter'] if 'adapter' in m else None)
                    for key, m in c['models'].items()}
        write(d/'preflight.json', dict(plan_sha256=digest(plan), weights=receipts))
        return
    need(all(not (d / name).exists() for name in c['models']), 'use new output directory')
    for name in c['models']:
        args = SimpleNamespace(plan=plan_path, out=d/name, model=name, smoke=c['smoke'],
                               layers=c['hidden_states']['layers'], patch_layers=c['activation_patching']['layers'])
        trace.run(args, c)
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        linear_probe.replay(d/name)
