"""WallLab native-video residual experiments: audit, run, replay."""
import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess

import numpy as np

from .backend import Qwen, model_receipt
from .core import HOME, digest, file_sha, need, read, write
from .counterfactual import (PROMPT, ROOT, SOURCES, VIEWS, audit, encode, specification,
                             verify_block)
from .residual import positions, prefill

MODELS = specification('Wall45')['models']
SPLITS = dict(train=48, dev=12, test=16)
SMOKE = dict(train=4, dev=2, test=2)
REGIONS = ['early', 'middle', 'late', 'last', 'question']


def question_positions(ids, prompt_ids):
    starts = [k for k in range(len(ids)) if ids[k:k + len(prompt_ids)] == prompt_ids]
    need(prompt_ids and len(starts) == 1, 'ambiguous question tokens')
    return list(range(starts[0], starts[0] + len(prompt_ids)))


def shuffled_delta(recipient, donor, seed):
    # Preserve perturbation norm before casting back to the model dtype.
    order = np.random.default_rng(seed).permutation(len(donor))
    difference = donor.float() - recipient.float()
    return (recipient.float() + difference[order]).to(recipient.dtype)



def select(plan, smoke):
    need(plan['schema'] == 1 and plan['prompt'] == PROMPT and plan['fps'] == 150, 'wrong protocol')
    counts = Counter()
    selected = {}
    families = set()
    for source, (n, sha) in SOURCES.items():
        path = ROOT / source / 'scenes.json'
        need(file_sha(path) == sha, 'source drift')
        data = read(path)
        for b in range(n):
            key = f'{source}/{b}'
            rows = plan['groups'][key]
            verify_block(rows)
            split = 'test' if source == 'wall_dynamics_v8' else ('train' if b < 48 else 'dev')
            for row in rows:
                x = data['rows'][row['i']]
                need(row['source'] == source and row['block'] == b and row['split'] == split
                     and row['indices'] == data['indices'] and row['family'] == digest(x['params'])
                     and all(row[k] == x[k] for k in ('i', 'block', 'strength', 'pad', 'gold', 'sha', 'e', 'obs')),
                     'source or split mismatch')
            need(rows[0]['family'] not in families, 'family leakage')
            families.add(rows[0]['family'])
            counts[split] += 1
            if not smoke or counts[split] <= SMOKE[split]:
                selected[key] = rows
    need(counts == SPLITS and len(plan['groups']) == sum(counts.values()), 'invalid splits')
    return selected


def margin(logits):
    return logits[0] - logits[1]


def run_block(engine, rows, layers, patch_layers):
    records, features, effects = [], [], []
    for view in VIEWS:
        cache = {}
        for row in rows:
            feed, ids, spans, sig = encode(engine.proc, row, view)
            need(sig == row['inputs'][view], 'processor drift')
            regions = positions(spans, feed.input_ids.shape[1])
            regions['question'] = question_positions(feed.input_ids[0].tolist(),
                engine.proc.tokenizer.encode(PROMPT, add_special_tokens=False))
            need(list(regions) == REGIONS and min(regions['question']) > max(regions['late']),
                 'question alignment failed')
            inputs = (engine.model, feed, ids, regions)
            patching = row['split'] == 'test' and patch_layers
            logits, states, bank = prefill(*inputs, layers=layers, save_region='early' if patching else None)
            features.append(np.stack([states[i].numpy() for i in layers]))
            records.append(dict(**{k: row[k] for k in ('split', 'family', 'strength', 'pad', 'gold', 'i', 'obs')},
                                view=view, logits=logits, input_sha256=digest(sig)))
            if patching:
                cache[row['strength'], row['pad']] = (inputs, logits, bank, row)
        for (s, pad), (args, base, bank, row) in cache.items():
            _, donor_base, donor, other = cache[1-s, pad]
            control = cache[s, 'FAR' if pad == 'NEAR' else 'NEAR'][2]
            need(prefill(*args)[0] == base, 'capture altered logits')
            for layer in patch_layers:
                def replace(source):
                    return prefill(*args, patch=(layer, 'early', source[layer]))[0]
                own = replace(bank)
                same_early = replace(control)
                changed = replace(donor)
                seed = 721 + row['block']
                noise = replace({layer: shuffled_delta(bank[layer], donor[layer], seed)})
                need(own == same_early == base, 'identity or fixed-early control failed')
                if view == 'B3':
                    need(changed == base == donor_base == noise, 'B3 negative control failed')
                sign = 1 if other['gold'] else -1
                effects.append(dict(family=row['family'], view=view, layer=layer, pad=pad,
                                    recipient=row['i'], donor=other['i'], donor_gold=other['gold'],
                                    baseline=base, donor_baseline=donor_base, patched=changed,
                                    self_patch=own, fixed_early=same_early, shuffled=noise, seed=seed,
                                    signed_delta=sign * (margin(changed) - margin(base))))
            need(prefill(*args)[0] == base, 'hook cleanup failed')
    return records, np.stack(features), effects


def run(args):
    from .__main__ import code_sha
    plan = read(args.plan)
    groups = select(plan, args.smoke)
    layers, patches = args.layers, args.patch_layers
    need(len(set(layers)) == len(layers) and len(set(patches)) == len(patches)
         and set(patches) <= set(layers), 'patch layers must be a unique subset of layers')
    cfg = MODELS[args.model]
    path = HOME / cfg['path']
    adapter = HOME / cfg['adapter'] if 'adapter' in cfg else None
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    need(gpu and ',' not in gpu, 'select one GPU')
    if os.environ.get('WALLLAB_ALLOW_SHARED') != '1':
        busy = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-compute-apps=pid',
                                        '--format=csv,noheader,nounits'], text=True)
        need(not busy.strip(), 'GPU busy')
    d = args.out
    d.mkdir(parents=True, exist_ok=False)
    meta = dict(model=args.model, weights=model_receipt(path, adapter), plan_sha256=digest(plan),
                code_sha256=code_sha(), layers=layers, patch_layers=patches, regions=REGIONS,
                smoke=args.smoke, groups=list(groups))
    engine = Qwen(cfg, path, adapter)
    meta['environment'] = engine.environment
    write(d/'run.json', meta)
    rows, effects, features = [], [], []
    for key, block in groups.items():
        r, f, e = run_block(engine, block, layers, patches)
        rows.extend(r)
        features.append(f)
        effects.extend(e)
        print(key, len(rows), len(effects), flush=True)
    np.save(d/'features.npy', np.concatenate(features), allow_pickle=False)
    write(d/'samples.json', rows)
    write(d/'effects.json', effects)
    write(d/'hashes.json', {name: file_sha(d/name) for name in
                            ('run.json', 'samples.json', 'effects.json', 'features.npy')})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='command', required=True)
    a = sub.add_parser('audit')
    a.add_argument('--out', type=Path, required=True)
    r = sub.add_parser('run')
    r.add_argument('--plan', type=Path, required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--model', choices=MODELS, required=True)
    r.add_argument('--layers', type=int, nargs='+', required=True)
    r.add_argument('--patch-layers', type=int, nargs='*', default=[])
    r.add_argument('--smoke', action='store_true')
    p = sub.add_parser('replay')
    p.add_argument('--run', type=Path, required=True)
    args = cli.parse_args()
    if args.command == 'audit':
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(HOME / MODELS['base']['path'], local_files_only=True)
        plan = audit(proc)
        select(plan, False)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write(args.out, plan)
        print('eligible groups', len(plan['groups']), 'Wall45', plan['transfer']['eligible'])
    elif args.command == 'run':
        run(args)
    else:
        from .linear_probe import replay
        replay(args.run)


if __name__ == '__main__':
    main()
