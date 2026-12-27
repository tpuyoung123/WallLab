"""YAML adapters for existing cohort tools, synthetic probes and V5 recipes."""
from fractions import Fraction
from itertools import product
import json
import os
import re
import shutil
import subprocess
import sys

from .core import HOME, digest, fields, file_sha, need, read, write


def input_path(value, d):
    if value.startswith('runs/'):
        return (d.parent / value[5:]).resolve()
    return (HOME / value).resolve()


def arguments(c, d):
    from . import cohorts, probes
    module = {'cohort': cohorts, 'synthetic': probes}[c['tool']]
    command = c['action']
    option = '--out-dir' if command == 'c1-crops' else '--out'
    dest = d
    if module is cohorts and command != 'c1-crops':
        dest = d / 'cohort.json'
    if command in ('bipolar', 'rule-bipolar'):
        dest = d / 'manifest.json'
    argv = [command, option, str(dest)]
    for k, v in c['options'].items():
        need(re.fullmatch('[a-z][a-z0-9_]*', k) and k not in ('out', 'out_dir'), 'invalid option')
        if k in ('src','all','exclude','audit','clips','root','manifest','cohort','model'):
            v = str(input_path(v, d))
        if k == 'prefix':
            need(re.fullmatch('[a-zA-Z0-9_-]+', v), 'invalid crop prefix')
        if type(v) is bool:
            need(k in ('include_key2','require_horizontal','greedy','resume','stop_on_answer',
                       'prefill_closed_think'), 'unexpected boolean option')
        if v is not False:
            argv.append('--' + k.replace('_','-'))
            if v is not True:
                argv.append(str(v))
    module.parser().parse_args(argv)
    return module, argv


def validate(c):
    fields(c, 'run_id tool action options')
    need(re.fullmatch(r'[A-Za-z0-9_-]+', c['run_id']) and isinstance(c['options'], dict),
         'invalid utility settings')
    opts = c['options']
    if c['tool'] in ('cohort','synthetic'):
        arguments(c, HOME/'outputs'/c['run_id'])
    elif c['tool'] == 'dataset' and c['action'] in ('manifest', 'pilot'):
        fields(opts, 'subset_root' if c['action'] == 'manifest' else 'subset_root manifest total seed')
        if c['action'] == 'pilot':
            need(opts['total'] == 2000 and type(opts['seed']) is int, 'pilot v1 contract')
    elif c['tool'] == 'v5' and c['action'] == 'select':
        fields(opts, 'training run metric tie')
        from .train import normalize
        normalize(opts['training'])
        need(opts['metric'] in ('macro_cell','strict_accuracy') and opts['tie'] in ('earlier','later'),
             'invalid checkpoint rule')
    elif c['tool'] == 'v5' and c['action'] == 'build':
        fields(opts, 'source manifest recipe')
        need(opts['recipe'] == 'frozen_v5', 'unknown curriculum')
    else:
        raise ValueError('unknown tool/action')


def build(opts, d):
    """Run the frozen builder in an isolated layout. Never overwrite pinned inputs."""
    source = (HOME / opts['source']).resolve()
    work = d / 'outputs/training_v5'
    work.mkdir(parents=True)
    configs = d / 'WallLab/configs/train'
    configs.mkdir(parents=True)
    v4 = 'wall_stage2_mid_v4_instruct_lora.yaml'
    shutil.copy(HOME/'configs/train'/v4, configs/v4)
    (work.parent/'training_v4').mkdir()
    (work.parent/'training_v4/manifest_v4.json').symlink_to((HOME/opts['manifest']).resolve())
    # The trainer deliberately rejects media that resolve outside the manifest directory.
    shutil.copytree(source/'media', work/'media')
    for name in ('subset', 'review.json', 'scenes.json', 'verified_physics.json', 'staged.json'):
        need((source/name).exists(), f'missing {name}')
        (work/name).symlink_to(source/name)
    # Executable programs are always from the versioned recipe, never from YAML.
    for name in ('review.py', 'build.py', 'audit.py'):
        shutil.copy(HOME.parent/'outputs/training_v5'/name, work/name)
    for name in ('build.py','audit.py'):
        with (d/(name+'.log')).open('w') as log:
            subprocess.run([sys.executable, str(work/name)], check=True, stdout=log,
                           env=dict(os.environ, PYTHONPATH=str(HOME), PYTHONOPTIMIZE=''))
    from .config_tree import load_yaml
    from .train import normalize
    cfg = load_yaml(configs/'wall_stage2_mid_v5_instruct_lora.yaml')
    for key in ('pilot', 'audit', 'manifest'):
        cfg['dataset'][key] = os.path.relpath(work / cfg['dataset'][key].split('/')[-1], HOME)
    import yaml
    (d/'training.yaml').write_text(yaml.safe_dump(normalize(cfg), sort_keys=False))
    from .train import preflight
    preflight(cfg, check_tokens=False, check_model_hashes=False)
    return read(work/'audit_report_v5.json')


def select(opts):
    from .train import preflight, resolve
    cfg = opts['training']
    preflight(cfg, check_tokens=False, check_model_hashes=False)
    ds = cfg['dataset']
    run = (HOME / opts['run']).resolve()
    summary = read(run/'train_summary.json')
    need(summary['status'] == 'complete' and summary['config_sha256'] == digest(cfg), 'training drift')
    dev = {x['id']:x for x in map(json.loads, resolve(ds['pilot']).read_text().splitlines())
           if x['split'] == ds['eval_split']}
    meta = {r['trial_id']:r for r in read(resolve(ds['manifest']))['trials']}
    cells = list(product(('autonomous','qualitative'), ('B0','M_mid'), ('NEAR','FAR'), ('YES','NO')))
    from .v5_transfer import specification
    regex = specification('Wall45')['answers']
    scores, hashes = {}, []
    for epoch in range(1, cfg['training']['epochs'] + 1):
        path = run/f'eval_epoch{epoch}.jsonl'
        rows = list(map(json.loads, path.read_text().splitlines()))
        need(len(rows) == len(dev) == ds['expect_eval'] and {x['id'] for x in rows} == set(dev), 'dev IDs')
        hashes.append(file_sha(path))
        counts = {cell: [] for cell in cells}
        for x in rows:
            q = dev[x['id']]
            tid, = q['trial_ids']
            truth = meta[tid]
            gold = 'YES' if truth['contact'] else 'NO'
            need(x['gold'] == q['answer_token'] == gold, 'dev truth mismatch')
            text = x['text'].strip().upper()
            match = re.fullmatch(regex[q['task']]['parse'], text)
            ok = bool(match and match[1] == gold and 'OCCLUDED' not in text)
            counts[q['task'], q['arm'], truth['pad'], gold].append(ok)
        need(all(counts.values()), 'missing dev cell')
        scores[epoch] = (sum(Fraction(sum(v),len(v)) for v in counts.values()) / len(cells)
                         if opts['metric'] == 'macro_cell' else Fraction(sum(map(sum,counts.values())),len(rows)))
    best = max(scores, key=lambda e: (scores[e], e if opts['tie'] == 'later' else -e))
    adapter = run / f'checkpoints/epoch_{best}'
    return dict(epoch=best, adapter=str(adapter), sha256=file_sha(adapter/'adapter_model.safetensors'),
                dev_digests=hashes, epochs=[dict(epoch=e, primary=float(v)) for e,v in scores.items()],
                metric=opts['metric'], tie=opts['tie'])


def execute(cfg, cmd, d):
    if cmd in ('plan','preflight'):
        for key, value in cfg['options'].items():
            if cmd == 'preflight' and key in ('src','all','exclude','audit','clips','root','manifest',
                                               'cohort','model','run','source','subset_root'):
                need(input_path(value, d).exists(), f'missing {key}: {value}')
        print(cfg['tool'], cfg['action'], d, digest(cfg))
        return
    d.mkdir(parents=True, exist_ok=False)
    write(d/'config.resolved.json', cfg)
    if cfg['tool'] == 'dataset':
        from . import dataset
        opts = cfg['options']
        root = (HOME / opts['subset_root']).resolve()
        if cfg['action'] == 'manifest':
            dataset.build_manifest(root, d / 'manifest.json')
        else:
            dataset.generate_pilot(root, HOME / opts['manifest'], d, opts['total'], opts['seed'])
        return
    if cfg['tool'] != 'v5':
        module, argv = arguments(cfg, d)
        module.main(argv)
        if cfg['action'] in ('bipolar', 'rule-bipolar'):
            source = input_path(cfg['options']['src'], d).parent
            dest = d/'manifest.json'
            doc = read(dest)
            for case in doc['cases']:
                for name in ('image_a','image_b'):
                    case[name] = os.path.relpath(source / case[name], d)
            write(dest, doc)
        return
    if cfg['action'] == 'select':
        result = select(cfg['options'])
        write(d/'selection.json', result)
        print(result['epoch'], result['epochs'])
    else:
        result = build(cfg['options'], d)
        need(result['passed'], 'curriculum audit failed')
        print('V5 audit passed', d/'training.yaml')
