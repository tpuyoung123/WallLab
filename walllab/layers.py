"""Wall45 layered probes. Compile the finite decision table before any model readings."""
from collections import Counter, defaultdict
import re

import cv2
import numpy as np
import yaml

from .core import HOME, digest, file_sha, need, read
from . import cohort as data
from .plan import record, media_item

NAME = 'wall_layers_v6'
MODEL = 'qwen3_4b_instruct'
ZONES = {'NEAR': (0.25, 1.45), 'FAR': (1.95, 3.15)}
ARMS = {'A': ['model', 'model'], 'B': ['sim', 'model'],
        'C': ['model', 'sim'], 'D': ['sim', 'sim']}
VIEWS = ['B0', 'M_mid', 'B3']
DIST = [f'{i/10:.1f}' for i in range(41)]
EARLY = [0, 3, 6, 9, 12, 14, 16, 18, 21, 25, 30, 36, 43, 52, 65, 81]


PHYSICAL_RUN = NAME + '_physical'
PHYSICAL_L6 = (
    'In the first trial, the object rebounds from an upright wall. At source frame 81 '
    '(the last of the first 16 sampled frames), the horizontal distance from its center '
    'to the center plane of the wall is {distance} m. The scene resets. The same object '
    'approaches the same wall with the same horizontal speed as in the first trial. '
    'The floor pad now extends from {lo} to {hi} m from that plane, measured horizontally '
    'perpendicular to the wall. Will the object touch the pad in the new trial? Answer YES or NO.'
)


def specification(*, legacy=False):
    parent = yaml.safe_load((HOME/'configs/wall_ocp_cross_v5_20261226.yaml').read_text())
    distance = ('Estimate the horizontal distance from the center of the moving object to the '
                'center plane of the upright wooden wall. The wall rises 2.5 m above the floor. '
                'Answer only a number in meters from 0.0 to 4.0, with one decimal place.')
    prompts = {
        'L0': ('Compare the black dot in images A and B. Is its center in B to the LEFT, '
               'at the SAME horizontal position, or to the RIGHT of its center in A? '
               'If either image is entirely gray, answer HIDDEN. Give only one word.'),
        'L1': ('Which frames are replaced by uniform gray screens? Ignore physical objects such as curtains. '
               'Answer NONE for no replacement, MIDDLE for only the middle, or PREFIX for a hidden beginning.'),
        'L2_object': 'Use the image. ' + distance,
        'L2_pad': ('In the final frame, which horizontal interval does the yellow floor pad occupy, '
                   'measured perpendicular to the wall from its center plane? The wall rises 2.5 m above the floor. '
                   'Answer NEAR for 0.25 to 1.45 m or FAR for 1.95 to 3.15 m.'),
        'L3': ('Consider the overall horizontal motion relative to the upright wooden wall. Does the object approach, '
               'move away, or approach and then move away? Ignore timing and vertical motion. '
               'Answer only APPROACH, AWAY, or TURN.'),
        'L4': 'Use the last frame of the first trial shown here. ' + distance,
        'L4_speed': ('Two animations show dots moving away from a wall. Which dot traveled farther '
                     'over the same time? Answer only A or B.'),
        'L5': ('The scene resets for another trial with the same object. Use the last of the FIRST '
               '16 frames, before the reset. If the first 16 frames are entirely gray, answer OCCLUDED. '
               'Otherwise use that early frame only. ' + distance),
        # Preserve the archived prompt only for the original run ID.
        'L6': PHYSICAL_L6 if not legacy else ('A moving object rebounds from an upright wall. In the first trial its center is {distance} m '
               'from the wall center plane about 2.2 seconds after impact. The scene resets. The same '
               'object approaches the same wall at the same speed from the same launch position. '
               'The floor pad now extends from {lo} to {hi} m from that plane. '
               'Will the object touch the pad in the new trial? Answer YES or NO.'),
        'L7': parent['prompts']['templates']['P1']
    }
    tokens = dict(dot=['LEFT','SAME','RIGHT','HIDDEN'], mask=['NONE','MIDDLE','PREFIX'],
                  distance=DIST, pad=list(ZONES), motion=['APPROACH','AWAY','TURN'],
                  faster=['A','B'], recall=DIST+['OCCLUDED'], binary=['YES','NO'])
    answers = {}
    for name, choices in tokens.items():
        answers[name] = dict(scoring='generate', tokens=choices,
                             maps_to=[True,False] if name=='binary' else choices,
                             greedy=True, batch=4, max_new_tokens=24,
                             parse=r'\A\s*(?:ANSWER\s*[:：]\s*)?('+'|'.join(map(re.escape, choices))+r')\s*[.]?\s*\Z')
    answers['binary']['record_yesno_logits'] = True
    contrasts = [dict(within=t,axis='view',reference=ref,levels=levels)
                 for t,ref,levels in [('L7','B0',['M_mid','B3']),('L7','M_mid',['B3']),
                                      ('L5','gap0',['M_mid','gap24']),('L5','M_mid',['gap24','B0'])]]
    return dict(version=3,protocol=NAME,run_id=NAME if legacy else PHYSICAL_RUN,dataset=parent['dataset'],models=parent['models'],
                sampling=dict(fps=30,early=EARLY,middle_count=8,late=['reset','reset+20','cut-5:cut'],
                              gray_slots=dict(B0=[],M_mid=[16,24],B3=[0,24]),gap_counts=[0,8,24]),
                prompts=prompts,answers=answers,
                assistance=dict(inputs=['L5/M_mid','L2_pad/final'],arms=ARMS,
                                distance_m=DIST,pad_ranges_m={k:list(v) for k,v in ZONES.items()},
                                missing='incorrect_without_imputation',decision='exhaustive_greedy_table'),
                statistics=dict(seed=20261226,draws=10000,contrasts=contrasts))


def validate(cfg):
    from . import v5_transfer
    if str(cfg.get('run_id')).startswith(v5_transfer.PREFIX):
        need(cfg == v5_transfer.specification(cfg['pool']), 'V5 transfer protocol changed')
        return cfg
    from . import split81
    if str(cfg.get('run_id')).startswith(split81.PREFIX):
        need(cfg==split81.specification(cfg['run_id'][len(split81.PREFIX):]),'split protocol changed')
        return cfg
    from . import wall_e81
    if str(cfg.get("run_id")).startswith(wall_e81.PREFIX):
        need(cfg==wall_e81.specification(cfg['run_id'][len(wall_e81.PREFIX):]),'E81 protocol changed')
        return cfg
    from . import window_distance as wd
    if str(cfg.get("run_id")).startswith(wd.PREFIX):
        need(cfg == wd.specification(cfg["run_id"][len(wd.PREFIX):]), "window protocol changed")
        return cfg
    need(cfg == specification(legacy=cfg.get('run_id') == NAME), 'layer protocol differs from frozen v6 specification')
    return cfg


def dot(x, y=128, wall=False):
    frame = np.full((256,256,3),255,np.uint8)
    if wall:
        frame[:,224:232] = 100
    cv2.circle(frame,(int(x),y),8,(0,0,0),-1)
    return frame


def controls(i, add, media):
    # Coordinates depend on scene index only, never on the physical outcome.
    a,b = 32+i, 222-i
    for v,x,y,g in [('AB',a,b,'RIGHT'),('BA',b,a,'LEFT'),('same',a,a,'SAME'),
                    ('mirror',255-a,255-b,'LEFT'),('mirror_BA',255-b,255-a,'RIGHT'),('same_mirror',255-a,255-a,'SAME'),
                    ('gray',a,b,'HIDDEN')]:
        im = [np.full((256,256,3),127,np.uint8) if v=='gray' else dot(j,80+i) for j in (x,y)]
        add('L0',v,'dot',g,[media(f[None],[0],'image') for f in im],None)
    end = 25+i
    movies = [media(np.stack([dot(x,80+i,True) for x in np.rint(np.linspace(start,end,12))]),
                    list(range(12))) for start in (205,126)]
    need(np.array_equal(movies[0]['indices'],movies[1]['indices']),'speed timing mismatch')
    add('L4_speed','AB','faster','A',movies,None)
    add('L4_speed','BA','faster','B',movies[::-1],None)


def compile_layers(cfg,root):
    validate(cfg)
    from . import v5_transfer
    if cfg['run_id'].startswith(v5_transfer.PREFIX):
        return v5_transfer.compile_transfer(cfg,root)
    from . import split81
    if cfg['run_id'].startswith(split81.PREFIX):
        return split81.compile_split(cfg,root)
    from . import wall_e81
    if cfg['run_id'].startswith(wall_e81.PREFIX):
        return wall_e81.compile_e81(cfg,root)
    from . import window_distance as wd
    if cfg["run_id"].startswith(wd.PREFIX):
        return wd.compile_distance(cfg, root)
    ds = cfg['dataset']
    path = root/ds['cohort']
    need(file_sha(path)==ds['sha256'],'cohort mismatch')
    pairs = read(path)['pairs']
    need(len(pairs)==len({p['pair_id'] for p in pairs})==45,'expected Wall45')
    cases,images,audit,links = [],{},{},[]
    def media(rgb,ix,kind='video'):
        return media_item(images,np.ascontiguousarray(rgb),kind,ix,30,'native')
    def add(task,view,spec,gold,items,copy,order='AB',prompt=None):
        cond = dict(model=MODEL,task=task,view=view,template=task,answer=spec)
        labels = ['A: ',' B: '] if len(items)==2 else ['']*len(items)
        ans = cfg['answers'][spec]
        need(gold is None or gold in ans['maps_to'],'unknown target')
        case = record(cond,pid,copy,view if view in ('AB','BA') else order,'gt',gold,
                      prompt or cfg['prompts'][task],items,labels,ans,'\n')
        cases.append(case)
        return case['id']
    for i,pair in enumerate(pairs):
        pid = pair['pair_id']
        controls(i,add,media)
        records = audit[pid] = []
        for j,c in enumerate(pair['clips']):
            s = data.native((root/ds['root']).resolve(),c)
            t = c['impact']
            r,k = s['anchors']['reset'],s['anchors']['cutoff']
            need(t in (14,15,16) and k-r==39 and r>105,'unexpected anchors')
            ix = EARLY+np.rint(np.linspace(82,r-1,8)).astype(int).tolist()+[r,r+20,*range(k-5,k+1)]
            need(sorted(set(ix))==ix and ix[-8:]==c['schedules']['cross_v5']['indices'][-8:],'schedule mismatch')
            s['receipt'] = dict(c,schedules={'v6':dict(indices=ix)})
            rgb,_ = data.scheduled(s,'v6',dict(crop=None,size=[256,256]),'bicubic')
            target,w = s['target'],s['wall']
            z = list(s['static']['object_ids']).index(s['static']['zone_id'])
            def center(n):
                return s['frames'][f'{n:04d}']['objects']['center'][:,0].astype(float)
            def distance(n):
                return abs(float(center(n)[target]-center(n)[w]))
            def visible(n,obj):
                return sum(data.area(o) for o in s['masks'][f'{n:04d}'] if o['idx']==obj)
            d = distance(81)
            zone = abs(float(center(k)[z]-center(k)[w]))
            half = float(s['static']['scale'][z,0])/2
            pad = 'NEAR' if zone<1.7 else 'FAR'
            need(np.allclose([zone-half,zone+half],ZONES[pad],atol=1e-4),'unexpected pad bounds')
            need(all(abs(float(s['frames'][f'{n:04d}']['objects']['top'][w,1])-2.5)<.001
                     for n in (81,k)), 'unexpected wall height')
            need(visible(81,target)>=20 and visible(k,z)>=20 and visible(81,w)>=20,'unreadable geometry')
            contact = bool(data.measure(s,dict(measure='contact'),k))
            early = f'{d:.1f}'
            records.append(dict(source=c['video'],indices=ix,impact=t,distance_m=d,pad=pad,
                                pad_m=[zone-half,zone+half],contact=contact,area81=visible(81,target)))
            views = {'B0':media(rgb,ix)}
            for v,start in [('M_mid',16),('B3',0)]:
                arr = rgb.copy()
                arr[start:24] = 127
                views[v] = media(arr,ix)
            for v,m in views.items():
                add('L1',v,'mask',dict(B0='NONE',M_mid='MIDDLE',B3='PREFIX')[v],[m],j)
                add('L7',v,'binary',contact,[m],j)
            add('L2_object','static','distance',early,[media(rgb[15:16],[81],'image')],j)
            p_id = add('L2_pad','final','pad',pad,[media(rgb[-1:],[k],'image')],j)
            add('L4','early','distance',early,[media(rgb[:16],EARLY)],j)
            for n in (0,24):
                indices = EARLY+np.rint(np.linspace(82,r-1,n)).astype(int).tolist()+ix[-8:]
                arr = np.concatenate([rgb[:16],np.full((n,256,256,3),127,np.uint8),rgb[-8:]])
                views[f'gap{n}'] = media(arr,indices)
            for v,m in views.items():
                key = add('L5',v,'recall','OCCLUDED' if v=='B3' else early,[m],j)
                if v=='M_mid':
                    e_id = key
            links.append(dict(pair_id=pid,copy=j,early_id=e_id,pad_id=p_id,early=early,pad=pad,contact=contact))
            # Direction depends on the physical wall gap, not camera left/right.
            pre = list(range(t-12,t))
            turn = list(range(t-6,t))+[t,t+4,t+10,t+20,t+36,81]
            post = np.rint(np.linspace(t,81,12)).astype(int).tolist()
            frames = data.decode(s['path'],set(pre+turn+post),30)
            need(distance(pre[0])-distance(pre[-1])>.3 and distance(t-6)-distance(t)>.1
                 and d-distance(t)>.1,'ambiguous wall motion')
            for v,seq,gold in [('pre',pre,'APPROACH'),('reverse',pre[::-1],'AWAY'),('post',post,'AWAY'),('turn',turn,'TURN')]:
                need(all(visible(n,target)>=20 for n in (seq[0],seq[-1],t)), 'motion endpoints invisible')
                a = np.stack([frames[n] for n in seq])
                records[-1][v] = seq
                for name,arr in [(v,a),(v+'_mirror',a[:,:,::-1])]:
                    add('L3',name,'motion',gold,[media(arr,list(range(12)))],j)
        need(len(records)==2 and records[0]['contact']!=records[1]['contact']
             and records[0]['pad']==records[1]['pad'],'invalid matched pair')
    table = {}
    # Only 82 distinct prompts. With deterministic decoding each possible reading
    # combination can be evaluated once. No scene id or expected contact in this pass.
    pid = 'decision_table'
    for a in DIST:
        for p,(lo,hi) in ZONES.items():
            prompt = cfg['prompts']['L6'].format(distance=a,lo=lo,hi=hi)
            table[a+'/'+p] = add('L6','decision','binary',None,[],a+'/'+p,prompt=prompt)
    need(len(cases)==len({c['id'] for c in cases}),'duplicate trial')
    return dict(format=3,config_sha256=digest(cfg),eligible_pairs=45,planned=len(cases),
                excluded=[],audit=audit,cases=cases,links=links,table=table),images


if __name__=='__main__':
    (HOME/'configs'/f'{PHYSICAL_RUN}.yaml').write_text(yaml.safe_dump(specification(),sort_keys=False,width=110))


def reference(links, audit=None):
    """Diagnostic bounds on continuous and rounded simulator readings."""
    groups = defaultdict(Counter)
    baseline = 0
    for r in links:
        groups[r['early'],r['pad']][r['contact']] += 1
        baseline += ((float(r['early']) >= 1.7) == (r['pad']=='FAR')) == r['contact']
    out = dict(total=len(links),occupied_cells=len(groups),
               mixed_cells=sum(len(c)>1 for c in groups.values()),
               empirical_lookup_upper_correct=sum(max(c.values()) for c in groups.values()),
               midpoint_rule_correct=baseline,
               layout_by_band=dict(Counter(r['pad']+'/'+('long' if float(r['early'])>=1.7 else 'short')
                                           for r in links)))
    if audit:
        rows = [(pid, rec['distance_m'], rec['pad'], rec['pad_m'], rec['contact'])
                for pid, recs in sorted(audit.items()) for rec in recs]
        ds = sorted({d for _, d, _, _, _ in rows})
        mids = [0.5*(a+b) for a, b in zip(ds, ds[1:])]
        best_acc, best_th = max(
            (sum(((d >= th) == (pad == 'FAR')) == ct for _, d, pad, _, ct in rows), th)
            for th in mids
        )
        near_ok = max(sum((d < th) == ct for _, d, pad, _, ct in rows if pad == 'NEAR') for th in mids)
        far_ok = max(sum((d >= th) == ct for _, d, pad, _, ct in rows if pad == 'FAR') for th in mids)
        in_pad = sum((lo <= d <= hi) == ct for _, d, _, (lo, hi), ct in rows)
        by_pair = defaultdict(list)
        for pid, d, pad, _, ct in rows:
            by_pair[pid].append((d, pad, ct))
        pair_rank = sum(
            ((a[0] > b[0]) if a[1] == 'FAR' else (a[0] < b[0]))
            for rs in by_pair.values()
            for a in rs if a[2]
            for b in rs if not b[2]
        )
        out['continuous'] = dict(
            pair_rank_correct=pair_rank,
            pair_rank_total=len(by_pair),
            best_single_threshold_m=float(best_th),
            best_single_threshold_correct=int(best_acc),
            per_pad_threshold_correct=int(near_ok + far_ok),
            pad_interval_match_correct=int(in_pad),
        )
    return out


def assist(plan,answers,stat):
    """Route only the two requested readings. Invalid upstream readings never use fallback truth."""
    trials = []
    hits = {a:defaultdict(list) for a in ARMS}
    for link in plan['links']:
        early = answers[link['early_id']]
        pad = answers[link['pad_id']]
        record = dict(pair_id=link['pair_id'],copy=link['copy'],contact=link['contact'],arms={})
        for arm,(a,b) in ARMS.items():
            e = link['early'] if a=='sim' else early
            z = link['pad'] if b=='sim' else pad
            key = plan['table'].get(f'{e}/{z}')
            answer = answers[key] if key is not None else None
            ok = answer==('YES' if link['contact'] else 'NO')
            record['arms'][arm] = dict(early=e,pad=z,decision_id=key,answer=answer,correct=ok)
            hits[arm][link['pair_id']].append(int(ok))
        trials.append(record)
    arms,acc = {},{}
    for arm,groups in hits.items():
        vals = [v for _,v in sorted(groups.items())]
        need(all(len(v)==2 for v in vals),'missing assistance copy')
        acc[arm] = np.mean(vals,axis=1)
        parts = [x['arms'][arm] for x in trials]
        arms[arm] = dict(accuracy=stat(acc[arm]),correct=sum(map(sum,vals)),
                         both=sum(all(v) for v in vals),covered=sum(x['answer'] is not None for x in parts),
                         missing_inputs=sum(x['decision_id'] is None for x in parts),
                         yes=sum(x['answer']=='YES' for x in parts))
    effects = {x+'-'+y:stat(acc[x]-acc[y]) for x,y in [('B','A'),('C','A'),('D','A'),('D','B'),('D','C')]}
    effects['D-B-C+A'] = stat(acc['D']-acc['B']-acc['C']+acc['A'])
    return dict(arms=arms,contrasts=effects,reference=reference(plan['links'],plan.get('audit')),trials=trials)


def layer_metrics(plan,rows,stat):
    if plan.get("window_distance"):
        from .window_distance import metrics
        return metrics(plan,rows,stat)
    answers = {r['id']:r['answer'] for r in rows}
    by_id = {r['id']:r for r in rows}
    lookup = {(x['pair_id'],x['copy']):x for x in plan['links']}
    errors = defaultdict(list)
    within20_by_pair = defaultdict(lambda: defaultdict(list))
    for c in plan['cases']:
        t,v = c['condition']['task'],c['condition']['view']
        r = by_id[c['id']]
        if t not in ('L2_object','L4','L5') or v=='B3':
            continue
        actual = plan['audit'][c['pair_id']][c['copy']]['distance_m']
        need(c['truth']==lookup[c['pair_id'],c['copy']]['early'],'distance target mismatch')
        err = abs(float(r['answer'])-actual) if r['answer'] in DIST else None
        key = t+'/'+v
        errors[key].append(err)
        within20_by_pair[key][c['pair_id']].append(int(err is not None and err <= .2))
    precision = {}
    within20_vec = {}
    for key,seq in errors.items():
        valid = [x for x in seq if x is not None]
        vec = [float(np.mean(vs)) for _, vs in sorted(within20_by_pair[key].items())]
        within20_vec[key] = np.array(vec, dtype=float)
        precision[key] = dict(parsed_numeric=len(valid),mae_m=float(np.mean(valid)) if valid else None,
                              within_20cm_all=sum(x<=.2 for x in valid)/len(seq),
                              within_20cm_ci=stat(vec))
    dist_contrasts = {}
    for a,b in [('L4/early','L2_object/static'),('L5/gap0','L4/early'),
                ('L5/M_mid','L5/gap0'),('L5/gap24','L5/gap0'),
                ('L5/gap24','L5/M_mid'),('L5/B0','L5/M_mid')]:
        if a in within20_vec and b in within20_vec:
            dist_contrasts[f'{a}-{b}'] = stat(within20_vec[a]-within20_vec[b])
    motion = defaultdict(list)
    motion_by_view = defaultdict(list)
    for c in plan['cases']:
        if c['condition']['task']=='L3':
            hit = answers[c['id']]==c['truth']
            motion[c['condition']['view'].split('_')[0]].append(hit)
            motion_by_view[c['condition']['view']].append(hit)
    return dict(distance=precision,distance_within_20cm_contrasts=dist_contrasts,
                assistance=assist(plan,answers,stat),
                real_motion_macro=float(np.mean([np.mean(motion[v]) for v in ('pre','post','turn')])),
                reverse_motion_accuracy=float(np.mean(motion['reverse'])),
                motion_by_view={k:float(np.mean(v)) for k,v in sorted(motion_by_view.items())})
