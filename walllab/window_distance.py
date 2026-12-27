"""Wall45 distance measurements at three fixed horizons and external rule readout."""
import re
import numpy as np
import yaml
from . import cohort as data
from .core import HOME, digest, file_sha, need, read
from .plan import record, media_item

PREFIX = 'wall_distance_3_'
WINDOWS = (81,110,130)
DISTANCES = [f'{k/10:.1f}' for k in range(51)]


def specification(model):
    from .layers import specification as layers, ARMS
    need(model in ('base','adapt'), 'invalid distance model')
    cfg = layers()
    source = yaml.safe_load((HOME/'configs'/f'wall_window_3_{model}.yaml').read_text())
    cfg.update(run_id=PREFIX+model, dataset=source['dataset'], models=source['models'],
               sampling=source['sampling'], assistance=dict(arms=ARMS, threshold_m=1.7),
               statistics=dict(seed=20261226, draws=50000, contrasts=[]))
    cfg['prompts'] = {k:cfg['prompts'][k].replace('to 4.0,','to 5.0,') for k in ('L4','L5','L2_pad')}
    answers = cfg['answers']
    cfg['answers'] = {k:answers[k] for k in ('distance','recall','pad')}
    for k in ('distance','recall'):
        tokens = DISTANCES + (['OCCLUDED'] if k=='recall' else [])
        answers[k].update(tokens=tokens, maps_to=tokens,
                          parse=r'\A\s*(?:ANSWER\s*[:：]\s*)?('+'|'.join(map(re.escape,tokens))+r')\s*[.]?\s*\Z')
    return cfg


def compile_distance(cfg, root):
    from .layers import MODEL, ZONES, EARLY
    ds=cfg['dataset']
    path=root/ds['cohort']
    need(file_sha(path)==ds['sha256'], 'window cohort changed')
    cases,images,audit=[],{},{}
    def add(task, view, spec, truth, arr, indices, kind):
        ans=cfg['answers'][spec]
        need(truth in ans['tokens'], 'answer out of range')
        cond=dict(model=MODEL,task=task,view=view,template=task,answer=spec)
        item=media_item(images,np.ascontiguousarray(arr),kind,indices,30,'native')
        cases.append(record(cond,pid,j,'AB','gt',truth,cfg['prompts'][task],[item],[''],ans,'\n'))
    for pair in read(path)['pairs']:
        pid=pair['pair_id']
        entries=audit[pid]=[]
        for j,c in enumerate(pair['clips']):
            s=data.native((root/ds['root']).resolve(),c)
            i,w=s['target'],s['wall']
            k=s['anchors']['cutoff']
            z=list(s['static']['object_ids']).index(s['static']['zone_id'])
            def dist(t,obj):
                x=s['frames'][f'{t:04d}']['objects']['center'][:,0].astype(float)
                return abs(float(x[obj]-x[w]))
            zone=dist(k,z)
            half=float(s['static']['scale'][z,0])/2
            pad='NEAR' if zone<1.7 else 'FAR'
            need(np.allclose([zone-half,zone+half],ZONES[pad],atol=1e-4),'bad pad')
            entry=dict(pad=pad,contact=bool(data.measure(s,dict(measure='contact'),k)),windows={})
            entries.append(entry)
            for n in WINDOWS:
                v=f'M_mid_{n}'
                rgb,meta=data.scheduled(s,v,dict(crop=None,size=[256,256],hide_slots=[16,24]),'bicubic')
                ix=meta['indices']
                need(len(ix)==32 and ix[15]==n and ix[-1]==k and ix[:13]==EARLY[:13]
                     and np.all(rgb[16:24]==127),'invalid window')
                if n==81:
                    ref=rgb
                    tail=ix[16:]
                    add('L2_pad','final','pad',pad,rgb[-1:],[k],'image')
                need(ix[16:]==tail and np.array_equal(rgb[16:],ref[16:]) and
                     np.array_equal(rgb[:13],ref[:13]),'window controls differ')
                actual=dist(n,i)
                area=sum(data.area(m) for m in s['masks'][f'{n:04d}'] if m['idx']==i)
                entry['windows'][str(n)]=dict(distance=actual,area=area)
                add('L4',v,'distance',f'{actual:.1f}',rgb[:16],ix[:16],'video')
                add('L5',v,'recall',f'{actual:.1f}',rgb,ix,'video')
        need(len(entries)==2 and entries[0]['pad']==entries[1]['pad'] and
             entries[0]['contact']!=entries[1]['contact'],'bad pair')
    need(len(audit)==45 and len(cases)==len({c['id'] for c in cases})==630,'bad design')
    return dict(format=3,config_sha256=digest(cfg),eligible_pairs=45,planned=len(cases),
                excluded=[],audit=audit,cases=cases,window_distance=True),images


def rule(distance,pad):
    if distance not in DISTANCES or pad not in ('NEAR','FAR'):
        return None
    return (float(distance)>=1.7)==(pad=='FAR')


def metrics(plan, rows, stat):
    from .layers import ARMS
    answers={r['id']:r['answer'] for r in rows}
    pred={(c['pair_id'],c['copy'],c['condition']['task'],c['condition']['view']):answers[c['id']]
          for c in plan['cases']}
    trials=[]
    for pid,clips in sorted(plan['audit'].items()):
        for j,a in enumerate(clips):
            pad=pred[pid,j,'L2_pad','final']
            for n in WINDOWS:
                obs=a['windows'][str(n)]
                d=obs['distance']
                for task in ('L4','L5'):
                    val=pred[pid,j,task,f'M_mid_{n}']
                    err=abs(float(val)-d) if val in DISTANCES else None
                    row=dict(pair=pid,copy=j,task=task,window=n,d=d,pred=val,pad=a['pad'],
                             pred_pad=pad,contact=a['contact'],area=obs['area'],error=err,
                             within=err is not None and err<=.2,
                             visible_all=all(x['area']>=20 for x in a['windows'].values()))
                    for arm,(x,y) in ARMS.items():
                        answer=rule(val if x=='model' else f'{d:.1f}',pad if y=='model' else a['pad'])
                        row[arm]=answer
                        row[arm+'_ok']=answer==a['contact']
                    trials.append(row)
    results={}
    for task in ('L4','L5'):
        for n in WINDOWS:
            r=[a for a in trials if a['task']==task and a['window']==n]
            results[f'{task}/{n}']={k:stat(np.array([a[k] for a in r],float).reshape(45,2).mean(1))
                                     for k in ['within']+[arm+'_ok' for arm in ARMS]}
    return dict(trials=trials,results=results)
