"""Fixed 81-frame rule, two independent turns and transfer to readout."""
from pathlib import Path
import itertools
import numpy as np
from . import cohort as data, wall_e81 as e
from .core import HOME,read,file_sha,digest,need
from .plan import record,media_item
from .layers import MODEL,EARLY

PREFIX='wall_split81_'
PAIRS=list(itertools.product(['NEAR','FAR','OCCLUDED'],['NEAR','FAR']))
ROOT=HOME.parent/'outputs'
# Config validation is offline. samples() checks these pins against actual files.
SOURCE_HASHES = {
    'wall_rules_v7/candidate.json': '105a18a680266338cff95e25db99835e72016c7d7ab0b06bf1ac79199423f738',
    'wall_rules_v7/independence.json': 'ca9b4d12f08b39e545afb3fac096d6e3c74e5e5f676f8da2f4f2e20343e8d214',
    'training_v4/manifest_v4.json': 'fad7395f8d2cae4f0eea87279e318968d48d762d1afd94300207b8ffb865d870',
}
SOURCES = list(SOURCE_HASHES)
TWO='Return exactly two lines, choosing one option per line.\nEARLY_REBOUND: NEAR or FAR or OCCLUDED\nLATE_PAD: NEAR or FAR'
STAGE2=('The same object approaches the same upright wall at the same horizontal speed in two trials. '
        'The floor pad has moved. The first field describes the first rebound relative to the wall '
        '(OCCLUDED means unobservable). The second describes the new pad position relative to the wall.\n'
        'EARLY_REBOUND: {early}\nLATE_PAD: {pad}\n'
        'Will the object touch the pad after rebounding in the second trial?')

def specification(key):
    pool,model=key.split('_')
    need(pool in ('wall','transfer'),'unknown cohort')
    cfg=e.specification(model)
    cfg['run_id']=PREFIX+key
    cfg['pool']=pool
    if pool=='transfer':
        cfg['dataset']=dict(sources=SOURCE_HASHES.copy(),expected_pairs=96)
    prm=cfg['prompts']
    desc=e.COMMON.split(' After the video ends,')[0]
    cfg['prompts']=dict(E5R='\n'.join([e.INTRO['video'],e.COMMON,e.FIELDS,e.RULE,e.FORMAT]),
                        Read='\n'.join([e.INTRO['video'],desc,e.FIELDS,TWO]),
                        Decide=STAGE2+'\n'+e.DIRECT,DecideR=STAGE2+'\n'+e.RULE+'\n'+e.DIRECT)
    if pool=='transfer':
        cfg['prompts'].update(E5=prm['E5'],E6=prm['E6'])
    cfg['assistance']=dict(arms=['Decide','DecideR'],inputs=['Read'],fields=PAIRS.copy())
    cfg['assistance']['fields']=[list(x) for x in PAIRS]
    cfg['answers']['read']=dict(cfg['answers']['direct'],tokens=['NEAR','FAR'],maps_to=['NEAR','FAR'],
        parse=r'\A\s*EARLY_REBOUND[ \t]*[:：][ \t]*(?:NEAR|FAR|OCCLUDED)[ \t]*\r?\n[ \t]*LATE_PAD[ \t]*[:：][ \t]*(NEAR|FAR)[.]?\s*\Z')
    cfg['answers']['text']=dict(cfg['answers']['direct'],batch=1)
    return cfg


def samples(cfg,root):
    ds=cfg['dataset']
    if cfg['pool']=='wall':
        need(file_sha(root/ds['cohort'])==ds['sha256'],'cohort changed')
        for p in read(root/ds['cohort'])['pairs']:
            for j,c in enumerate(p['clips']):
                s=data.native((root/ds['root']).resolve(),c)
                rgb,m=data.scheduled(s,'M_mid_81',dict(crop=None,size=[256,256]),'bicubic')
                yield p['pair_id'],j,s,rgb,m['indices'],None
    else:
        from .dataset import _apply_cue_highlight
        need(all(file_sha(ROOT/s)==h for s,h in ds['sources'].items()),'readout metadata changed')
        need(not read(ROOT/SOURCES[1])['overlap'],'readout overlap')
        trials={r['trial_id']:r for r in read(ROOT/SOURCES[2])['trials'] if r['pool']=='readout'}
        for a in read(ROOT/SOURCES[0]):
            r=trials[a['trial']]
            p=Path(r['video_abs'])
            s=data.native(p.parent,dict(video=p.name,impact=a['impact']))
            k=s['anchors']['cutoff'];u=s['anchors']['reset']
            ix=EARLY+np.rint(np.linspace(131,u-1,8)).astype(int).tolist()+[u,u+20,*range(k-5,k+1)]
            dec=data.decode(p,ix,30)
            dec[k]=_apply_cue_highlight(dec[k],dict(mask_json_abs=r['mask_json_abs'],frame=k,target_idx=s['target'],zone_idx=r['zone_idx']))
            rgb=np.stack([dec[t] for t in ix])
            check=rgb.copy();check[16:24]=127
            need(data.pixels(check)==a['sha'],'readout visible frames changed')
            yield a['trial'],0,s,rgb,ix,a


def compile_split(cfg,root):
    from .layers import ZONES
    cases,images,audit=[],{},{}
    def add(task,view,ans,items,pid,j,gold,**fields):
        cond=dict(model=MODEL,task=task,template=task,view=view,answer=ans)
        prompt=cfg['prompts'][task].format(**fields)
        cases.append(record(cond,pid,j,'AB','gt',gold,prompt,items,['']*len(items),cfg['answers'][ans],'\n'))
    for pid,j,s,rgb,ix,prior in samples(cfg,root):
        k=s['anchors']['cutoff'];u=s['anchors']['reset']
        need(ix==sorted(set(ix)) and ix[:16]==EARLY and ix[24:]==[u,u+20,*range(k-5,k+1)] and k==u+39,'schedule')
        i=s['target'];w=s['wall'];z=list(s['static']['object_ids']).index(s['static']['zone_id'])
        def obj(t):return s['frames'][f'{t:04d}']['objects']
        def x(t,index):return float(obj(t)['center'][index,0])-float(obj(t)['center'][w,0])
        def vx(t):return float(obj(t)['velocities'][i,0])
        need(abs(x(k,i))<abs(x(k-1,i)) and x(k,i)*vx(k)<0 and
             np.isclose(abs(vx(k)),abs(vx(s['anchors']['first_wall_collision']-2)),atol=.01),'motion mismatch')
        pad='NEAR' if abs(x(k,z))<1.7 else 'FAR'
        half=float(s['static']['scale'][z,0])/2
        need(np.allclose([abs(x(k,z))-half,abs(x(k,z))+half],ZONES[pad],atol=1e-4),'pad mismatch')
        need(not any(f['labels']['target_contacting_zone'] for t,f in s['frames'].items() if int(t)<=k),'pre-cut contact')
        gold=bool(data.measure(s,dict(measure='contact'),k))
        if prior:need((gold,pad)==(prior['contact'],prior['pad']),'label mismatch')
        records=audit.setdefault(pid,[])
        need(len(records)==j,'bad order')
        records.append(dict(contact=gold,pad=pad,indices=ix,distance81=abs(x(81,i)),mesh=prior['mesh'] if prior else None))
        for v,start in e.VIEWS.items():
            arr=rgb.copy()
            if start is not None:arr[start:24]=127
            obs=[media_item(images,arr,'video',ix,30,'native')]
            add('E5R',v,'structured',obs,pid,j,gold)
            add('Read',v,'read',obs,pid,j,pad)
            if prior:
                add('E5',v,'structured',obs,pid,j,gold)
                add('E6',v,'direct',obs,pid,j,gold)
    for task in ('Decide','DecideR'):
        for a,b in PAIRS:
            add(task,'text','text',[],'decision_table',a+'/'+b,None,early=a,pad=b)
    n=cfg['dataset']['expected_pairs']
    need(len(audit)==n and len(cases)==len({c['id'] for c in cases})==n*12+12,'incomplete design')
    return dict(format=3,config_sha256=digest(cfg),eligible_pairs=n,planned=len(cases),
                excluded=[],audit=audit,cases=cases,e81=True),images
