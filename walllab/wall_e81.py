"""Matched L7 presentation and response contrasts at source frame 81."""
import cv2
import numpy as np
import yaml
from . import cohort as data
from .core import HOME,digest,file_sha,need,read
from .plan import record,media_item

PREFIX='wall_e81_'
DESIGN={'E1':('grid4','direct'),'E2':('grid4','structured'),'E3':('grid4','rule'),
        'E4':('grid2','structured'),'E5':('video','structured'),'E6':('video','direct')}
VIEWS={'B0':None,'M_mid':16,'B3':0}
INTRO={
 'grid4':'The two 4-by-4 grids show 32 frames in chronological order. Read each grid left to right, top to bottom.',
 'grid2':'The four grids each have 2 rows and 4 columns. They show 32 frames in chronological order. Read each grid left to right, top to bottom.',
 'video':'The video shows 32 frames in chronological order.'}
COMMON=(
 'The scene resets between two trials with the same moving object and the same upright wooden wall. '
 'The first 24 frames belong to the first trial. The last 8 frames show the second trial. '
 'Some frames may be replaced by gray screens. The object approaches the wall with the same horizontal speed in both trials. '
 'The floor pad has moved. In the final frame, the object highlighted in red is already moving toward the wall. '
 'The floor pad is highlighted in yellow. After the video ends, will the object touch this pad in the second trial?')
FIELDS=(
 'Use the first 16 frames to classify the rebound as NEAR (stays close to the wall) or FAR (moves far away from the wall). '
 'Use OCCLUDED only if those 16 frames are all gray. Classify the yellow pad in the final frame as NEAR or FAR relative to the wall.')
RULE='If the rebound is visible, answer YES when the rebound and pad categories match and NO when they differ.'
FORMAT=('Give your best prediction even if the rebound is hidden. Return exactly three lines, choosing one option per line.\n'
        'EARLY_REBOUND: NEAR or FAR or OCCLUDED\nLATE_PAD: NEAR or FAR\nANSWER: YES or NO')
DIRECT='Give your best prediction even if some frames are hidden. Answer only YES or NO.'
STRUCT_RE=(r'\A\s*EARLY_REBOUND[ \t]*[:：][ \t]*(?:NEAR|FAR|OCCLUDED)[ \t]*\r?\n'
           r'[ \t]*LATE_PAD[ \t]*[:：][ \t]*(?:NEAR|FAR)[ \t]*\r?\n'
           r'[ \t]*ANSWER[ \t]*[:：][ \t]*(YES|NO)[.]?\s*\Z')


def specification(model):
    need(model in ('base','adapt'),'unknown model')
    parent=yaml.safe_load((HOME/'configs'/f'wall_window_3_{model}.yaml').read_text())
    prompts={}
    for name,(layout,style) in DESIGN.items():
        tail=[DIRECT] if style=='direct' else [FIELDS]+([RULE] if style=='rule' else [])+[FORMAT]
        prompts[name]='\n'.join([INTRO[layout],COMMON,*tail])
    spec=dict(scoring='generate',tokens=['YES','NO'],maps_to=[True,False],greedy=True,batch=12,max_new_tokens=64)
    return dict(version=3,protocol='wall_layers_v6',run_id=PREFIX+model,dataset=parent['dataset'],
                models=parent['models'],sampling=parent['sampling']['M_mid_81'],hide_from=VIEWS,
                assistance=dict(arms={k:list(v) for k,v in DESIGN.items()}),prompts=prompts,
                answers=dict(direct=dict(spec,parse=r'\A\s*(YES|NO)[.]?\s*\Z'),
                             structured=dict(spec,parse=STRUCT_RE)),
                statistics=dict(seed=20261226,draws=20000,contrasts=[]))


def grids(rgb,ix,hide):
    tiles=rgb.copy()
    for i,t in enumerate(tiles):
        label=f's{i:02d} GRAY' if hide is not None and hide<=i<24 else f's{i:02d} f={ix[i]:03d}'
        cv2.rectangle(t,(2,2),(132,22),(20,20,20),-1)
        cv2.putText(t,label,(6,17),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1,cv2.LINE_AA)
    return np.ascontiguousarray(tiles.reshape(2,4,4,256,256,3).transpose(0,1,3,2,4,5)).reshape(2,1024,1024,3)


def compile_e81(cfg,root):
    from .layers import EARLY,MODEL,ZONES
    ds=cfg['dataset']
    need(file_sha(root/ds['cohort'])==ds['sha256'],'cohort changed')
    cases,images,audit=[],{},{}
    for p in read(root/ds['cohort'])['pairs']:
        pid=p['pair_id']
        entries=audit[pid]=[]
        for j,c in enumerate(p['clips']):
            s=data.native((root/ds['root']).resolve(),c)
            rgb,m=data.scheduled(s,cfg['sampling']['schedule'],dict(crop=None,size=[256,256]),'bicubic')
            ix=m['indices']
            r,k=s['anchors']['reset'],s['anchors']['cutoff']
            need(ix==EARLY+np.rint(np.linspace(131,r-1,8)).astype(int).tolist()+[r,r+20,*range(k-5,k+1)],'wrong timing')
            i,w=s['target'],s['wall']
            z=list(s['static']['object_ids']).index(s['static']['zone_id'])
            def offset(t,obj):
                x=s['frames'][f'{t:04d}']['objects']['center'][:,0].astype(float)
                return float(x[obj]-x[w])
            zone=abs(offset(k,z))
            half=float(s['static']['scale'][z,0])/2
            pad='NEAR' if zone<1.7 else 'FAR'
            need(np.allclose([zone-half,zone+half],ZONES[pad],atol=1e-4),'pad changed')
            def vx(t):
                return float(s['frames'][f'{t:04d}']['objects']['velocities'][i,0])
            need(abs(offset(k,i))<abs(offset(k-1,i)) and offset(k,i)*vx(k)<0 and
                 np.isclose(abs(vx(k)),abs(vx(c['impact']-2)),atol=.01),'approach speed mismatch')
            gold=bool(data.measure(s,dict(measure='contact'),k))
            entries.append(dict(contact=gold,pad=pad,distance81=abs(offset(81,i)),indices=ix,
                                source=c['video'],vx_first=vx(c['impact']-2),vx_last=vx(k)))
            for view,hide in VIEWS.items():
                arr=rgb.copy()
                if hide is not None:arr[hide:24]=127
                grid=grids(arr,ix,hide)
                media={'video':[media_item(images,arr,'video',ix,30,'native')]}
                for layout,parts in [('grid4',grid),('grid2',grid.reshape(4,512,1024,3))]:
                    media[layout]=[media_item(images,x[None],'image',[0],30,'native') for x in parts]
                for task,(layout,style) in DESIGN.items():
                    spec='direct' if style=='direct' else 'structured'
                    cond=dict(model=MODEL,task=task,view=view,template=task,answer=spec)
                    items=media[layout]
                    cases.append(record(cond,pid,j,'AB','gt',gold,cfg['prompts'][task],items,
                                        ['']*len(items),cfg['answers'][spec],'\n'))
        need(len(entries)==2 and entries[0]['contact']!=entries[1]['contact'] and entries[0]['pad']==entries[1]['pad'],'pair mismatch')
    need(len(audit)==45 and len(cases)==len({c['id'] for c in cases})==1620,'incomplete design')
    return dict(format=3,config_sha256=digest(cfg),eligible_pairs=45,planned=len(cases),
                excluded=[],audit=audit,cases=cases,e81=True),images
