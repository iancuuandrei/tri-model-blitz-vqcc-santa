# SPDX-License-Identifier: Apache-2.0
import os,sys,json
from pathlib import Path
os.environ['SHAPE144']=shape=sys.argv[1]
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['SEARCH144']=os.environ['CPU_SEARCH144']='1'
import engine144 as eng
from portfolio144 import allarms,specs
from bank98 import *
from fit144 import runarm,save
from weights94 import exact_refit
import soft144,project96
soft144.install()
raw,inp=eng.context()
a=allarms()
a.update(H0=specs([],20,[10,12,14],seed=966),H5=specs([7,8],20,[10,12,14],seed=966),H4eight=specs([2,3,5,6],20,[8,10,12,14],seed=964),
         H9=specs([1,2,4,5,7,8],20,[10,12,14],seed=966),H10=specs([1,2,4,5,7,8,10,11,13,14],20,[],seed=966))
if shape=='15_95_29':
    z=dict(np.load(os.environ.get('BASE149','exports/margin_fit1.npz')))
    q,e=z['angle_words'],z['tree_edges']
    zn,_,sign=frame(q,e,OFF)
    assert np.abs(decode(zn,e)-decode(q,e)*sign[:,None]).max()<1.e-12
    base=HERE/'bases'/('base15_'+digest(os.getenv('BASE149','exports/margin_fit1.npz'))[:8]+'.npz')
    if not base.exists():np.savez(base,**dict(z,angle_words=zn,U=decode(zn[76:],e).reshape(z['U'].shape)))
else:base=HERE/'bases'/shape/'planted.npz'
for code in sys.argv[2:]:
    name=code.split('-')[0]
    cfg=json.loads(json.dumps(a[name]))
    cfg['batches']={int(k):v for k,v in cfg['batches'].items()}
    mode=int(os.getenv("PRICE149","8"))
    cfg.update(source_run=shape,design=code,options='imp'+str(mode)+',quad7',improve=mode,quad=7,rounds=6,tries=1,steps=39)
    path=HERE/'work'/shape/code
    path.mkdir(parents=True,exist_ok=True)
    if (path/'done.json').exists():continue
    info('start',code)
    if 'exact' in code:
        project96.arrangement=lambda *args:np.arange(75)
    if not (path/'config.json').exists():project(raw,path,base,cfg,6,1)
    else:
        cfg=json.loads((path/'config.json').read_text())
        assert digest(base)==cfg['source'] and digest(path/'projected.npz')==cfg['initial']
    raw.e=np.load(path/'projected.npz')['tree_edges']
    if os.getenv('FULL149'):
        runarm(raw,inp,path,cfg)
    elif not (path/'screen.json').exists():
        q,w,o=loadq(path/'projected.npz')
        spec=cfg['chains']
        verify_partition(q,spec)
        records={}
        save(raw,path,'initial',q,w,o,records,inp)
        q=two(raw,q,w,spec,7)
        w=exact_refit(decode(q[76:],raw.e),w,raw.target,4)
        refresh(raw,q,w,o,spec,0.)
        q=two(raw,q,w,spec,4)
        w=exact_refit(decode(q[76:],raw.e),w,raw.target,5)
        w,o=gap_retract(raw,y_of(decode(q[76:],raw.e),w),w,o)
        verify_partition(q,spec)
        rec=save(raw,path,'screen',q,w,o,records,inp)
        savejson(path/'screen.json',rec)
    eng.stats(code)

