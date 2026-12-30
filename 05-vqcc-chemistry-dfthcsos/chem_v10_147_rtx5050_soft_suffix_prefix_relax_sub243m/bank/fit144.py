# SPDX-License-Identifier: Apache-2.0
from bank98 import *
from weights94 import exact_refit
from one96 import fresh
import engine144 as eng
import jointfit96,relax98,regrow98
def measure(raw,q,w,o):
 u=decode(q,raw.e)
 y=y_of(u[76:],w)
 val,_=summary(raw,y,w,o,u[:76])
 if os.getenv('CPU_SEARCH144'):e2=float(np.linalg.norm(y.T@y-raw.M))
 else:
    x=eng.t.as_tensor(y,device='cuda')
    e2=float((x.T@x-eng.t.as_tensor(raw.M,device='cuda')).norm().item())
 gap=val['E_gap']
 return dict(error_1=val.pop('e1_mHa')*.001,error_2=e2,gap_in_domain=bool(3.914898<gap<=2*val['Lambda']),**val)
def save(raw,path,name,q,w,o,records,inputs):
 from receipt92 import exact_pass
 f=path/(name+'.npz');store(raw,q,w,o,f)
 v=measure(raw,q,w,o)
 rec=dict(official=v,passes=exact_pass(v),path=f.relative_to(HERE).as_posix(),shape=list(w.shape),sha256=digest(f),checker='local FP64 search, pending official replay')
 savejson(f.with_suffix('.cpu.json'),rec);records[name]=rec
 info('measured',name,rec['passes'],v)
 return rec
for m in (jointfit96,relax98,regrow98):m.save_result=save
def runarm(raw,inp,path,cfg):
 if not os.getenv('CPU_SEARCH144'):__import__('accel144').install()
 q,w,o=loadq(path/'projected.npz');raw.e=np.load(path/'projected.npz')['tree_edges']
 spec=cfg['chains'];verify_partition(q,spec)
 records={}
 def record(name):return save(raw,path,name,q,w,o,records,inp)
 def top():return min(records.values(),key=select_key)
 ident=cfg['source_run']+'_'+cfg['design']
 if not (path/'coupled0.cpu.json').exists():
    record('initial')
    q=two(raw,q,w,spec,39)
    e2=record('two')['official']['error_2']
    q,w,o=fresh(raw,path,q,w,spec,.10,cfg['seed'])
    savejson(path/'rematch.json',spec)
    record('fresh')
    w,o,st=fit(raw,q,w,o,285 if e2<.0217 else 115,3.8,1.35e-6,.0195)
    rec=record('coupled0')
 else:
    rec=json.loads((path/'coupled0.cpu.json').read_text());records['coupled0']=rec
 q,w,o=loadq(path/'coupled0.npz')
 derive(q,spec)
 eng.stats('coupled '+ident)
 def stage(m,src,tag,n):
    dest=HERE/'extensions'/(ident+tag)/'best.json'
    if not dest.exists():m.run(HERE/src['path'],ident+tag,n)
    eng.stats(ident+tag)
    records[tag]=json.loads(dest.read_text())
    return records[tag]
 if rec['official']['error_2']<.023:
    rec=stage(jointfit96,rec,'_joint',6)
 anchor=rec
 rec=stage(relax98,anchor,'_relax',3 if anchor['official']['error_2']<.0213 else 2)
 if not rec['passes'] or rec['official']['lambda_eff']>47.2:
    rec=stage(regrow98,anchor,'_regrow',3 if rec['official']['error_2']<.0213 else 2)
 best=top()
 if max(best['official']['error_1'],best['official']['error_2'])<=.02150:
    from fit96 import Copies
    z=dict(np.load(HERE/best['path']))
    sc=path/'scale';sc.mkdir(exist_ok=True)
    for f in Copies(raw,z).optimize(sc):
        q,w,o=loadq(f);assert np.array_equal(q,z['angle_words'])
        save(raw,sc,Path(f).stem,q,w,o,records,inp)
 best=top()
 q,w,o=loadq(HERE/best['path']);derive(q,spec)
 savejson(path/'selected_partition.json',spec)
 savejson(path/'done.json',best)
 info('DONE',ident,best)

