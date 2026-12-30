# SPDX-License-Identifier: Apache-2.0
from local154 import *
import inspect
m,engine=init()
np=m.np
arm=sys.argv[1]
c=37 if arm in ('H4full_L13','H6_5xL12') else 35
p=source(c)
folder=here/'extra'/arm
folder.mkdir(parents=True,exist_ok=True)
os.environ['TITAN_OUTPUT']=str(folder)
state=m.load_state(p)
spec=m.arm_specs()[arm]
a=m.SimpleNamespace(smoke=False,engine=engine)
def functions():
 return {name:m.hashlib.sha256(inspect.getsource(getattr(m,name)).encode()).hexdigest() for name in
 ('matching','schedule','soften_order','regrow98','bank98','polish147','repair','project','rematch','proposal')}
meta=dict(arm=arm,source=str(p),source_hash=m.sha(p),shape=state[2].shape,dlls=m.dlls,functions=functions(),stages={})
def log(label,*args):print('%.1fs'%(time.monotonic()-start),peak(),label,*args,flush=True)
log('loading',arm)
b=m.Backend(a,folder)
meta['inputs']=b.inputs
assert b.inputs['FCIDUMP']=='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd'
def save(label,detail=None):
 q,e,w,hi=state
 layout=m.audit(q,spec)
 path=folder/(label+'.npz')
 np.savez(path,**m.payload(*state))
 st=m.load_state(path)
 assert all(np.array_equal(x,y) for x,y in zip(state,st))
 v=m.raw_check(b.service.raw,*st,False)
 est=m.estimate(w.shape,v['lambda_eff'],spec) if v['lambda_eff'] is not None else None
 if v['passes']:assert m.raw_check(b.service.raw,*st,True)['passes']
 rec=dict(layout=layout,metrics=v,projection=est,sha256=m.sha(path),detail=detail,peak=peak())
 meta['stages'][label]=rec
 m.write_json(folder/'record.json',meta)
 log(label,v)
def fit(n,eta,cut):
 r,arr=b.call('fit',state,n,12.,eta,cut)
 return (*state[:2],arr['w'],arr['hi']),r
def restore(label):return m.load_state(folder/(label+'.npz'))
def best():return min(meta['stages'],key=lambda x:m.key(meta['stages'][x]))
parent=here/'strike'/arm
prev=m.json_at(parent/'record.json')
spec=prev['spec']
meta['spec']=spec
orig=parent/(prev['best']+'.npz')
assert prev['source_hash']==m.sha(p) and prev['stages'][prev['best']]['sha256']==m.sha(orig)
state=m.load_state(orig)
save('start',dict(parent=str(orig),sha256=m.sha(orig)))
for j,(alpha,eta) in enumerate(((.0012,6.e-8),(.004,3.e-8),(.00035,1.e-8),(.003,1e-8))):
 state=restore(best())
 state,detail=m.regrow98(state,b,spec,alpha,10,False)
 state=m.improve_one(state,spec,engine,12)
 save('joint'+str(j),detail)
 state,detail=fit(240,eta,.01985)
 save('fit'+str(j),detail)
 if meta['stages'][best()]['metrics']['passes']:break
state=restore(best())
q,e,w,hi=state
orig=q.copy()
wa,o=m.polish147(w,hi-w.sum(1),100)
ha=wa.sum(1)+o
gram=lambda w,h:(lambda x:x@x.swapaxes(1,2))(np.concatenate([w,h[:,None]],1))
err=float(abs(gram(wa,ha)-gram(w,hi)).max())
assert err<1e-11
state=q,e,wa,ha
save('basis147',dict(max_gram_delta=err))
for j,eta in enumerate((5.e-6,2.e-6,9.e-7,3.e-7,1.e-7)):
 state,detail=fit(135,eta,.019955)
 assert np.array_equal(state[0],orig)
 save('fixed147_'+str(j),detail)
 if j>=1 and meta['stages'][best()]['metrics']['e2_mHa']>21:break
meta.update(best=best(),complete=True,peak_rss_bytes=peak())
m.write_json(folder/'record.json',meta)
b.close()
log('DONE',best())


