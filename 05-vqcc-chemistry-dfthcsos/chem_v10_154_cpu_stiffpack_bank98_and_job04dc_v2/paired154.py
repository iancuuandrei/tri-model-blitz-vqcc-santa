# SPDX-License-Identifier: Apache-2.0
from local154 import *
import inspect
m,engine=init()
np=m.np
arm=sys.argv[1]
c=37 if arm in ('H4full_L13','H6_5xL12') else 35
p=source(c)
folder=here/'paired'/arm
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
log('project')
from_first=here/'strike'/arm
prev=m.json_at(from_first/'record.json')
assert prev['source_hash']==m.sha(p)
details=prev['stages']['projected']['detail']
spec=prev['spec']
meta['paired_from']=prev['stages']['projected']['sha256']
assert m.sha(from_first/'projected.npz')==meta['paired_from']
perm=np.array(details['edge_order'])
order=np.array(details['row_order'])
_,grad=b.call('gradient',state,0.)
q,e,w,hi=state
q,e=q[:,perm],e[perm]
base,d,_=m.frame(q[order],e,m.offsets(len(q)))
g,h=grad['g'][order][:,perm]*d,grad['h'][order][:,perm]
z,t,w,hi=m.load_state(from_first/'projected.npz')
assert np.array_equal(e,t)
for ch in spec:
 sl=m.zone(ch)
 if ch['L'] not in (13,14):continue
 z[:,sl]=m.refine_pairs(z[:,sl],base[:,sl],g[:,sl],h[:,sl],ch)
state=z,e,w,hi
meta['spec']=spec
save('projected',details)
state,detail=m.regrow98(state,b,spec,0.,12,False)
save('regrow98',detail)
state=m.rematch(state,spec,b,engine,False)
save('rematch')
state,detail=fit(180,4e-7,.01968)
save('coupled',detail)
for j in range(2):
 state=restore(best())
 v=meta['stages'][best()]['metrics']
 if v['passes'] or (j and v['e2_mHa']>24):break
 alpha=.11 if v['e1_mHa']>21.5 else .045 if v['e1_mHa']>19.65 else .016
 state,detail=m.regrow98(state,b,spec,alpha,7,False)
 state=m.improve_one(state,spec,engine,9)
 save('joint'+str(j),detail)
 state,detail=fit(160,2e-7,.01988)
 save('fit'+str(j),detail)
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


