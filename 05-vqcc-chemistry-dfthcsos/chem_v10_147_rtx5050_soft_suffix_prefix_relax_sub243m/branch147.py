# SPDX-License-Identifier: Apache-2.0
"""Continue along the closest eigenvalue assignment, screening against the true assignment at every fit."""
from deep147 import *
from snap132 import snap_h2i_manifold
import ctypes as ct
from onebody_residue import evaluate as ev1
native=ct.CDLL(str(ROOT/'local139.dll'))
sys.path.insert(0,str(ROOT/'bank'))
from fixed96 import continuation
from working_set import limit_rss
limit_rss(202)
def go(tag,seed):
    key='branch'+str(seed)+'_'+tag
    src=ROOT/'exports'/(tag+'.npz'); z=dict(np.load(src));q=z['angle_words'];e=z['tree_edges'];w=z['W'];o=z['H2_I']-w.sum(1)
    raw=re.rawmodel(e);old=q.copy()
    parent=json.loads((ROOT/'receipts'/(tag+'.wave.json')).read_text())
    assert sha(src)==parent['sha256']
    locked=np.repeat(np.isin(np.arange(15),[b for j in parent['layout'] for b in (int(j)-1,int(j))]),5)
    r=audit(old)['M16']
    def inv():
        assert np.array_equal(q[:,locked],old[:,locked]) and np.array_equal(parity(old),parity(q))
        now=audit(q)['M16']
        assert all(r[j]==now[j] for j in map(int,parent['layout']))
    rows=co.decode(q[:76],e);u=z['U'];hist=[];best=(1e9,1e9)
    for i,alpha in enumerate([20.,50.,110.,150.]):
        H=np.ascontiguousarray(raw.base-co.unpack(o.ravel()@co.tensor(u,w)),'f8')
        d=np.ascontiguousarray(-locked.astype('i4'));b=np.ascontiguousarray(e,'i4')
        center=parity(q[:76]).astype(int)*64
        value,ev,_=ev1(q[:76],e,H)
        for rep,temp in enumerate((0.,2.e-8,8.e-8,2.e-7,1.e-8)):
            V=np.ascontiguousarray(ev,'f8')
            a=np.ascontiguousarray(center+((q[:76].astype(int)-center+64)%128-64),'i4')
            for n,pairs,t in [(125,72,temp),(40,120,0.)]:
                native.anneal(*(ct.c_void_p(x.ctypes.data) for x in (a,b,d,V,H)),n,pairs,ct.c_double(t),ct.c_double(t*.008),ct.c_uint64(seed+71*i+rep+n),7)
                trial=(a%128).astype('u1')
                assert np.array_equal(parity(trial),parity(old[:76])) and np.array_equal(trial[:,locked],old[:76,locked])
            f,ev2,_=ev1(trial,e,H)
            if f<value:value,ev,q[:76]=f,ev2,trial
        inv()
        w,o,st=continuation(raw,q,w,o,alpha,1.e-7,.01978,n=240)
        inv()
        alt,ss=snap_h2i_manifold(co.decode(q[:76],e),u,w,o,raw.base,raw.g0,gap_target=3.914904,max_iter=25,delta_lambda_budget=.04)
        if ss['end_e1_mHa']<re.screen(raw,q,e,w,o)['e1_mHa'] and ss['E_gap']>3.914898:o=alt
        inv();m=re.screen(raw,q,e,w,o)
        merit=(max(20,m['e1_mHa'],m['e2_mHa']),m['e2_mHa'])
        print(key,i,m,guard140.peak_rss_bytes(),flush=True)
        hist.append(dict(metrics=m,iters=st))
        if merit<best:
            best=merit;path=export(key,q,e,w,o,'exports')
            save(ROOT/'receipts'/(key+'.wave.json'),dict(source=str(src),source_sha=sha(src),sha256=sha(path),tag=key,layout=parent['layout'],rank=audit(q)['M16'],best=dict(metrics=m,passed=best[0]==20),steps=hist,trial=dict(mode='branch',seed=seed)))
        if best[0]==20:break
if __name__=='__main__':go(sys.argv[1],int(sys.argv[2]))
