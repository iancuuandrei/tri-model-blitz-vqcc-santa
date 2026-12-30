# SPDX-License-Identifier: Apache-2.0
from discrete import *
import coupled as co
import ranks
from device import guard
from snap import apply
from lane import quad
from pathlib import Path
src123=ROOT.parent/'chem_v10_123_rtx5050_deep_15x95_and_fresh_9x127'/'exports'
spec100={4:20,5:20,7:20,8:20,10:16,12:16,14:16}
def source(tag):
    if tag in ('margin_fit1','three_fit2'): f=src123/(tag+'.npz')
    elif (ROOT/'exports'/(tag+'.npz')).exists():f=ROOT/'exports'/(tag+'.npz')
    else:f=ROOT/'runs'/(tag+'.npz')
    with np.load(f) as z:
        q,e,w=z['angle_words'].astype('u1'),z['tree_edges'].astype(int),z['W']
        return q,e,w,z['H2_I']-w.sum(1)
def mask(spec):
    m=np.zeros(75,bool)
    for k in spec:m[k*5-5:k*5+5]=True
    return m
def off(q):return ((q>>6)^((q>>5)&1))<<6
def audit(q,spec,l12):
    r=ranks.audit(q)['M16']
    for k,v in spec.items():
        assert r[k]<=v,(k,r[k],v)
        if k in l12:
            z=q[:,5*k:5*k+5]^q[:,5*k-5:5*k]
            assert not np.bitwise_xor.reduce(z[quad(len(q))],axis=1).any(),k
    return r
def metrics(p,q,e,w,o):
    U=co.decode(q[N:],e)
    m,_=co.summary(p.chem,co.tensor(U,w),w,o,co.decode(q[:N],e))
    m['e2_mHa']=p.error(gpu(U.reshape(*w.shape[:2],N)),gpu(w))
    return m
def green(m):return m['e1_mHa']<=20 and m['e2_mHa']<=20 and m['E_gap']>=3.914912
def endpoint(p,name,q,e,w,o,spec,l12,steps=5,slack=.005):
    p.chem.e=e
    guard(t)
    rr=audit(q,spec,l12)
    work=ROOT/'runs'/(name+'_in.npz')
    out=ROOT/'runs'/(name+'.npz')
    co.store(p.chem,q,w,o,work)
    info=apply(work,out,steps,slack)
    q,e,w,o=source(name)
    m=metrics(p,q,e,w,o)
    log('endpoint',name=name,sha256=sha(out),ranks=rr,l12=sorted(l12),snap=info,passes=bool(green(m)),**m,**stats())
    if green(m):
        import shutil
        shutil.copyfile(out,ROOT/'exports'/out.name)
    return m
def gridrun(p,q,e,w,spec,name,n=2,freeze0=False):
    locked=mask(spec)
    if freeze0:locked[:5]=True
    if locked.all():return q,w
    guard(t)
    g=Grid(p,q[N:],w,e)
    g.offset=gpu(off(q[N:]))
    g.canonical=True
    g.forbid[:,gpu(locked,t.bool)]=True
    moves=[]
    for i in range(n):
        if i%2==0:g.refit(3,.65)
        moves.append(g.sweep(i%2==1))
        guard(t)
    q=q.copy()
    q[N:]=(np.rint(cpu(g.q)).astype(int)%128).astype('u1')
    w=cpu(g.w)
    log('grid',name=name,moves=moves,tilted=math.sqrt(g.cost)*1000,**stats())
    return q,w
def refine(p,name,q,e,w,o,spec,l12,it=120,beta=1.e-6,cut=.01977,one=True):
    guard(t)
    x=p.chem
    x.e=e
    y=co.tensor(co.decode(q[N:],e),w)
    if one:
        H=x.base-full(o.ravel()@y)
        q[:N],_,_=co.polish_one(H,q[:N],e,rounds=3,protected=mask(spec))
    w,o=co.gap_retract(x,y,w,o)
    del y
    log('before_fit',name=name,**metrics(p,q,e,w,o))
    if it:
        w,o,st=co.fit(x,q,w,o,it,9.,beta,cut)
        log('fit',name=name,**st)
    return endpoint(p,name,q,e,w,o,spec,l12)
def mild(p):
    q,e,w,o=source('start')
    endpoint(p,'head',q,e,w,o,spec100,{10,12,14})
    q,e,w,o=source('head')
    orig=q.copy()
    q,w=gridrun(p,q,e,w,spec100,'mild',4,True)
    assert np.array_equal(off(q),off(orig))
    refine(p,'mild',q,e,w,o,spec100,{10,12,14},180,3e-7,.01984)
    q,e,w,o=source('start')
    refine(p,'fixed',q,e,w,o,spec100,{10,12,14},200,2.4e-6,.01994,False)

