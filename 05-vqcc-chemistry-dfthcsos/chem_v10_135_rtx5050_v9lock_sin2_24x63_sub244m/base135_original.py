# SPDX-License-Identifier: Apache-2.0
"""Exact sign recurrence, constrained prefix solve and offset polish."""
import guard135
from chemistry import *
from table import export,gauge,audit
from shared_residue import parity,plan
from joint_tree_1body import solve_one
from lambda_floor_polish import polish
from snap132 import snap_h2i_manifold
from gauge import rephase,grid
from joint1 import joint
from scipy.optimize import minimize
import coupled as co
from replay135 import check
STEP=co.STEP
decode=co.decode
def exact(q,e):
    y=gauge(q,e)
    assert not parity(y).any()
    a,b=decode(q,e),decode(y,e)
    err=0.
    for i in range(0,len(q),32):
        u,v=a[i:i+32],b[i:i+32]
        err=max(err,float(np.max(abs(u[:,:,None]*u[:,None,:]-v[:,:,None]*v[:,None,:]))))
    assert err<1.e-11
    log('canonical',projector_max=err,changed=int((q!=y).sum()),plus32=int(((q&63)==32).sum()),clipped=0)
    return y,err

# Adapted from #133 absorb.fit_one and prefix132.dense_one.
def fit_one(H,x,e,frozen,steps):
    _,_,_,val,_=co.matched(H,decode(x,e))
    _,amp=co.chart_gradient(x,e,np.zeros((N,N)))
    scale=np.where(frozen,0.,1/np.maximum(np.abs(amp*val[:,None]),.0003))
    def fun(z):
        a=x+scale*z.reshape(x.shape)
        v=decode(a,e)
        d=(v.T*val)@v-H
        g,_=co.chart_gradient(a,e,2*val[:,None]*(v@d))
        return .5*np.vdot(d,d),(scale*g*STEP).ravel()
    if not frozen.all():
        res=minimize(fun,np.zeros(x.size),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,ftol=1.e-15,gtol=1.e-10))
        x=x+scale*res.x.reshape(x.shape)
    return x
def dense_one(H,v,e,stop):
    mask=np.broadcast_to(np.arange(75)>=stop,v.shape).copy()
    v=fit_one(H,v,e,mask,600)
    while not mask.all():
        v,_=rephase(v,e,stop)
        _,_,_,vals,_=co.matched(H,decode(v,e))
        _,amp=co.chart_gradient(v,e,np.zeros((N,N)))
        priority=np.abs(amp*vals[:,None])*(1.025-2*abs(v-np.rint(v)))**.35
        priority[mask]=-1
        m=min(int((~mask).sum()),max(10,int((~mask).sum()*.048)))
        idx=np.argpartition(priority.ravel(),-m)[-m:]
        mask.flat[idx]=True
        v.flat[idx]=np.rint(v.flat[idx])
        v,_=rephase(v,e,stop)
        v=fit_one(H,v,e,mask,44)
    return grid(v)
def build(tag):
    name=tag+'_base'
    raw=Chemistry()
    with np.load('runs/'+tag+'.npz') as z:
        assert not z['active'].any()
        x=z['theta']/STEP
        assert np.max(abs(x-np.rint(x)))<1.e-10
        w,e=z['w'],z['edges']
    q,err=exact((np.rint(x).astype(int)%128).astype('u1'),e)
    u=decode(q,e).reshape(*w.shape[:2],N)
    w,o,rec=raw.correct(u,w,iterations=1200,spin=180)
    w,o,rot=polish(u,w,o,n=120)
    log('correct',tag=tag,correct=rec,polish=rot)
    y=tensor(u,w)
    H=raw.base-full(o.ravel()@y)
    prefix=tag=='D24_k2'
    protected=np.arange(75)>=(55 if prefix else 75)
    if prefix:
        with np.load('inputs/D24_k2.npz') as z:
            prev=z['x']
        assert np.array_equal(q[:,55:],grid(prev[N:,55:]))
        xv=np.vstack([prev[:N],(q.astype(int)+64)%128-64])
        one,o,info=joint(raw,xv,e,w,o,55,mu=.0002,steps=400)
        w,o=co.gap_retract(raw,y,w,o)
        H=raw.base-full(o.ravel()@tensor(u,w))
        one=dense_one(H,one,e,55)
        one,_,_=co.polish_one(H,one,e,15,protected)
    else:
        one,o,info=solve_one(H,e,np.zeros((N,5),int),plan(0),w,o,y,raw.g0,rounds=210,limit=46.99998)
    q=np.vstack((one,q)).astype('u1')
    assert not parity(q).any()
    m,H=co.summary(raw,tensor(u,w),w,o,decode(q[:N],e))
    log('one',tag=tag,**m)
    replay=[]
    snaps=[]
    if m['e1_mHa']>19.5:
        replay.append(export(tag+'_presnap',q,e,w,o,'exports'))
        for i in range(3):
            o,s=snap_h2i_manifold(decode(q[:N],e),u,w,o,raw.base,raw.g0,gap_target=3.91491205,max_iter=100)
            snaps.append(s)
            if s['end_e1_mHa']<=19.5 or i==2:break
            H=raw.base-full(o.ravel()@tensor(u,w))
            alt,_,_=co.polish_one(H,q[:N],e,8,protected)
            if np.array_equal(alt,q[:N]):break
            q[:N]=alt
    if prefix:assert np.array_equal(q[:,55:],grid(prev[:,55:]))
    assert not parity(q).any()
    replay.append(export(name,q,e,w,o,'exports'))
    save('receipts/'+name+'.fit.json',dict(projector_max=err,correction=rec,polish=rot,one=info,snaps=snaps,ranks=audit(q)))
    return replay
if __name__=='__main__':
    check(build(sys.argv[1]))

