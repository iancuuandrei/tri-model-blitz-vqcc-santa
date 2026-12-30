# SPDX-License-Identifier: Apache-2.0
"""Independent, fixed-W single-tick audit. Apply a spectral lower bound before exact FP64 evaluation."""
from receipt92 import *
from physics import splitmass,STEP
from refit102 import residual,pmat
import gc
def neighborhoods(q,e):
    base=np.array([-1,1,-2,2])
    idx=np.arange(75)
    d=np.zeros((300,75),int)
    d[np.arange(300),np.tile(idx,4)]=np.repeat(base,75)
    return ((q[None].astype(int)+d)%128).astype('u1')
def check(raw,path):
    z=np.load(path)
    q,w,e=(z['q'],z['w'],z['e']) if 'q' in z else (z['angle_words'][76:],z['W'],z['tree_edges'])
    u=decode(q,e)
    y=tensor(u,w,np.arange(len(q)).reshape(w.shape[:2]))
    E=y.T@y-raw.M
    val=np.linalg.eigvalsh(E)
    # Include a cushion for the FP64 eigensolver and packed contractions.
    lo=float(val[0])-1.e-10
    a=(w@y.reshape(len(w),w.shape[2],-1)).reshape(len(q),-1)
    g=a@E
    stiff=(a*a).sum(1,keepdims=True)*(u*u@splitmass(e).T)
    order=(-stiff.ravel()).argsort().argsort().reshape(q.shape)
    s=np.sum(w*w,axis=2).ravel()
    p=pmat(u)
    improve=[]
    screened=exact=noop=0
    best=0.
    for i in range(len(q)):
        v=decode(neighborhoods(q[i],e),e)
        # Exact norm of vv' - uu' from a factored difference for numerical stability.
        zz=(.5*np.square(v-u[i]).sum(1)*np.square(v+u[i]).sum(1)).clip(0,2.)
        def project(vec):
            h=unpack(vec)
            return np.einsum('ij,ij->i',(v-u[i])@h,v+u[i])
        za=project(a[i])
        rest=4*project(g[i])+2*(a[i]@a[i])*zz+2*za**2+4*s[i]*za*zz+s[i]**2*zz**2
        bound=rest+2*s[i]*lo*zz
        skip=zz<1e-23
        noop+=int(skip.sum())
        active=np.flatnonzero((bound<1.e-16)&~skip)
        screened+=int(((bound>=1.e-16)&~skip).sum())
        exact+=len(active)
        if not len(active):continue
        d=pmat(v[active])-p[i]
        exactcost=rest[active]+2*s[i]*np.einsum('ij,ij->i',d@E,d)
        assert np.min(exactcost-bound[active])>=-2e-15
        jj=np.flatnonzero(exactcost < -2.e-18)
        for t in jj:
            ix=int(active[t])
            improve.append([i,ix%75,(-1,1,-2,2)[ix//75],int(order[i,ix%75]),float(-exactcost[t]*1e6)])
        if len(jj):best+=max(0.,-float(exactcost.min())*1e6)
        if i%250==0:print(path.name,i,screened,exact,noop,len(improve),flush=True)
    assert screened+exact+noop==q.size*4
    top=sorted(improve,key=lambda z:-z[-1])
    out=dict(path=str(path.relative_to(HERE)),sha256=digest(path),lo=lo,e2_mHa=1000*np.linalg.norm(E),
        words=q.size,trials=q.size*4,eliminated=screened,evaluated=exact,zero= noop,improving=len(top),top=top[:16],
        stiffest_rank=min((z[3]+1 for z in top),default=None),sum_best_per_row_ignoring_interactions_mHa2=best,
        stiffness_prefix={str(n):sum(z[3]<n for z in top) for n in (100,1000,5000,10000,30000,85725)},process=cpu_info())
    print('result',out['path'],len(top),best,out['stiffness_prefix'],flush=True)
    return out
if __name__=='__main__':
    checkenv()
    raw=Raw()
    for key in sys.argv[1:]:
        f=HERE/'inputs/shl9.npz' if key=='SHL' else HERE/'runs'/key/'table.npz'
        rec=check(raw,f)
        savejson(HERE/('screen_'+key+'.json'),rec)
        gc.collect()
