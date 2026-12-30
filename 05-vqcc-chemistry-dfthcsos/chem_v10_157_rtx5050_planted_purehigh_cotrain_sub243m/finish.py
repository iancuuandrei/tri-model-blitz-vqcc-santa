# SPDX-License-Identifier: Apache-2.0
"""Adapted from #149 coupled.one_grid and recover.onebody. Address-specific car5 and bank dither."""
import guard157 as guard
import os,ctypes as ct,sys
os.environ['CUDA_VISIBLE_DEVICES']='-1'
assert guard.k.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2<<20),ct.c_size_t(int(os.getenv('HOST_CAP','790000000'))),4)
from recover import *
import grids
from scipy.optimize import minimize
def one_grid(h,edges,tag,q2):
    _,step,mid=grids.spec(tag)
    mid=mid[:76]
    ev,v=np.linalg.eigh(h)
    # The last 12 share a bank with the first 4 two-body rows, so assign
    # its immutable residues to the smallest absolute eigenvalues.
    order=np.argsort(-abs(ev))
    rows=v.T[order]
    x,_,_=grids.chart(rows,edges,mid[:,:5]//64)
    th=(x+mid)*grids.STEP
    mask=np.zeros_like(th,dtype=bool)
    occ=np.zeros(N,dtype=int)
    lev=[]
    for a,b in edges:
        lev.append(int(occ[a]))
        occ[b]=occ[a]=occ[a]+1
    levels=[(k,edges[k,0],edges[k,1]) for k in (np.flatnonzero(np.asarray(lev)==d) for d in range(max(lev)+1))]
    def forward(x):
        c,s=np.cos(x),np.sin(x)
        u=np.zeros((N,N));u[:,0]=1.
        amp=np.empty_like(th)
        for k,a,b in levels:
            z=u[:,a]
            amp[:,k]=z
            u[:,a],u[:,b]=z*c[:,k],z*s[:,k]
        return u,amp,c,s
    def objective(z):
        x=th+scale*z.reshape(th.shape)
        u,amp,c,s=forward(x)
        err,_,_,vals,_=co.matched(h,u)
        grad=2.*vals[:,None]*(u@err)
        g=np.empty_like(th)
        for k,a,b in reversed(levels):
            l,r=grad[:,a],grad[:,b]
            g[:,k]=amp[:,k]*(c[:,k]*r-s[:,k]*l)
            grad[:,a]=c[:,k]*l+s[:,k]*r
        return .5*np.vdot(err,err),(g*scale).ravel()
    residue=np.zeros((76,75),int)
    residue[64:]=q2[0]&(step-1)
    r=np.arange(step.max())[:,None,None]%step
    while not mask.all():
        u,amp,_,_=forward(th)
        _,_,_,vals,_=co.matched(h,u)
        stiff=np.abs(vals[:,None]*amp)
        x=th/grids.STEP-mid
        a=np.clip(np.rint((x[:64]-r)/step),-32/step,32/step-1)*step+r
        penalty=((a-x[:64])*stiff[:64])**2
        penalty[(r!=residue[:64])&mask[:64]]=np.inf
        cost=penalty.reshape(len(r),4,16,75).sum(2)
        if tag.startswith('shared'):
            cost[:, :, 35:]=np.tile(cost[:,:,35:].reshape(len(r),4,8,5).sum(2),(1,1,8))
        residue[:64]=np.repeat(cost.argmin(0)%step,16,0)
        nearest=mid+np.clip(np.rint((x-residue)/step),-32/step,32/step-1)*step+residue
        count=min((~mask).sum(),max(18,int((~mask).sum()*.078)))
        priority=np.where(mask,-1.,stiff*step)
        ids=np.argpartition(-priority.ravel(),count-1)[:count]
        mask.ravel()[ids]=True
        th[mask]=nearest[mask]*grids.STEP
        if not mask.all():
            scale=np.where(mask,0.,1./np.maximum(1.e-4,stiff))
            result=minimize(objective,np.zeros(th.size),jac=True,method='L-BFGS-B',options=dict(maxiter=40,ftol=1.e-14,gtol=1.e-8,maxcor=13))
            th+=scale*result.x.reshape(th.shape)
    return co.words(th)
def anneal(q,e,H,tag,rounds,temp,seed):
    _,stride,mid=grids.spec(tag)
    y=np.ascontiguousarray((q.astype(int)+32)%128-32,np.int32)
    ev=np.ascontiguousarray(ob.match(ob.decode(q,e),H)[0],np.float64)
    edge=np.ascontiguousarray(e,np.int32)
    depth=np.ascontiguousarray(np.log2(stride),np.int32)
    tar=np.ascontiguousarray(H,np.float64)
    fn=ct.CDLL(str(ROOT/'moves157.dll')).anneal
    fn.argtypes=[ct.c_void_p]*5+[ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_uint64,ct.c_int]
    fn(*(v.ctypes.data for v in (y,edge,depth,ev,tar)),rounds,60,temp,temp*.005,seed,7)
    return (y%128).astype('u1')
def recover_arm(label):
    tag=label.removeprefix("cpu_").removeprefix("hybrid_")
    with np.load('work/'+label+'_h2.npz') as z:q2,w,e=z['q'],z['w'],z['edges']
    raw=rawmodel(e)
    U=co.decode(q2,e).reshape(*w.shape[:2],N)
    y=tensor(U,w)
    o=-(y@density(raw.base,lambda z:(y@z)@y,raw.d,n=1500)).reshape(len(w),-1)
    o=co.soften(raw,y,o,.115)
    wh,oh=co.gap_retract(raw,y,w,o)
    yh=tensor(U,wh)
    H=raw.base-full(oh.ravel()@yh)
    if tag=='dense15':
        Q,w,o=onebody(raw,q2,w,e,.115,165)
        _,_,mid=grids.spec(tag)
        Q[:76]=gauge(Q[:76],e,mid[:76])
    else:
        q=one_grid(H,e,tag,q2)
        loss=ob.evaluate(q,e,H)[0]
        log('one-start',tag=tag,e1=1000*loss)
        for j,temp in enumerate((0.,2.8e-7,1.1e-7)):
            a=anneal(q,e,H,tag,90 if temp else 35,temp,157+j)
            a=anneal(a,e,H,tag,40,0.,201+j)
            v=ob.evaluate(a,e,H)[0]
            if v<loss:q,loss=a,v
        Q=np.vstack([q,q2])
        w,o=wh,oh
        if loss>.0191:
            # Keep the original feasible offset if the correction overshoots.
            try:
                z=co.absorb_one(raw,yh,wh,oh,co.decode(q,e),cut=.0191)
                wz,oz=co.gap_retract(raw,yh,wh,z)
                old=screen(raw,Q,e,w,o);new=screen(raw,Q,e,wz,oz)
                if max(new['e1_mHa'],new['e2_mHa'])<max(old['e1_mHa'],old['e2_mHa']):w,o=wz,oz
            except (ValueError,FloatingPointError,np.linalg.LinAlgError):pass
    locked=grids.check(Q,tag)
    recs=[]
    def record():
        m=screen(raw,Q,e,w,o)
        log('candidate',tag=tag,**m)
        recs.append((max(m['e1_mHa'],m['e2_mHa']),m,w,o))
        return m
    m=record()
    for j,(n,alpha,eta,cut) in enumerate([(180,3.,3.e-7,.0196),(250,8.,1.4e-7,.01989),(350,18.,4.e-8,.01997)]):
        if j==0 and max(m['e1_mHa'],m['e2_mHa'])>27:
            n,alpha,cut=80,1.,min(m['e2_mHa']*.00096,.05)
        w,o,st=co.fit(raw,Q,w,o,n,alpha,eta,cut)
        m=record()
        if m['e2_mHa']>23 or max(m['e1_mHa'],m['e2_mHa'])>36:break
    _,m,w,o=min(recs,key=lambda rec:(rec[0]>20,rec[0] if rec[0]>20 else rec[1]['lambda_eff']))
    path=export(label,Q,e,w,o)
    save('checks/'+label+'.json',dict(tag=label,hash=sha(path),rank=audit(Q),locked=locked,measurements=[x[1] for x in recs],selected=m,peak=peak()))
    print(tag,m,peak(),flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:recover_arm(tag)


