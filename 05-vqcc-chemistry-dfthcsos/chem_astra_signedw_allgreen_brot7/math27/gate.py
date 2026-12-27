# SPDX-License-Identifier: Apache-2.0
"""Tune all identity offsets and column scales jointly, with exact gap elimination."""
from onebody import *
from rank import canonical,ranks
from scipy.optimize import minimize
from hashlib import sha256
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
def projected(a0,G,M,y,w,o,gap=3.914901):
    h=a0-unpack(o@y)
    ev=np.linalg.eigvalsh(h)
    budget=2*(gap-G-np.sum(abs(ev)-ev))
    assert budget>0
    K=(y@y.T)**2
    v=(y@M*y).sum(1)
    Q=float(np.vdot(M,M))
    s=w.sum(1).ravel()
    l1=np.abs(w).sum(1).ravel()
    def values(x):
        # q rescales each w column by sqrt(q) and o by the reciprocal.
        # This leaves the entire absorbed matrix, including eigenvectors, invariant.
        z=np.exp(x)
        norm=(o**2/z).sum()/budget
        q=z*norm
        root=q**.5
        inside=o/root+s*root
        mag=l1*root+abs(inside)
        reg=.25*np.sum(mag**2)
        dreg=.25*mag/root*(l1+np.sign(inside)*(s-o/q))
        e2grad=K@q-v
        e2sq=Q+(e2grad-v)@q
        def pull(g):
            return q*g-(q@g)*(o**2/q)/budget
        return float(e2sq),float(reg),pull(2*e2grad),pull(dreg),q
    x=np.zeros(len(o))
    start=values(x)
    best=start
    tip=[]
    for mu in (0.,1.5e-6,1.8e-5,1.8e-4):
        def fg(x):
            loss,reg,dL,dR,_=values(x)
            return (loss+mu*reg)*1e5,(dL+mu*dR)*1e5
        res=minimize(fg,x,jac=True,method='L-BFGS-B',bounds=[(-.36,.36)]*len(o),options=dict(maxiter=120,maxcor=10,ftol=1.e-14))
        x=res.x
        now=values(x)
        tip.append([mu,int(res.nit),np.sqrt(now[0]),now[1]])
        if now[0]<.01992**2:
            if best[0]>=.01992**2 or now[1]<best[1]:best=now
        elif best[0]>.01992**2 and now[0]<best[0]:best=now
        if mu and now[0]>.01992**2:break
    print('offset fit',np.sqrt(start[0]),start[1],tip,flush=True)
    root=best[-1]**.5
    scale=root.reshape(len(w),-1)
    return w*scale[:,None,:],(o/root).reshape(scale.shape),tip
def make(name,outdir=None):
    f=np.load(name+'.npz',allow_pickle=False)
    b=int(f['bits'])
    assert float(f['progress'])==1.
    z=f['angle_words'].astype(np.int64)
    u=from_words(z,b)
    w=f['w'].astype(float)
    refv=np.load('reference.npz')
    M=refv['v']
    a0=refv['a']
    G=float(refv['g0'])
    D=pack(np.load('density.npy'))
    y=makeY(u,w)
    o=-y@D
    print('forming',name,b,w.shape,flush=True)
    w,o,details=projected(a0,G,M,y,w,o)
    h=a0-unpack(o.ravel()@makeY(u,w))
    d,e=np.linalg.eigh(h)
    ow=words(encode(e.T),b)
    before=assignment(h,from_words(ow,b))
    ow,err=polish(h,ow,b,steps=42)
    if err>.01994 and b==7:
        for seed in range(1,4):
            q,other=polish(h,words(encode(e.T),b),b,steps=42,seed=seed)
            if other<err:err,ow=other,q
            if err<.0198:break
    allq=np.concatenate((ow,z.reshape(-1,n-1)))
    gauge=canonical(allq,b)
    rows=from_words(gauge,b)
    original=from_words(allq,b)
    align=np.sign((rows*original).sum(1))
    deviation=float(np.max(abs(rows-align[:,None]*original)))
    assert deviation<2.e-13
    u=rows[n:].reshape(u.shape)
    y=makeY(u,w)
    h=a0-unpack(o.ravel()@y)
    result=metrics(h,G,w,o,rows[:n],np.linalg.norm(y.T@y-M))
    R,B,C=w.shape
    cost=SpinFreeData_V1(R,B,C,n,10,b)
    outer,inner=cost.outer_state_prep_qubit_cost(),cost.inner_state_prep_qubit_cost()
    Q=outer['persistent']+inner['persistent']+5*b+max(outer['temporary'],inner['temporary'],128-(len(gauge)-1).bit_length()-5*b)
    T=cost.outer_state_prep()+cost.inner_state_prep()+cost.givens_rotations()
    rks=ranks(gauge,b)
    result.update(name=name,shape=w.shape,brot=b,rank_sum=sum(rks),ranks=rks,Q=int(Q),T_heur=int(T),
        exact_scale_path=details,gauge_error=deviation,initial_one_body=before,addresses=len(gauge))
    result['guarded']=bool(result['pass_metrics'] and max(result['error_1'],result['error_2'])<=.01995)
    print('CANDIDATE',name,result,flush=True)
    if outdir is not None and result['guarded']:
        p=Path(outdir)
        p.mkdir(exist_ok=True)
        dst=p/'submission.npz'
        np.savez(dst,U=u,W=w,H2_I=o+w.sum(1),**ref.load_fixed_shifts(),tree_edges=edges,angle_words=gauge,brot=b)
        result['npz_sha256']=sha256(dst.read_bytes()).hexdigest()
    Path('gate-'+name+'.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
if __name__=='__main__':
    for job in sys.argv[1:]:make(*job.split('='))
