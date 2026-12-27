"""Build fresh, full-size 1,219-address compiler fixtures. No production training, circuit or submission.
Cold #37 pre-grid V,W plus its edge topology. All angle words are regenerated from continuous inputs.
Ten waves of the supplied 7-bit strided rounding routine with a stale within-wave Jacobian. 
One inexpensive preconditioned relaxation after each wave. These are compiler stress tests only."""
from ledger import *
from importlib import import_module
sys.path.insert(0,str(HERE.parent/'scripts_neon'))
m02=import_module('02_quantization_arena_m24')
m06=import_module('06_strided_babai_inloop_piggyback_and_iterated_obq')
n=76;i,j=np.tril_indices(n);P=len(i);sc=np.sqrt(1.+(i!=j)).astype('f')
r=9;b=127;c=45;D=r*b;step=np.pi/64
def ymodel(U,w,dt=np.float32):
    yy=[]
    for g,v in enumerate(U.reshape(r,b,n)):
        z=v[:,i]*v[:,j]*np.sqrt(1.+(i!=j)) if dt==np.float64 else v[:,i]*v[:,j]*sc
        yy.append(w[g].T@z)
    return np.vstack(yy)
def exact(U,w,M):
    y=ymodel(U,w,np.float64);s=0.
    for a in range(0,P,64):
        e=y[:,a:a+64].T@y-M[a:a+64]
        s+=np.vdot(e,e)
    return 1000*np.sqrt(s)
def eval32(a,w,E,M,grad=True):
    u,m,co,si=m02.forward_angles(a,E)
    U=u.astype('f');W=w.astype('f');Y=ymodel(U,W);R=Y.T@Y;R-=M
    val=float(np.linalg.norm(R))
    if not grad:return val
    G=(Y@R).reshape(r,c,P);del R
    Y=Y.reshape(r,c,P)
    A=(W@Y).reshape(D,P);Dg=(W@G).reshape(D,P);mu=(A*A).sum(1).astype(float)
    return val,u,m,co,si,Y,G,A,Dg,mu
def schur(u,A):
    x=[]
    for g,U in enumerate(u.reshape(r,b,n)):
        s=U@U.T;inv=np.linalg.inv(s*s+1e-8*np.eye(b))
        t=np.einsum('ij,ij->i',s@(inv*s),s)-np.einsum('ij,ij->i',(s*s)@inv,s*s)
        x.extend(np.maximum(.05,1-2*t/(n-1)))
    return np.asarray(x)
def relax(a,w,E,locked,M):
    err,u,m,co,si,Y,G,A,Dg,mu=eval32(a,w,E,M)
    du=np.empty_like(u);dw=np.empty_like(w)
    rev=ix(np.arange(n)[:,None],np.arange(n))
    for g in range(r):
        sl=slice(g*b,(g+1)*b);U=u[sl]
        z=U[:,i]*U[:,j]*sc
        du[sl]=2*((Dg[sl]/sc)[:,rev]@U[:,:,None])[:,:,0]
        dw[g]=np.linalg.solve(z@z.T+.003*np.eye(b),z@G[g].T)@np.linalg.inv(Y[g]@Y[g].T+1e-4*np.eye(c))
    da=m02.backward_angles(du,m,co,si,E)/(2*(mu[:,None]+1.e-7)*(m*m+1e-5))
    da[locked]=0.;da=np.clip(da,-.12,.12)
    del Y,G,A,Dg
    for lr in (.25,.0625,.015625):
        e=eval32(a-lr*da,w-lr*dw,E,M,False)
        if e<err:return a-lr*da,w-lr*dw,lr,e
    return a,w,0.,err
def proposals(a,w,E,frac,M):
    rng=np.random.default_rng(411)
    st=time.process_time()
    locked=np.zeros(a.shape,bool);log=[]
    for wi,f in enumerate((.025,.055,.10,.16,.24,.35,.50,.68,.85,1.)):
        err,u,m,co,si,Y,G,A,Dg,mu=eval32(a,w,E,M)
        raw=4*mu[:,None]*m**2
        if wi==0:
            bills=np.concatenate([3*4**k*raw.ravel() for k in range(5)])
            count=round(a.size*6*frac)
            k=np.bincount(np.argsort(bills,kind='stable')[:count]%a.size,minlength=a.size).reshape(a.shape)
            stride=1<<k;fill=rng.integers(0,32,size=a.shape)%stride
            if frac==.20: # deliberately compiler-structured control, distinct from water filling
                k.fill(1);k[:,::5]=2;stride=1<<k;fill=np.zeros_like(k)
        score=raw*schur(u,A)[:,None]*stride**2;score[locked]=-1.
        ids=np.argsort(-score.ravel())[:round(a.size*f)-int(locked.sum())]
        early=f<=.36;batch=32 if early else 64
        for start in range(0,len(ids),batch):
            sel=ids[start:start+batch];d,kk=np.divmod(sel,n-1)
            t=np.arange(len(d))
            dv=np.zeros((len(d),n))
            p,q=E[kk].T
            dv[t,p]=-si[d,kk]*m[d,kk];dv[t,q]=co[d,kk]*m[d,kk]
            for z in range(int(kk.min())+1,n-1):
                p,q=E[z];ii=kk<z
                xx=dv[ii,p].copy();dv[ii,q]=xx*si[d[ii],z];dv[ii,p]=xx*co[d[ii],z]
            V=(u[d][:,i]*dv[:,j]+dv[:,i]*u[d][:,j])*sc
            AA=A[d].astype(float);AV=AA@V.T
            H=2*((AA@AA.T)*(V@V.T)+AV*AV.T)
            gg=2*np.einsum('ij,ij->i',Dg[d],V)
            q=m06.strided_babai_cvp_solve(H,gg,a[d,kk],step,stride[d,kk],fill[d,kk],use_lll=early)
            a[d,kk]=step*q
        locked.ravel()[ids]=True
        del A,Dg,Y,G
        a,w,lr,e=relax(a,w,E,locked,M)
        log.append(dict(wave=wi,locked=int(locked.sum()),pre=err*1e3,post=e*1e3,lr=lr,cpu=time.process_time()-st))
        if wi in [0,5,9]:print(frac,log[-1],peak(),flush=True)
    words=np.rint(a/step).astype(int)%128
    assert np.all(words%stride==fill) and locked.all()
    return words,w,k,log
def run():
    path=B7/'b7seed.npz';tree=B7/'q7tight-measured.npz'
    z=np.load(path,allow_pickle=False);U=z['V'].astype(float).reshape(-1,n);U/=np.linalg.norm(U,axis=1,keepdims=True)
    W=z['W'].astype(float)
    E=np.load(tree,allow_pickle=False)['tree_edges'].astype(int)
    a=m02.encode_angles(U,E)
    assert np.max(abs(m02.forward_angles(a,E)[0]-U))<1e-11
    M,A,g0=official_packed();e0=exact(U,W,M)
    # The unadjusted one-body eigentable is deliberately protected as a coding fixture.
    ob=np.rint(m02.encode_angles(np.linalg.eigh(A)[1].T,E)/step).astype(int)%128
    out=dict(continuous=e0,source=str(path),source_sha=sha(path),tree_only=sha(tree),tables={})
    M32=M.astype('f');del M
    print('continuous',e0,peak(),flush=True)
    for pct in [*map(int,sys.argv[1:]),20]:
        q,w,k,log=proposals(a.copy(order='C'),W.copy(),E,pct/100,M32)
        name=HERE/f'r2_words76_{pct}.npz'
        ko=k[:76] if pct==20 else np.zeros_like(ob)
        qo=np.rint(m02.encode_angles(np.linalg.eigh(A)[1].T,E)/(step*(1<<ko))).astype(int)*(1<<ko)%128
        np.savez(name,words=np.vstack([qo,q]).astype(np.uint8),k=np.vstack([ko,k]).astype(np.uint8),edges=E,w=w)
        out['tables'][pct]=dict(sha=sha(name),log=log,pct=float(k.sum()/(6*a.size)*100),structural=pct==20)
        out['peak']=peak();save('r2_fresh.json',out)
if __name__=='__main__':run()
