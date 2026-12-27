"""Full 902/3452 smoke fit on the raw Hamiltonian and short strided fixtures.
This is a time-limited CPU diagnostic, not a production training or feasibility run."""
from r2_fresh import *
from heapq import heappush,heappop
import types
sys.path.insert(0,str(HERE.parent/'scripts_fable'))
import tlab as T
T.time=types.SimpleNamespace(time=time.process_time)
f=np.load(HERE/'r2_q10start1.npz')
tie=f['tie'].copy();R,B,C=f['W'].shape;D=948
rev=ix(np.arange(n)[:,None],np.arange(n))
scale=np.sqrt(1.+(i!=j))
def unit(x):return x/np.linalg.norm(x,axis=1,keepdims=True)
def join(u,w):return np.r_[u.ravel(),w.ravel()]
def split(x):return x[:D*n].reshape(D,n),x[D*n:].reshape(R,B,C)
def exact76(U,W,M):
    Y=np.vstack([w.T@((U[g][:,i]*U[g][:,j])*scale) for w,g in zip(W,tie)])
    s=0.
    for t in range(0,P,64):
        e=Y[:,t:t+64].T@Y-M[t:t+64]
        s+=np.vdot(e,e)
    return 1000*np.sqrt(s)
def make_tree(U,mu):
    m=U.T**2@mu
    Q=[]
    for h,v in enumerate(m):heappush(Q,(v,h,[]))
    while len(Q)>1:
        a,p,x=heappop(Q);b,r,y=heappop(Q)
        if p>r:p,r,x,y=r,p,y,x
        heappush(Q,(a+b,p,[(p,r)]+x+y))
    return np.array(Q[0][2],int)
def core(U,w,need=True):
    u=U.astype('f');W=w.astype('f')
    z=np.empty((D,P),'f')
    for s in range(0,D,64):
        v=u[s:s+64]
        z[s:s+64]=v[:,i]*v[:,j]*sc
    y=np.empty((R,C,P),'f')
    for g in range(R):y[g]=W[g].T@z[tie[g]]
    yy=y.reshape(R*C,P)
    e=yy.T@yy;e-=M32
    val=float(np.vdot(e,e))
    if not need:return val
    gy=(yy@e).reshape(R,C,P);del e
    A=np.zeros_like(z)
    for g in range(R):A[tie[g]]+=W[g]@y[g]
    mu=np.einsum('ij,ij->i',A,A).astype(float)
    return val,z,y,gy,A,mu
def deriv(U,W,price=0.,dep=None):
    val,z,y,gy,A,mu=core(U,W)
    u=U.astype('f');w=W.astype('f')
    add=0.;gu=np.zeros_like(u)
    if price:
        action=U**2@dep
        add=price*(mu@action)
        gu[:]=2*price*U*mu[:,None]*dep
        A*=np.asarray(2*price*action[:,None],dtype='f')
    gz=np.zeros_like(z);gw=np.empty_like(w)
    for r,g in enumerate(tie):
        if price:gy[r]+=w[r].T@A[g]
        gw[r]=z[g]@gy[r].T
        if price:gw[r]+=A[g]@y[r].T
        gz[g]+=w[r]@gy[r]
    for s in range(0,D,48):
        part=slice(s,s+48)
        gu[part]+=2*((gz[part]/sc)[:,rev]@u[part,:,None])[:,:,0]
    gu-=u*(gu*u).sum(1,keepdims=True)
    return .25*val+add,gu.astype(float),gw.astype(float),(mu,y,val)
def inv(S):
    d,Q=np.linalg.eigh(S.astype(float));return (Q/np.maximum(d,1.e-6*d[-1]))@Q.T
def mats(u,y):
    K=[];H=[]
    for r,g in enumerate(tie):
        K.append(inv((u[g]@u[g].T)**2));H.append(inv(y[r]@y[r].T))
    return np.array(K),np.array(H)
class Fit:
    def __init__(self,E):
        self.depth=np.zeros(n)
        for p,c in E:self.depth[p]+=1;self.depth[c]=self.depth[p]
        self.evals=0
    def fg(self,x):
        self.evals+=1
        val,g,w,aux=deriv(*split(x),8.0319e-6,self.depth)
        return val,join(g,w),aux
    def retract(self,x,s):
        u,w=split(x+s);return join(unit(u),w)
    def metric(self,x,cache,kron):
        u,w=split(x);mu,y,_=cache;K,H=mats(u,y);d=np.maximum(2*mu,1.e-12*mu.max())
        def solve(z):
            g,b=split(z);return join(g/d[:,None],K@b@H)
        return None,solve
def sch(u,w,y):
    num=np.zeros(D);den=np.zeros(D)
    for r,g in enumerate(tie):
        S=u[g]@u[g].T;K=np.linalg.inv(S*S+1e-8*np.eye(B))
        t=np.einsum('ij,ij->i',S@(K*S),S)-np.einsum('ij,ij->i',(S*S)@K,S*S)
        A=w[r]@y[r];v=np.einsum('ij,ij->i',A,A)
        num[g]+=v*np.maximum(.05,1-2*t/(n-1));den[g]+=v
    return num/np.maximum(den,1.e-22)
def quant(U,W,E,pct):
    a=m02.encode_angles(U,E);w=W.copy();fixed=np.zeros_like(a,bool);trace=[];tic=time.process_time()
    for wi,fraction in enumerate((.025,.055,.10,.16,.24,.35,.50,.68,.85,1.)):
        u,m,co,si=m02.forward_angles(a,E)
        val,z,y,gy,A,mu=core(u,w);del z
        gd=np.zeros_like(A)
        for r,g in enumerate(tie):gd[g]+=w[r].astype('f')@gy[r]
        h=4*mu[:,None]*m**2
        if wi==0:
            bills=np.concatenate([3*4**k*h.ravel() for k in range(5)])
            count=round(a.size*6*pct/100)
            k=np.bincount(np.argsort(bills,kind='stable')[:count]%a.size,minlength=a.size).reshape(a.shape)
            strides=1<<k;fill=np.random.default_rng(411).integers(0,32,size=a.shape)%strides
        score=h*sch(u,w,y)[:,None]*strides**2;score[fixed]=-1
        sel=np.argsort(-score.ravel())[:round(a.size*fraction)-int(fixed.sum())]
        early=fraction<=.36;batch=32 if early else 64
        for start in range(0,len(sel),batch):
            pick=sel[start:start+batch];d,kk=np.divmod(pick,n-1);t=np.arange(len(d))
            dv=np.zeros((len(d),n));p,q=E[kk].T
            dv[t,p]=-si[d,kk]*m[d,kk];dv[t,q]=co[d,kk]*m[d,kk]
            for zz in range(int(kk.min())+1,n-1):
                p,q=E[zz];ii=kk<zz;v=dv[ii,p].copy();dv[ii,q]=v*si[d[ii],zz];dv[ii,p]=v*co[d[ii],zz]
            V=(u[d][:,i]*dv[:,j]+dv[:,i]*u[d][:,j])*scale
            AA=A[d].astype(float);AV=AA@V.T
            H=2*((AA@AA.T)*(V@V.T)+AV*AV.T)
            gg=2*np.einsum('ij,ij->i',gd[d],V)
            q=m06.strided_babai_cvp_solve(H,gg,a[d,kk],step,strides[d,kk],fill[d,kk],use_lll=early)
            a[d,kk]=q*step
        fixed.ravel()[sel]=True;del y,gy,A,gd
        u,m,co,si=m02.forward_angles(a,E)
        val,gu,gw,(mu,y,err)=deriv(u,w)
        da=m02.backward_angles(gu,m,co,si,E)/(2*(mu[:,None]+1.e-7)*(m*m+1.e-5))
        da[fixed]=0.;da=np.clip(da,-.12,.12)
        K,H=mats(u,y);dw=K@gw@H
        for lr in (.25,.0625,.015625):
            cand=a-lr*da;b=w-lr*dw
            v=core(m02.forward_angles(cand,E)[0],b,False)
            if v<err:a,w,err=cand,b,v;break
        trace.append(1000*np.sqrt(err))
    q=np.rint(a/step).astype(int)%128
    assert np.all(q%strides==fill)
    return q,w,k,dict(cpu=time.process_time()-tic,trace=trace)
if __name__=='__main__':
    M,A,g0=official_packed()
    out={};u,w=f['U'],f['W']
    z=np.load(HERE/'r2_q10start0.npz')
    out['unaligned']=exact76(z['U'],z['W'],M);out['aligned']=exact76(u,w,M)
    M32=M.astype('f');del M
    *_,mu=core(u,w);del _
    E=make_tree(u,mu);fit=Fit(E);tic=time.process_time();history=[]
    x,_=T.plbfgs(fit,join(u,w),240,mem=15,update=50,tmax=110,hist=history)
    u,w=split(x)
    out.update(steps=len(history),evals=fit.evals,cpu=time.process_time()-tic,e_fit=1000*np.sqrt(core(u,w,False)))
    np.savez(HERE/'r2_shear_fit.npz',U=u,W=w,E=E,tie=tie)
    print(out,peak(),flush=True)
    ob=np.rint(m02.encode_angles(np.linalg.eigh(A)[1].T,E)/step).astype(int)%128
    out['fixtures']={}
    for pct in map(int,sys.argv[1:]):
        q,ww,k,rec=quant(u,w,E,pct)
        file=HERE/f'r2_shear_{pct}.npz'
        np.savez(file,words=np.vstack([ob,q]).astype(np.uint8),k=np.vstack([np.zeros_like(ob),k]).astype(np.uint8),edges=E,w=ww)
        rec['sha']=sha(file);out['fixtures'][pct]=rec;out['peak']=peak()
        print(pct,rec,peak(),flush=True);save('r2_q10.json',out)
