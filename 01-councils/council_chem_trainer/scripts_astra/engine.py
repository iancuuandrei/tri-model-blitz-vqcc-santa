"""FP64 reduced problem. Timed solvers use CPU process time, including preprocessing per solve."""
from chemdata import *
N=24;R=6;B=40;C=15;D=120;P=300;step=np.pi/64
M=np.load(HERE/'m24.npy',allow_pickle=False)
assert sha(HERE/'m24.npy')==json.loads((HERE/'input.json').read_text())['M24_sha']
I,J=np.tril_indices(N); scale=np.sqrt(1.+(I!=J)); rev=ix(np.arange(N)[:,None],np.arange(N))
groups=[[] for g in range(R)]
for z0,(r,s) in enumerate(itertools.combinations(range(R),2)):
    for g in [r,s]:groups[g].extend(range(z0*8,z0*8+8))
ids=np.array(groups); order=np.argsort(ids.ravel()).reshape(D,2)
assert (np.bincount(ids.ravel())==2).all()
def add(x):
    y=x.reshape(R*B,-1)
    return y[order[:,0]]+y[order[:,1]]
def tr(x):return x.swapaxes(-1,-2)
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def dot(x,y):return np.vdot(x,y)
def dots(x,y):return np.sum(x*y,axis=-1,keepdims=True)
def project(g,u):return g-u*dots(g,u)
def unpack(X):return (X/scale)[...,rev]
def pack(u):return u[:,I]*u[:,J]*scale
def jvp(u,v):return (u[:,I]*v[:,J]+v[:,I]*u[:,J])*scale
def vjp(u,g):return 2*(unpack(g)@u[...,None])[...,0]
def vec(a,b):return np.concatenate((a.ravel(),b.ravel()))
def split(x,j):
    k=D*j
    return x[:k].reshape(D,j),x[k:].reshape(R,B,-1)
def model(U,W):
    z=pack(U)[ids]; y=tr(W)@z; yf=y.reshape(-1,P)
    return z,y,yf.T@yf-M
def err(U,W):return 1000*np.linalg.norm(model(U,W)[2])
def floor(U):
    z=pack(U); q=np.linalg.qr(z.T)[0]
    return np.sqrt(max(0,dot(M,M)-np.linalg.norm(q.T@M@q)**2))*1e3
def start(seed):
    # Polar quartimax on a truncated spectral root. Eight joint rays per group pair.
    rng=np.random.default_rng(seed)
    v,h=np.linalg.eigh(M); L=h[:,-R*C:]*np.sqrt(v[-R*C:])
    O=np.linalg.qr(rng.standard_normal((R*C,R*C)))[0]
    F=np.zeros((N,P)); F[I,np.arange(P)]=.5; F[J,np.arange(P)]+=.5
    for _ in range(20):
        Y=L@O
        a,_,b=np.linalg.svd(L.T@(Y*(F.T@(F@(Y**2)))),full_matrices=False)
        O=a@b
    Y=(L@O).T
    # Assign strongest factors evenly to groups, draw each pair's candidates from both.
    idx=np.argsort(-np.linalg.norm(Y,axis=1)).reshape(C,R).T
    T=Y[idx]; eig,Q=np.linalg.eigh(unpack(T))
    u=[]
    for r,s in itertools.combinations(range(R),2):
        vs=tr(Q[[r,s]]).reshape(-1,N)
        pool=np.argsort(-np.abs(eig[[r,s]].ravel()))
        chosen=[]
        for k in pool:
            if len(u)>0 and abs(np.array(u)@vs[k]).max()>.945:continue
            u.append(vs[k]);chosen.append(k)
            if len(chosen)==8:break
        assert len(chosen)==8
    u=unit(np.array(u)); z=pack(u)[ids]
    w=np.linalg.solve(z@tr(z)+.0001*np.eye(B),z@tr(T))
    return u,w
def sweep(U,W,num=1):
    """Exact cyclic local PSD rank-C update. QR and small eigensolves only, no global claim."""
    Z=pack(U)[ids]; w=W.copy(); c=w.shape[-1]
    Q,T=np.linalg.qr(tr(Z)); X=tr(w)@Z
    target=tr(Q)@M@Q
    for _ in range(num):
        for r in range(R):
            A=(X.reshape(-1,P)@Q[r]).reshape(R,c,B); A[r]=0.
            a=A.reshape(-1,B)
            h,V=np.linalg.eigh(target[r]-a.T@a)
            w[r]=np.linalg.solve(T[r],V[:,-c:]*np.sqrt(np.maximum(0,h[-c:])))
            X[r]=w[r].T@Z[r]
    return w
class Tree:
    def __init__(self,U,W):
        z,y,_=model(U,W); a=add(W@y)
        # Huffman with orbital 0 always staying on the left. Edges in topological order.
        import heapq
        q=list(zip((dots(a,a).T@U**2).ravel(),range(N))); heapq.heapify(q)
        cover=np.eye(N); ed=[];sub=[]
        while len(q)>1:
            l,i=heapq.heappop(q); r,j=heapq.heappop(q)
            if j==0:i,j=j,i
            cover[i]+=cover[j];sub.append(cover[i].copy());ed.append((i,j))
            heapq.heappush(q,(l+r,i))
        self.ed=ed[::-1];self.sub=np.stack(sub[::-1]);self.depth=self.sub.sum(0)
    def encode(self,U):
        V=U.copy(); a=np.empty((len(U),N-1))
        for k in range(N-2,-1,-1):
            i,j=self.ed[k]; x=V[:,i]; y=V[:,j]
            a[:,k]=np.arctan2(y,x); x[:]=np.hypot(x,y)
        return a
    def decode(self,a):
        c=np.cos(a);s=np.sin(a);m=np.empty_like(a)
        U=np.empty((len(a),N));U[:,0]=1.
        for k,(i,j) in enumerate(self.ed):
            m[:,k]=U[:,i];U[:,j]=m[:,k]*s[:,k];U[:,i]=m[:,k]*c[:,k]
        return U,(c,s,m)
    def pull(self,g,ctx):
        c,s,m=ctx; d=np.empty_like(c); g=g.copy()
        for k in range(N-2,-1,-1):
            i,j=self.ed[k];l,r=g[:,i],g[:,j]
            d[:,k]=c[:,k]*r-s[:,k]*l;l[:]=c[:,k]*l+s[:,k]*r
        return d
    def push(self,g,ctx):
        c,s,m=ctx; d=np.zeros((len(g),N))
        for k,(i,j) in enumerate(self.ed):
            p=d[:,i];d[:,j]=p*s[:,k]+g[:,k]*c[:,k];p[:]=p*c[:,k]-g[:,k]*s[:,k]
        return d
def fg(a,w,tree=None,flat=None,pen=None):
    if tree: u,ctx=tree.decode(a)
    else:u=a;ctx=None
    z,y,e=model(u,w)
    f=.25*dot(e,e); gy=y@e
    A=add(w@y)
    reg=0.;gu=0.;ga=0.
    if flat is not None or pen is not None:
        mu=dots(A,A)
        if flat is not None:
            v,dep=flat
            rho=v*(u**2@dep[:,None])
            gu=2*v*u*mu*dep
        else:
            h,omega,origin=pen
            b=omega*(a-origin)
            t=h*(np.sin(b)/omega)**2
            m2=ctx[2]**2
            rho=dots(m2,t)
            gu=2*u*mu*(t@tree.sub); ga=mu*m2*h*np.sin(2*b)/omega
        dA=(2*rho*A)[ids];gy+=tr(w)@dA;reg=dA@tr(y); f+=dot(rho,mu)
    gw=z@tr(gy)+reg; gu=gu+vjp(u,add(w@gy))
    g=tree.pull(gu,ctx)*ctx[2]+ga if tree else project(gu,u)
    return f,vec(g,gw),(u,z,y,A,ctx,e)
def metric(state,w,kind,tree,pen,eps):
    u,z,y,A,ctx,e=state
    mu=dots(A,A)
    H=np.linalg.inv(y@tr(y)+eps*np.eye(w.shape[-1]))
    K=(A@A.T)*(u@u.T)
    K[np.diag_indices(D)]+=.012*mu[:,0]+.0001*mu.mean()+eps**2
    P0=.5*np.linalg.inv(K)
    coupled=kind=='schur'
    G=np.linalg.inv(z@tr(z)+.004*np.eye(B)) if coupled else None
    if tree:
        m=ctx[2];s=m/(m*m+.002**2)
        if pen is not None:s=s/np.sqrt(1+2*pen[0])
    def solve(g):
        ga,gw=split(g,N-int(bool(tree)))
        du=tree.push(ga*s,ctx) if tree else ga
        if coupled:
            b=G@gw
            du=du-vjp(u,add((w@tr(b))@z))
        du=project(P0@project(du,u),u)
        dw=(G@gw if coupled else gw)@H
        if coupled:dw-=G@(z@tr(jvp(u,du)[ids]))@w
        return vec(tree.pull(du,ctx)*s if tree else du,dw)
    return solve
def rad(x,g,j,lo,hi):
    if lo is None:return g
    a,b=split(g,j)
    return vec(np.where(((x<=lo)&(a>0))|((x>=hi)&(a<0))|(lo==hi),0.,a),b)
def solve(a,w,end,kind='schur',tree=None,flat=None,pen=None,box=None,eps=1.e-4,limit=10**8):
    """Normalized retraction and tangent projection in R^n, or bounded chart L-BFGS."""
    j=a.shape[1];lo,hi=box if box is not None else (None,None)
    a=a.copy();w=w.copy()
    if box is not None:np.clip(a,lo,hi,out=a)
    f,g,state=fg(a,w,tree,flat,pen)
    count=1;acc=0;history=[];beta=.03;reset=True
    while time.process_time()<end and count<limit:
        if reset or (acc and acc%40==0):
            pre=metric(state,w,kind,tree,pen,eps)
            reset=False
        pg=rad(a,g,j,lo,hi);q=pg.copy();alph=[]
        for s,y,r in reversed(history):
            t=dot(q,s)*r;q-=t*y;alph.append(t)
        d=pre(q)*beta
        for (s,y,r),t in zip(history,reversed(alph)):d+=(t-dot(d,y)*r)*s
        if not tree:
            da,dw=split(d,j);da[:]=project(da,a)
        d=rad(a,d,j,lo,hi)
        if dot(g,d)<=0:
            history=[];d=rad(a,pre(pg),j,lo,hi)*.02
        da,dw=split(d,j);t=1.
        while True:
            x=a-t*da
            if not tree:x=unit(x)
            if box is not None:np.clip(x,lo,hi,out=x)
            b=w-t*dw;sf=vec(x-a,b-w)
            fv,gv,nxt=fg(x,b,tree,flat,pen);count+=1
            if np.isfinite(fv) and fv<=f+1.e-4*min(0.,dot(g,sf)):break
            t*=.25
            if t<1.e-13 or time.process_time()>=end or count>=limit:return a,w,count,acc
        acc+=1
        yf=gv-g
        if not tree:
            # Vector transport by orthogonal projection to the destination tangent spaces.
            for v in (sf,yf):
                part=split(v,j)[0];part[:]=project(part,x)
            # Old pairs are stored in the ambient space and projected on use at the two ends.
        prod=dot(sf,yf)
        if prod>1.e-12*np.linalg.norm(sf)*np.linalg.norm(yf) and prod>1e-25:
            history=(history+[(sf,yf,1/prod)])[-12:]
            beta=np.clip(prod/max(1e-30,dot(yf,pre(yf))),1.e-7,10.)
        a,w,f,g,state=x,b,fv,gv,nxt
    return a,w,count,acc
def adam(u,w,end):
    m=0.;v=0.;t=0;start=time.process_time();base=u.copy();w=w.copy()
    while time.process_time()<end:
        norms=np.linalg.norm(base,axis=1,keepdims=True)
        a=base/norms;_,g,_=fg(a,w)
        split(g,N)[0][:]/=norms
        t+=1;m=.9*m+.1*g;v=.999*v+.001*g*g
        adj=(1+np.cos(np.pi*(time.process_time()-start)/(end-start)))/2
        du,dw=split(adj*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1.e-9),N)
        base-=.008*du;w-=.004*dw
    return unit(base),w,t,t
def validate():
    u,w=start(42);T=Tree(u,w);a=T.encode(u);rng=np.random.default_rng(413)
    assert np.max(np.abs(T.decode(a)[0]-u))<1e-12
    h=rng.uniform(size=a.shape);out=[]
    for x,tree,flat,pen in [(u,None,None,None),(u,None,(2e-5,T.depth),None),(a,T,None,(h,64.,0.))]:
        f,g,state=fg(x,w,tree,flat,pen)
        d=unit(rng.standard_normal((1,len(g))))[0];du,dw=split(d,x.shape[1])
        fun=lambda t:fg(x+t*du if tree else unit(x+t*du),w+t*dw,tree,flat,pen)[0]
        fd=(fun(1.e-5)-fun(-1.e-5))/2.e-5
        K=metric(state,w,'schur',tree,pen,.0001)
        adj=abs(dot(g,K(d))-dot(K(g),d))
        out.append(dict(diff=abs(fd-dot(g,d)),sym=adj,positive=dot(g,K(g))))
        assert abs(fd-dot(g,d))<1.e-7 and adj<1.e-8 and dot(g,K(g))>0.
    w1=sweep(u,w)
    assert err(u,w1)<err(u,w)
    print(out,err(u,w),err(u,w1),peak(),flush=True)
    save('checks.json',dict(gradient=out,peak=peak()))
if __name__=='__main__':validate()
