"""Controlled cold starts and tied, short-horizon fitting on the real 76-orbital problem.
One host thread, no prefit inputs. Projectors and adjoints are gathered/scattered by physical ID.
Uses the orbital row quartic of Neon's 05 script. Both polar and plain controls use equal grouping and ray selection."""
from quot2 import *
from geometry import loss,rows,decode,encode
from scipy.linalg import eigh
from time import perf_counter
def pc(M,k):
    d=np.diag(M).copy()
    L=np.zeros((len(d),k),order='F')
    for s in range(k):
        a=d.argmax()
        assert d[a]>1e-12
        z=M[:,a].copy()
        if s:z-=L[:,:s]@L[a,:s]
        z/=np.sqrt(d[a]);L[:,s]=z;d-=z*z
    return L
def quart(L,steps=20):
    k=L.shape[1]; b=np.zeros((n,len(i)))
    b[i,np.arange(len(i))]=.5;b[j,np.arange(len(i))]+=.5
    R=np.linalg.qr(np.random.default_rng(123).normal(size=(k,k)))[0]
    prev=0.
    for _ in range(steps):
        Y=L@R;D=b@(Y*Y)
        val=np.sum(D*D)
        assert val>=prev-1e-9;prev=val
        u,s,v=np.linalg.svd(L.T@(Y*(b.T@D)),full_matrices=False)
        R=u@v
    print('orthogonality_F',np.linalg.norm(R.T@R-np.eye(k)),flush=True)
    return L@R
def control_rays(L,r,c):
    prof=np.empty((r*c,n));norm=np.linalg.norm(L,axis=0)
    vals=[];vecs=[];r99=[]
    for k in range(r*c):
        t=unpack(L[:,k])
        prof[k]=(t*t).sum(axis=1)
        vals0,vecs0=np.linalg.eigh(t)
        z=np.argsort(abs(vals0))[::-1]
        r99.append(1+np.searchsorted(np.cumsum(vals0[z]**2),.99*norm[k]**2))
        vals.append(abs(vals0[z[:18]]));vecs.append(vecs0[:,z[:18]].T)
    print('full r99 and every 4th',np.mean(r99),np.mean(r99[::4]),flush=True)
    prof/=np.linalg.norm(prof,axis=1,keepdims=True)
    seeds=[norm.argmax()]
    for _ in range(r-1):
        p=(1-(prof@prof[seeds].T).max(1))*norm;p[seeds]=-1
        seeds.append(p.argmax())
    centers=prof[seeds]
    for _ in range(12):
        sim=prof@centers.T
        wt=norm*(-np.diff(np.sort(sim,axis=1)[:,-2:],axis=1).ravel())
        gs=[[] for _ in range(r)]
        for t in np.argsort(wt):
            for m in np.argsort(-sim[t]):
                if len(gs[m])<c:
                    gs[m].append(t);break
        centers=np.array([norm[g]@prof[g] for g in gs])
        centers/=np.linalg.norm(centers,axis=1,keepdims=True)
    vals,vecs=np.array(vals),np.array(vecs)
    pool=[];rng=np.random.default_rng(8731)
    for g in gs:
        v=vecs[g].reshape(-1,n)
        choices=[]
        for a in np.argsort(-vals[g].ravel()):
            if choices and np.max(np.abs(v[choices]@v[a]))>.96:continue
            choices.append(a)
            if len(choices)==127:break
        U=v[choices]
        if len(choices)<127:
            extra=rng.standard_normal((127-len(choices),n))
            U=np.vstack([U,extra/np.linalg.norm(extra,axis=1)[:,None]])
        pool.append(U)
    return np.array(gs),np.stack(pool),centers@centers.T
def init(L,control,ids):
    gs,pool,sim=control
    R,B=ids.shape; N=ids.max()+1
    # Round-robin ownership. Private slots first, then favor shared slots serving related factors.
    U=np.zeros((N,n))
    live=[set(k.tolist())-{-1} for k in ids]
    which=[[] for _ in range(N)]
    for g,line in enumerate(live):
        for s in line:which[s].append(g)
    costs=[{s:(len(which[s]),-sum(sim[g,t] for t in which[s]),s) for s in row} for g,row in enumerate(live)]
    for m in range(127):
        for g in range(R):
            if not live[g]:continue
            s=min(live[g],key=costs[g].get)
            U[s]=pool[g,m]
            for t in which[s]:live[t].remove(s)
    assert (np.linalg.norm(U,axis=1)>.99999).all()
    w=np.zeros((R,B,gs.shape[1]))
    for g in range(R):
        good=ids[g]>=0
        P=rows(U[ids[g,good]])
        w[g,good]=np.linalg.solve(P@P.T+1e-4*np.eye(len(P)),P@L[:,gs[g]])
    return U,w
def evaluate(U,w,ids,M):
    Y=np.concatenate([a.T@rows(U[idx]) for a,idx in zip(w,ids)])
    return loss(Y,M)
def warmup(U,w,ids,L,steps):
    # Optimize truncated Gram. Report full raw error outside this function.
    R,B,C=w.shape
    L=L.astype(np.float32);U=U.astype(np.float32);w=w.astype(np.float32)
    f=mult.astype(np.float32)
    V=[U,w]
    m=[np.zeros_like(x) for x in V];v=[np.zeros_like(x) for x in V]
    P=np.empty((R,B,len(i)),np.float32)
    Q=np.empty((B,n,n),np.float32)
    dU=np.empty_like(U)
    for k in range(1,steps+1):
        for g in range(R):
            pr=U[ids[g]]
            P[g]=(pr[:,i]*pr[:,j])*f
        Y=(w.transpose(0,2,1)@P).reshape(R*C,-1)
        H=((Y@Y.T)@Y-(Y@L)@L.T).reshape(R,C,-1)
        dw=P@H.transpose(0,2,1);dw[ids<0]=0
        dU.fill(0)
        for g in range(R):
            z=(w[g]@H[g])/f
            Q[:,i,j]=Q[:,j,i]=z
            valid=ids[g]>=0
            dU[ids[g,valid]]+=(2*(Q@U[ids[g],:,None])[:,:,0])[valid] # no repeated live ID inside a group
        dU-=(U*dU).sum(1,keepdims=True)*U
        for a,(d,lr) in enumerate(((dU,.008),(dw,.004))):
            m[a]=.9*m[a]+.1*d;v[a]=.999*v[a]+.001*d*d
            rate=lr*(.55+.45*math.cos(math.pi*(k-1)/steps))
            V[a]-=rate*(m[a]/(1-.9**k))/(np.sqrt(v[a]/(1-.999**k))+1e-8)
        U/=np.linalg.norm(U,axis=1)[:,None]
        w[ids<0]=0
    U=U.astype(float);U/=np.linalg.norm(U,axis=1)[:,None]
    return U,w.astype(float)
def compact(R,ks,extra=None):
    if not ks:return np.arange(R*127).reshape(R,127)
    z=chart(R,ks,extra);free=np.setdiff1d(z,z[:76])
    inv=np.full(z.max()+1,-1);inv[free]=np.arange(len(free))
    return inv[z[76:]].reshape(R,127)
def run(M,model,steps):
    r,c,sets=model
    k=r*c
    d,S=eigh(M,subset_by_index=(len(i)-k,len(i)-1),driver='evr',check_finite=False)
    S*=np.sqrt(d);S=S[:,::-1].copy()
    for name in ['eigen','polar','chol']:
        L=S if name=='eigen' else quart(S) if name=='polar' else pc(M,k)
        control=control_rays(L,r,c)
        for label,idx in sets:
            U,w=init(L,control,idx)
            e0=evaluate(U,w,idx,M)
            U,w=warmup(U,w,idx,S,steps)
            e=evaluate(U,w,idx,M)
            print('r c layout n seed steps initial final time',r,c,label,len(U),name,steps,round(e0,7),round(e,7),round(perf_counter()-start,1),flush=True);peak()
        del L,control
if __name__=='__main__':
    start=perf_counter()
    M,A,g0=raw()
    models=[
        (13,32,[('q10',compact(13,(1856,))),('full',compact(13,()))]),
        (9,45,[('full',compact(9,()))]),
        (26,16,[('lin',compact(26,(1680,2112))),('quad',compact(26,(766,3456),(4,25,24)))]),
    ]
    for r in models:
        if str(r[0]) in sys.argv[2:] or len(sys.argv)<3:run(M,r,int(sys.argv[1]) if len(sys.argv)>1 else 24)
