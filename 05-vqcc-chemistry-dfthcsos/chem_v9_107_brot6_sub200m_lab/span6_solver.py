# SPDX-License-Identifier: Apache-2.0
from lab import *
lib=ct.CDLL(str(ROOT/'givens.dll'))
opt=lib.optimize
opt.argtypes=[ct.c_int]*3+[ct.c_void_p]*6
blas=ct.CDLL(glob.glob(np.__path__[0]+'.libs/*blas*.dll')[0])
ger=blas.scipy_cblas_dger64_
ger.argtypes=[ct.c_int,ct.c_int64,ct.c_int64,ct.c_double,ct.c_void_p,ct.c_int64,ct.c_void_p,ct.c_int64,ct.c_void_p,ct.c_int64]
def rank1(a,x,y,f=-1.):
    assert a.flags.c_contiguous and x.flags.c_contiguous and y.flags.c_contiguous
    ger(101,*a.shape,f,x.ctypes.data,1,y.ctypes.data,1,a.ctypes.data,a.shape[1])
def solve(e,A,v=None,w=None,bits=6,sweeps=5,ab=1):
    w=np.zeros(75,np.int32) if w is None else w.astype(np.int32)
    u=np.empty(N)
    if v is not None:v=np.ascontiguousarray(v)
    assert e.dtype==np.int32 and e.flags.c_contiguous and A.flags.c_contiguous
    edits=opt(bits,sweeps,ab,e.ctypes.data,A.ctypes.data,None,None if v is None else v.ctypes.data,w.ctypes.data,u.ctypes.data)
    return w,u,edits
def encode(e,U,bits=6):
    v=U.copy();W=np.empty((len(U),75),np.uint8)
    for k in range(74,-1,-1):
        a,b=e[k];x=v[:,a];y=v[:,b]
        t=np.rint(np.arctan2(y,x)*(2**(bits-1)/np.pi)).astype(np.int32)%(1<<(bits-1))
        W[:,k]=t
        z=t*(np.pi/2**(bits-1))
        v[:,a]=x*np.cos(z)+y*np.sin(z)
    return W,v[:,0]
def decode(e,w,bits=6):
    u=np.zeros((len(w),76));u[:,0]=1.
    for k,(a,b) in enumerate(e):
        z=w[:,k]*(np.pi/2**(bits-1));u[:,b]=u[:,a]*np.sin(z);u[:,a]*=np.cos(z)
    return u
def canon(e,u,bits):
    w,_=encode(e,u,bits);v=decode(e,w,bits)
    assert np.max(abs(abs(np.einsum('ij,ij->i',u,v))-1))<2e-11
    return w
def make_trees():
    D=240;E=np.load('evals.npy')[:D]
    H=unpack(np.load('modes.npy',mmap_mode='r')[:D])
    d,V=np.linalg.eigh(H);wt=(E[:,None]*d)**2
    U=V.transpose(0,2,1).reshape(-1,N)
    wt=wt.ravel(); ix=np.argsort(-wt)[:3072];U=U[ix];wt=wt[ix]
    v2=U**2
    norm=wt@v2
    graph=(v2.T*wt)@v2
    exch=np.einsum('i,ijk->jk',E**2,H**2)
    def balanced(order):
        if len(order)==1:return []
        m=len(order)//2
        return [(order[0],order[m])]+balanced(order[:m])+balanced(order[m:])
    def cluster(g,pen):
        clusters=[[i] for i in range(N)];L=[]
        scores=g.copy()
        for k in range(75):
            a=scores.diagonal()**.5
            z=scores/(a[:,None]*a[None,:]+1.e-30)
            h=np.array(list(map(len,clusters)))
            z/=((h[:,None]+h[None,:])**pen)
            np.fill_diagonal(z,-np.inf)
            i,j=sorted(np.unravel_index(np.argmax(z),z.shape))
            L.append((clusters[i][0],clusters[j][0]))
            clusters[i].extend(clusters.pop(j))
            scores[i]+=scores[j];scores[:,i]+=scores[:,j]
            scores=np.delete(np.delete(scores,j,0),j,1)
        return L[::-1]
    def comb(o):return list(zip(o,o[1:]))
    base=list(range(N))
    pivot=[0]+list(np.argsort(-norm[1:])+1)
    trees={'star':[(0,i) for i in base[1:]],'comb':comb(base),'pivoted':comb(pivot),
           'balanced':balanced(base),'balanced_pivot':balanced(pivot),
           'exchange':cluster(exch,.2),'joint':cluster(graph,.15),'joint_deep':cluster(graph,.01)}
    def obj(e,u,wt):
        _,dot=encode(e,u);return float(wt@(2*(1-dot*dot))/wt.sum())
    record={k:obj(e,U,wt) for k,e in trees.items()}
    key=min(record,key=record.get);e=np.array(trees[key],np.int32);log(record,key)
    rng=np.random.default_rng(107);tr=obj(e,U[:768],wt[:768])
    for step in range(240):
        i,j=rng.choice(np.arange(1,N),2,replace=False)
        ee=np.where(e==i,j,np.where(e==j,i,e)).astype(np.int32)
        new=obj(ee,U[:768],wt[:768])
        if new<tr:e=ee;tr=new
    trees['refined']=e.tolist();record['refined']=obj(e,U,wt)
    key=min(record,key=record.get)
    log(key,record[key])
    save('trees.json',dict(edges={k:np.asarray(t).tolist() for k,t in trees.items()},loss=record,selected=key,weight_fraction=float(wt.sum()/np.sum(E**2)),peak_bytes=peak()))
def edges(key):
    a=json.loads(Path('trees.json').read_text())
    return np.array(a['edges'][a['selected'] if key=='best' else key],np.int32)
def modes(k):return np.load('modes.npy',mmap_mode='r')[:k]*np.load('evals.npy')[:k,None]
sizes=[400,800,1116,1143,1316,1397,1425,1512,1764,1905,1920]
def omp(name='omp',key='best',bits=6,D=1920,steps=0,K=432):
    e=edges(key)
    Z=modes(K);sq=np.einsum('ij,ij->i',Z,Z)
    Q=np.empty((D,P));U=np.zeros((D,N));nedit=0;events=[]
    for i in range(D):
        j=int(np.argmax(sq));r=Z[j]
        for _ in range(steps):
            r=(Z@r)@Z;r/=np.linalg.norm(r)
        H=unpack(r);a,v=np.linalg.eigh(H)
        w,u,edits=solve(e,H,v[:,np.argmax(abs(a))],bits=bits)
        nedit+=edits
        U[i]=u;p=u[I]*u[J]*S
        q=p-(Q[:i]@p)@Q[:i] if i else p
        n=np.linalg.norm(q)
        if n<1.e-6:raise RuntimeError(('dependent',i,n))
        if n<.1:q-=(Q[:i]@q)@Q[:i]
        q/=np.linalg.norm(q)
        Q[i]=q
        x=Z@q;rank1(Z,x,q);sq-=x*x
        if i+1 in sizes or i==D-1:
            val=float(np.linalg.norm(Z)*1e3)
            log(name,i+1,'truncated one-sided',val,'edits',nedit)
            events.append([i+1,val,nedit])
            np.savez(name+'.npz',tree_edges=e,words2=canon(e,U[:i+1],bits),bits=bits)
            save(name+'.json',dict(method='OMP',K=K,power=steps,tree=key,bits=bits,log=events,peak_bytes=peak()))
def check():
    rng=np.random.default_rng(1)
    A=rng.normal(size=(5,13));x=rng.normal(size=5);y=rng.normal(size=13);z=A-np.outer(x,y);rank1(A,x,y);assert np.allclose(A,z)
    for k in ('best','star','comb'):
        e=edges(k);A=rng.normal(size=(76,76));A+=A.T
        w,u,edits=solve(e,A,rng.normal(size=N),sweeps=0)
        orig=abs(u@A@u)
        w,u,edits=solve(e,A,w=w,sweeps=20)
        a=np.tile(w,(75,64,1)); a[np.arange(75),:,np.arange(75)]=np.arange(64)
        T=decode(e,a.reshape(-1,75));best=np.max(abs(np.einsum('ij,ij->i',T@A,T)))
        log('cd test',k,orig,abs(u@A@u),best)
        assert abs(best-abs(u@A@u))<1.e-10 and best>=orig-1.e-10
        canon(e,u[None,:],6)
if __name__=='__main__':
    if sys.argv[1]=='start':make_trees();check();omp()
    elif sys.argv[1]=='omp':omp(*sys.argv[2:4],*map(int,sys.argv[4:]))
    elif sys.argv[1]=='check':check()
    else:raise ValueError(sys.argv)

