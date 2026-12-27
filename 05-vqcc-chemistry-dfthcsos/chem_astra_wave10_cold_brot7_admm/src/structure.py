# SPDX-License-Identifier: Apache-2.0
"""Local subtree rearrangements using estimated conditional row curvature."""
from topology import *
from dual import pack
def leverage(U,W,ridge=.001):
    V=U.reshape(-1,n)
    Y=makeY(U,W).reshape(len(W),W.shape[-1],-1)
    A=(W@Y).reshape(len(V),-1)
    K=(A@A.T)*(V@V.T)
    diag=K.diagonal().copy()
    K.flat[::len(V)+1]+=ridge*(diag+.005*diag.mean())
    var=1./np.linalg.inv(K).diagonal()
    return var,diag
def split_tree(node):
    if isinstance(node,(int,np.integer)):return {int(node)},int(node)
    a,l=split_tree(node[0]);b,r=split_tree(node[1])
    if 0 in b or (0 not in a and len(b)>len(a)):a,b,l,r=b,a,r,l
    return a|b,(l,r)
def anneal(src,dst,seed=713,steps=7000):
    z=np.load(src+'.npz');U=z['V'];W=z['W']
    M=np.load('reference.npz')
    H=M['a'];D=pack(np.load('density.npy'))
    Y=makeY(U,W);d,B=np.linalg.eigh(H+unpack((Y@D)@Y))
    V=U.reshape(-1,n)
    var,diag=leverage(U,W)
    wt=var**.68*diag**.24
    tree=greedy(V,wt,'relative',7)
    weights=np.r_[.94*wt/wt.sum(),.06*d**2/(d@d)]
    data=np.vstack([V,B.T])
    # Each internal vertex owns the incoming mass and local angular cost.
    N=2*n-1
    child=[None]*N
    parent=np.full(N,-1,int)
    nxt=n
    def add(x):
        nonlocal nxt
        if isinstance(x,(int,np.integer)):return int(x)
        l=add(x[0]);r=add(x[1])
        k=nxt;nxt+=1
        child[k]=[l,r];parent[l]=parent[r]=k
        return k
    root=add(tree)
    mass=np.zeros((N,len(data)))
    mass[:n]=np.abs(data.T)
    cost=np.zeros(N)
    height=np.zeros(N,int)
    def update(k):
        l,r=child[k]
        x=mass[l];y=mass[r]
        h=x*x+y*y
        mass[k]=np.sqrt(h)
        a=np.arctan2(y,x)*(64/np.pi)
        # Integrate a small near-grid uncertainty before pricing this merge.
        cost[k]=weights@(h*((a-np.rint(a))**2+.010))
        height[k]=1+max(height[l],height[r])
    for k in range(n,N):update(k)
    def unfold(k):return k if k<n else tuple(unfold(m) for m in child[k])
    def info():
        E=as_edges(split_tree(unfold(root))[1])
        depth=np.zeros(n,int)
        for p,q in E:depth[q]=depth[p]+1
        return E,int(depth.max()),float(depth.mean()),n-len(set(E[:,0]))
    def chain(i):
        seq=[]
        while parent[i]!=-1:
            i=parent[i];seq.append(i)
        return seq
    rng=np.random.default_rng(seed)
    obj=cost.sum()
    best=np.inf
    chosen=None
    for it in range(steps):
        l=int(rng.integers(N-1))
        if rng.random()<.54 and parent[l]!=root:
            u=parent[l];r=next(x for x in child[parent[u]] if x!=u)
        else:r=int(rng.integers(N-1))
        if l==r or parent[l]==parent[r]:continue
        L=chain(l);R=chain(r)
        if l in R or r in L:continue
        while len(L)>1 and len(R)>1 and L[-2]==R[-2]:L.pop();R.pop()
        todo=L[:-1]+R
        a,b=parent[l],parent[r];i0,j0=child[a].index(l),child[b].index(r)
        old=cost[todo].copy()
        hh=height[todo].copy();prior=mass[todo].copy()
        child[a][i0],child[b][j0]=r,l
        parent[l],parent[r]=b,a
        for k in todo:update(k)
        delta=cost[todo].sum()-old.sum()
        temp=.003*(1-it/steps)**2+1.e-7
        if height[todo[-1]]<=14 and (delta<0 or rng.random()<np.exp(-delta/temp)):
            obj+=delta
            if obj<best:
                E,dmax,davg,leaves=info()
                if dmax<=6 and davg<=3. and leaves>=43:
                    best=obj;chosen=E
                    print('best',it,best,dmax,davg,leaves,flush=True)
        else:
            child[a][i0],child[b][j0]=l,r
            parent[l],parent[r]=a,b
            cost[todo]=old;height[todo]=hh;mass[todo]=prior
    assert chosen is not None
    q=discrete(U,chosen)
    P=makeY(decode_on(q,chosen),W)
    print('RESULT',src,dst,'nearest',np.linalg.norm(P.T@P-M['v'])*1000,'expected',best,flush=True)
    np.save(dst+'.npy',chosen)
if __name__=='__main__':anneal(*sys.argv[1:3],*map(int,sys.argv[3:]))
