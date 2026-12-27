# SPDX-License-Identifier: Apache-2.0
"""Shared numerical and provenance helpers for the cold experiments."""
from whiten import *
from solve import solver
from offset import signed_offsets
from refine import correct, metrics, offsets
from topology import as_edges, greedy
from hashlib import sha256
import gc
unit=np.pi/64.
def init():
    t.manual_seed(8731)
    t.use_deterministic_algorithms(True)
    t.backends.cuda.matmul.allow_tf32=False
    t.cuda.set_per_process_memory_fraction(.52)
    print('GPU',t.cuda.get_device_name(),t.__version__,t.cuda.mem_get_info(),flush=True)
def clear():
    gc.collect()
    t.cuda.empty_cache()
    print('peak reserved',t.cuda.max_memory_reserved(),flush=True)
def reference():
    with np.load('reference.npz',allow_pickle=False) as f:
        return f['v'],f['a'],float(f['g0']),pack(np.load('density.npy'))
def tree_info(e):
    depth=np.zeros(n,int)
    assert e.shape==(n-1,2)
    pop={0}
    for p,q in e:
        assert int(p) in pop and int(q) not in pop
        depth[q]=depth[p]+1
        pop.add(int(q))
    return dict(max_depth=int(depth.max()),mean_depth=float(depth.mean()),leaves=n-len(np.unique(e[:,0])))
def hub(U,W,mode='hub'):
    V=U.reshape(-1,n)
    mu=np.linalg.norm(W@makeY(U,W).reshape(len(U),W.shape[-1],-1),axis=2).ravel()
    tree=greedy(V,mu**1.8,('relative' if mode=='hub' else mode),7)
    # A split can carry either child on the parent orbital. Keep the deeper
    # or heavier subtree on the parent, subject to the label 0 constraint.
    weight=(mu**1.8)@V**2
    def merge(q):
        if isinstance(q,(np.integer,int)):return int(q),0,float(weight[q]),int(q),[]
        a,b=map(merge,q)
        if b[0]==0 or (a[0]!=0 and b[1:3]>a[1:3]):a,b=b,a
        return a[0],max(a[1],1+b[1]),a[2]+b[2],(a[3],b[3]),[a[0]]+a[4]+b[4]
    E=as_edges(merge(tree)[3] if mode=='hub' else tree)
    # Prioritize the highest-amplitude of the available splits.
    v=V.copy()
    amp=np.zeros(n-1)
    for k in range(n-2,-1,-1):
        p,q=E[k]
        v[:,p]=np.hypot(v[:,p],v[:,q])
        amp[k]=np.linalg.norm(mu*v[:,p])
    prev={0:-1};deps=[[] for _ in range(n)]
    for k,(p,q) in enumerate(E):
        deps[prev[p]].append(k);prev[p]=prev[q]=k
    avail=list(deps[-1]);ids=[]
    while avail:
        k=max(avail,key=lambda x:amp[x]);avail.remove(k)
        ids.append(k);avail.extend(deps[k])
    E=E[ids]
    print('tree',mode,tree_info(E),'amp',amp[ids][[0,12,24,48,-1]],flush=True)
    return E
def exact(q,W,E,M):
    assert q.dtype.kind in 'iu' and q.min()>=0 and q.max()<128
    U=decode_on(q,E)
    return calc(U,W,M)[0]*1000
def grid_save(tag,q,W,E,M,**extra):
    assert np.isfinite(W).all() and q.shape==(*W.shape[:2],75)
    e=exact(q,W,E,M)
    np.savez(tag+'.npz',angle_words=q,w=W,tree_edges=E,bits=7)
    h=sha256(Path(tag+'.npz').read_bytes()).hexdigest()
    d=dict(tag=tag,e2_mha=e,shape=W.shape,sha256=h,**tree_info(E),**extra)
    Path(tag+'.json').write_text(json.dumps(d,indent=2))
    print('GRID',tag,W.shape,e,h,flush=True)
    return e
def load_grid(tag):
    with np.load(tag+'.npz',allow_pickle=False) as f:
        q=f['angle_words'];E=f['tree_edges'];W=f['w']
        assert q.dtype.kind in 'iu' and q.min()>=0 and q.max()<128 and f['bits']==7
        return q,W,E
def sensitivity(U,W,E):
    A=encode_on(U,E)
    u=U.copy()
    ma=np.zeros_like(A)
    for k in range(n-2,-1,-1):
        p,q=E[k]
        u[...,p]=np.hypot(u[...,p],u[...,q])
        ma[...,k]=u[...,p]
    mu=np.linalg.norm(W@makeY(U,W).reshape(len(U),W.shape[-1],-1),axis=2)
    s=mu[...,None]*ma
    return s
if __name__=='__main__':
    M,A,G,D=reference()
    for tag in sys.argv[1:]:
        U,W=loadvw(tag)
        E=hub(U,W)
        s=sensitivity(U,W,E)
        print('sen',np.quantile(s,[0,.1,.3,.5,.75,.9,.95,.98,.99,.995,.999,.9999,1]))
        print('IPR',np.mean(1/np.sum(U**4,axis=2)),np.quantile(1/np.sum(U**4,axis=2),[.25,.5,.75]))
        q=np.rint(encode_on(U,E)/unit).astype(np.int64)%128
        grid_save('snap'+tag,q,W,E,M)
