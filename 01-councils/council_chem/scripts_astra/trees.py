"""Fixed-coefficient cold controls for orbital ordering, tree topology, six/seven bits."""
from geometry import *
def split(ids):
    if len(ids)==1:return []
    k=len(ids)//2
    return [(ids[0],ids[k])]+split(ids[:k])+split(ids[k:])
def controls(p,t,M):
    z=np.load(p)
    v=z['V'].reshape(-1,n)
    v=v/np.linalg.norm(v,axis=1)[:,None]
    w=z['W']
    E=np.load(t)['tree_edges'].astype(int)
    rng=np.random.default_rng(8731)
    ids=np.arange(n)
    trials=[('fit',E), ('balanced',np.array(split(ids))),('path',np.array(list(zip(ids[:-1],ids[1:]))))]
    for _ in range(3):
        a=np.r_[0,rng.permutation(ids[1:])]
        trials.append(('relabeled',a[E]))
    for tag,e in trials:
        theta=encode(v,e)
        d=decode(theta/(np.pi/64),e)
        assert np.max(np.abs(v-d))<1e-12
        val=[]
        for b in (7,6):
            q=np.rint(theta*((1<<(b-1))/np.pi)).astype(int)%(1<<b)
            val.append(loss(build(decode(q,e,b),w),M))
        print(p.name,tag,*val,flush=True)
if __name__=='__main__':
    M,A,g0=raw()
    controls(b7/'b7seed.npz',b7/'q7tight-measured.npz',M)
    controls(w12/'s13_127_33d1.npz',w12/'d13c32joint.npz',M)
    peak()
