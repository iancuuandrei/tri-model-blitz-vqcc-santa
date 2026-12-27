# SPDX-License-Identifier: Apache-2.0
"""Rows forbidding a carry flip impose homogeneous linear constraints on its parity."""
from last_row import *
def kernel(eq,n):
    rows=[int(v) for v in eq]
    pivots=[]
    for j in range(n):
        k=next((k for k in range(len(pivots),len(rows)) if (rows[k]>>j)&1),None)
        if k is None: continue
        p=len(pivots)
        rows[k],rows[p]=rows[p],rows[k]
        for i in range(len(rows)):
            if i!=p and rows[i]>>j&1: rows[i]^=rows[p]
        pivots.append(j)
    return [(1<<i)|sum(((rows[r]>>i)&1)<<col for r,col in enumerate(pivots)) for i in range(n) if i not in pivots]
def main():
    z=np.load(folder/'features.npz'); other=np.load(folder/'counter.npz')
    q=np.load(folder/'cut.npy')
    wires=[i for i in range(len(q)) if q[i].any() and i!=29]+[-1]
    tol=z['tol']; a,e=z['a'],z['err']
    m,b=other['a'],other['err']
    d=np.array(json.loads((folder/'lp.json').read_text())['fit']['delta'],np.int64)
    p0=tol-np.abs(e+np.einsum('ij,i->j',a,d,dtype=np.int64))
    p1=tol-np.abs(b+np.einsum('ij,i->j',m,d,dtype=np.int64))
    idx=np.argsort(p1)[:4096]
    mat=np.array([np.ones(len(idx),np.uint64) if i<0 else (q[i][idx//64]>>(idx%64).astype(np.uint64))&1 for i in wires])
    eq=(mat.T @ (np.uint64(1)<<np.arange(len(wires),dtype=np.uint64)))
    print('near active',[(int(i+1),int(p0[i]),int(p1[i])) for i in np.where(p0<38906800)[0]],flush=True)
    records=[]
    for limit in [40000000,0,-50000000,-100000000,-200000000,-400000000,-600000000,-1200000000,-5000000000,-1000000000000]:
        n=int(np.sum(p1<limit))
        ker=kernel(eq[:n],len(wires))
        print(limit,n,len(ker),flush=True)
        if len(ker)>11:break
        span=[0]
        for v in ker: span+=[s^v for s in span]
        active=np.unique(np.r_[z['cuts'],idx[:200],np.argpartition(p0,400)[:400]])
        mat=np.array([np.ones(len(active),np.uint64) if i<0 else (q[i][active//64]>>(active%64).astype(np.uint64))&1 for i in wires])
        keys=mat.T @ (np.uint64(1)<<np.arange(len(wires),dtype=np.uint64))
        for v in span[1:]:
            if any(r['mask']==v for r in records): continue
            choose=(np.bitwise_count(keys&np.uint64(v))%2).astype(bool)
            aa=np.where(choose,m[:,active],a[:,active])
            ee=np.where(choose,b[active],e[active])
            upper=solve_slice(aa,ee,tol[active]) if np.max(np.abs(ee))<2**44 else -1e15
            rec=dict(mask=v,wires=[i for j,i in enumerate(wires) if v>>j&1],upper=upper)
            records.append(rec)
            if upper<38906800:continue
            bits=np.bitwise_xor.reduce([q[i] for i in rec['wires'] if i>=0],axis=0)
            full=B.unpack_bits(bits,B.MAX_X)^(-1 in rec['wires'])
            aa=np.where(full,m,a); ee=np.where(full,b,e)
            if np.max(np.abs(ee))>2**44:continue
            r,_=fit(aa,ee,tol,seed=active,stop_if_infeasible=True)
            print('trial',rec,r,flush=True)
            rec['fit']=r
        if records: print('front',len(records),max(r['upper'] for r in records),flush=True)
    (folder/'parity_subspace.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':main()
