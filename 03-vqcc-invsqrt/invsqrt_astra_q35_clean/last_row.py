# SPDX-License-Identifier: Apache-2.0
"""Counterfactual evaluation of a last-row carry and affine alternatives."""
from carry_lab import *
from basis_search import solve_slice
from itertools import combinations
folder=ROOT/'analysis/carry5280'
def generate():
    ops,hdr,xq=B.parse_kmx(ROOT/'analysis/cap39.kmx')
    s=B.BitSim(ops,num_qubits=40,x_qubits=xq)
    s.run(stop=5280)
    live={i:v for i,v in enumerate(s.q) if v.any()}
    print('live',list(live),flush=True)
    np.save(folder/'cut.npy',s.q)
    p=carry_variant(5280,True)
    ops,hdr,xq=B.parse_kmx(p)
    inds=[i for i,o in enumerate(ops) if o.code==B.C_ZPOW and o.angle%(1<<61)]
    a=np.empty((len(inds),B.MAX_X),dtype=np.int8)
    def capture(i,s):
        a[inds.index(i)]=B.unpack_bits(s.q[ops[i].q[0]],s.n)
    s.ops=ops
    s.run(stop=inds[-1]+1,snaps=inds,on_snap=capture)
    target,tol=B.invsqrt_reference()
    err=(s.phase_units()-target).view(np.int64)
    print('overflow',int((np.abs(err)>1<<43).sum()),'errmax',int(np.abs(err).max()),flush=True)
    np.savez(folder/'counter.npz',a=a,err=err)

def search():
    if not (folder/'counter.npz').exists(): generate()
    z=np.load(folder/'features.npz')
    other=np.load(folder/'counter.npz')
    masks=np.load(folder/'cut.npy')
    m0,e0,tol=z['a'],z['err'],z['tol']
    m1,e1=other['a'],other['err']
    m=m1-m0
    d=json.loads((folder/'lp.json').read_text())
    dt=np.array(d['fit']['delta'],np.int64)
    u0=e0+np.einsum('ij,i->j',m0,dt,dtype=np.int64)
    u1=e1+np.einsum('ij,i->j',m1,dt,dtype=np.int64)
    p0=tol-np.abs(u0)
    p1=tol-np.abs(u1)
    print('opposite passed',int((p1>0).sum()),'fail',int((p1<=0).sum()),'upper at current angles',int(np.maximum(p0,p1).min()),flush=True)
    w0=np.argpartition(p0,499)[:500]
    w1=np.argpartition(p1,499)[:500]
    ws=np.unique(np.r_[w0,w1,z['cuts']])
    X=np.unpackbits(masks.view(np.uint8),axis=1,bitorder='little')[:,ws]
    allowed=[i for i,x in enumerate(X) if x.any() and i!=29]
    # parity of unchanged live wires, XORed into the mapped carry
    cand=[]
    for n in range(1,4):
        for subset in combinations(allowed,n):
            v=np.bitwise_xor.reduce(X[list(subset)],axis=0).astype(bool)
            if not v.any(): continue
            margins=np.where(v,p1[ws],p0[ws])
            cand.append((int(margins.min()),int((margins<0).sum()),subset))
    cand.sort(key=lambda t:(-t[0],t[1],t[2]))
    print('top',cand[:10],flush=True)
    with (folder/'alternative_screen.json').open('w') as f: json.dump(cand,f)
    best=38906787
    for low,fail,key in cand[:45]:
        if low < -200000000: break
        v=np.bitwise_xor.reduce(X[list(key)],axis=0).astype(bool)
        a=m0[:,ws]+m[:,ws]*v
        e=np.where(v,e1[ws],e0[ws])
        upper=solve_slice(a,e,tol[ws])
        if upper<best+5: continue
        vt=B.unpack_bits(np.bitwise_xor.reduce(masks[list(key)],axis=0),B.MAX_X)
        a=m0+m*vt
        e=np.where(vt,e1,e0)
        if np.max(np.abs(e))>1<<45: continue
        worst=np.argpartition(tol-np.abs(e),512)[:512]
        sel=np.unique(np.r_[ws,worst])
        if solve_slice(a[:,sel],e[sel],tol[sel])<best+5: continue
        res,_=fit(a,e,tol,seed=sel,stop_if_infeasible=True)
        if res.get('margin',-1)>best:
            best=res['margin']
            print('record',key,res,flush=True)
            (folder/'carry_solution.json').write_text(json.dumps(dict(wires=key,fit=res),indent=2))
    print('best',best,flush=True)
if __name__=='__main__':search()
