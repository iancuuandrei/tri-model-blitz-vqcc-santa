# SPDX-License-Identifier: Apache-2.0
"""Sparse correction on the first 76 rows with arbitrary LSB payloads.
Move the tied bits to the top of the 4-bit low bank, then recover the physical wires.
"""
from frontier import *

def anf_cols(v):
    x=v.copy()
    for i in [1,2,4,8]:
        sel=np.arange(16)[np.arange(16)&i!=0];x[sel]^=x[sel^i]
    return x
def sparse80(prev,post,t,b,seed=80):
    n,j=prev.shape;H=(n+15)//16;mask=np.uint64(msb_mask(j,b))
    a=np.arange(16);rot=(a>> (4-t))|((a<<t)&15)
    G=(prev>>6)^((prev>>5)&1)
    assert np.array_equal(G,(post>>6)^((post>>5)&1))
    assert np.array_equal(G,G[::16][np.arange(n)//16])
    v=payload(prev)^payload(post)
    V=np.zeros((H,16),'u8');V.ravel()[:n]=v
    if n%16:V[-1,n%16:]=V[0,n%16:]^V[-1,0]^V[0,0]
    V=V[:,rot]
    core=(V&~mask)|(V[:,a%(16>>t)]&mask)
    R=V^core
    assert not np.any(R[5:-1])
    # The only nonzero legal correction support is the first 76 addresses.
    assert not np.any(R[:,np.argsort(rot)].ravel()[76:n])
    lo,hi,X,idx,fan,L=decompose(core,16,j)
    groups,method=two_blocks(X,fan,seed,0)
    lo=lo^R[0]
    Y=[packed((a&k)==k) for k in range(16)]
    count=0
    for h in range(5):
        hmask=1<<h if h else (1<<H)-2
        col=anf_cols(R[h]);assert col[0]==0
        for g,ids in enumerate([range(1,9),range(9,16)]):
            base={};ys=[];ss=[]
            for l in ids:
                s=int(col[l]);z=solve(base,s)
                if z is None:
                    z=1<<len(ss);add(base,s,z);ss.append(s);ys.append(0)
                for k in bits(z):ys[k]^=Y[l]
            groups[g][:0]=[(s,y,0,hmask,0) for s,y in zip(ss,ys)]
            count+=len(ss)
    lo,hi=bilinear(lo,hi,sum(groups,[]),j)
    cb=BankBuilder(n,j,16,G[::16],np.arange(H),0,0,seed,True)
    cb.compile(groups,lo,hi)
    # Low address wire i of the rotated circuit is physical wire (i+t) mod 4.
    def remap(g):
        name,*q=g
        stop=len(q)-int(name in ('Z','CZ','HMR','NEG'))
        return (name,)+tuple((int(v)+t)%4 if k<stop and v<4 else v for k,v in enumerate(q))
    ops=[remap(g) for g in cb.ops]
    m,l=modes(prev,post)
    return ops,dict(A=n,J=j,m=m,L=l,H=H,low=cb.low_cost,high=cb.high_cost,
        writes=sum(map(len,groups)),ccx=cb.cc,solver='sparse'+str(count)+'+'+method,
        phase_writes='+'.join(str(len(s)) for s in groups),virtual_low=16,exempt_banks=5,
        evictions=cb.ev,gauge_controls=j,seed=seed)
def improve(n,j,m,t,ex,b,c):
    tag=f'{n}_{j}_m{m}_t{t}_e{int(ex)}_b{b}_c{c}'
    old=Path('results/loader_'+tag+'.json')
    prev,post=fixture80(n,j,m,t,ex,b,c)
    ops,s=sparse80(prev,post,t,b)
    info=json.loads(old.read_text())
    r=record('sparse_'+tag,ops,prev,post,dict(info,**s))
    save('results/sparse_'+tag+'.json',r)
    print(tag,info['ccx'],r['ccx'],r['solver'],flush=True)
    return r
if __name__=='__main__':
    for args in configs():
        if args[5]!=6:improve(*args)
    check()
