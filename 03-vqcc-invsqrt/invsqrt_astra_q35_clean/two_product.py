# SPDX-License-Identifier: Apache-2.0
"""Search two-product formulas on compressed truth tables; simulation via qhdl."""
from quadratic import *
def masks(X,y):
    mask=(1<<len(y))-1
    cols=[int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little') for v in X]
    target=int.from_bytes(np.packbits(y,bitorder='little').tobytes(),'little')
    forms=[0]
    for v in cols:forms.extend([z^v for z in forms])
    return mask,cols,target,forms
def reducer(cols):
    pivot={}
    for x in cols:
        while x:
            k=x.bit_length()-1
            if k not in pivot:
                pivot[k]=x
                break
            x^=pivot[k]
    items=sorted(pivot.items(),reverse=True)
    def reduce(x):
        for k,r in items:
            if x>>k&1:x^=r
        return x
    return reduce
def two(X,y):
    mask,cols,target,forms=masks(X,y)
    base=[mask]+cols
    reduce=reducer(base)
    target0=reduce(target)
    prods={}
    for i,x in enumerate(forms[1:],1):
        for j in range(1,i):
            v=x&forms[j]
            z=reduce(v)
            if z and z not in prods:prods[z]=(i,j,v)
    for z,(i,j,v) in prods.items():
        if target0==z:
            return ['single',i,j,affine_space(base,v^target)[0]]
        if z^target0 in prods:
            k,l,b=prods[z^target0]
            return ['parallel',i,j,k,l,affine_space(base,v^b^target)[0]]
    # f = affine + g * (B + d) + A * B, g=C*D. Quotient by A*B and affine.
    for k,b in enumerate(forms[1:],1):
        cc=base+[x&b for x in cols]
        red=reducer(cc)
        tgt=red(target)
        for i,j,v in prods.values():
            if red(v&b)==tgt or red(v&(mask^b))==tgt:
                r,_=affine_space(cc+[v],target^(v&b))
                if r is not None:return ['chain',i,j,k,r]
def sign_table(s,i,j,w,t):
    s.run(stop=i)
    old=s.q.copy()
    s.run(stop=j)
    assert all(not np.any(s.q[a]^old[a]) for a in w)
    key=np.zeros(s.n,np.uint32)
    for a in w:key=key*2+B.unpack_bits(old[a],s.n)
    diff=B.unpack_bits(old[t]^s.q[t],s.n)
    ks=np.flatnonzero(np.bincount(key*2+diff))
    X=np.array([(ks>>(len(w)-k))&1 for k in range(len(w))],np.uint8)
    y=(ks&1).astype(np.uint8)
    return X,y
def main():
    ops,hdr,xq=B.parse_kmx(ROOT/'analysis/narrow.kmx')
    s=B.BitSim(ops,num_qubits=39,x_qubits=xq)
    cases=[(6962,7022,[18,19,20,21,32,36],38),(9973,10020,[18,31,32,36,37,38],19),
           (10021,10046,[18,19,36,37,38],20),(14247,14311,[17,18,19,20,21,31,38],37)]
    for i,j,w,t in cases:
        X,y=sign_table(s,i,j,w,t)
        print(i,j,len(y),'inputs',w,'output',t,'formula',two(X,y),flush=True)
        np.savez(ROOT/f'analysis/block{i}.npz',X=X,y=y)
if __name__=='__main__':main()
