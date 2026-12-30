# SPDX-License-Identifier: Apache-2.0
"""Exact reachable table for a joint carry and signed-lift decoder."""
from words import *
from high import basis,pack
from itertools import combinations
from prefix import solve
from verify_logic import run
from residue import carry_pair
from formulae import lift_neg
def cells():
    w=get()
    p=np.unique(w['P'])
    t=p>>7;u=2*p+correction()[t+2048]
    k=(u>>8)-t
    z=((u>>8)^(u>>30))>>6
    v=(z|((u>>7&1)<<5)|((k&1)<<6))
    idx,ss,ix=np.unique(v,return_index=True,return_inverse=True)
    assert np.all(k[ss][ix]==k)
    return idx,k[ss]
def rank(c):
    B={}
    for v in c:
        while v:
            p=v.bit_length()
            if p not in B:B[p]=v;break
            v^=B[p]
    return len(B)
def eqns(m,x,target):
    # All products of two affine forms on the existing values. Decide
    # feasibility modulo additive affine terms by projecting onto a quotient.
    n=len(x);basis={}
    one=(1<<m)-1
    def rem(v):
        q=0
        while v:
            bit=v.bit_length()-1
            r=basis.get(bit)
            if r is not None:v^=r
            else:q^=1<<bit;v^=1<<bit
        return q
    for v in [one]+x:
        p=rem(v)
        if p:basis[p.bit_length()-1]=p
    residues=[rem(v) for v in target]
    for j,r in enumerate(residues):
        if not r:yield (j,0,0,solve([one]+x,target[j]))
    mul=[[rem(a&b) for b in x] for a in x]
    h=[0]*(1<<n)
    for j in range(1,1<<n):h[j]=h[j&(j-1)]^x[(j&-j).bit_length()-1]
    cols=[0]*n
    for i in range(1,1<<n):
        s=(i&-i).bit_length()-1
        cols=[u^v for u,v in zip(cols,mul[s])]
        a=i^(i>>1)
        for t,r in enumerate(residues):
            if r:
                b=solve(cols,r)
                if b is None:continue
                l=solve([one]+x,target[t]^(h[a]&h[b]))
                assert l is not None
                yield t,a,b,l
def build():
    i,k=cells();print('keys',len(i),'labels',np.unique(k,return_counts=True),flush=True)
    vals=[(i>>j)&1 for j in range(7)]
    old=vals[:5]+[vals[6]]
    o=run(carry_pair,dict(zip(carry_pair['inputs'],old)))
    c1=o[0]^(vals[5]&o[1]);assert np.array_equal(c1,(k>>1)&1)
    args=[vals[6],c1]+vals[2:5]
    l,h=run(lift_neg,dict(zip(lift_neg['inputs'],args)))
    assert np.all(l==((-k>>2)&1)) and np.all(h==((-k>>3)&1))
    seq=old.copy()
    for gate in carry_pair['gates']:
        a,b=[sum(seq[q] if q>=0 else 1 for q in gate[field])&1 for field in ('left','right')]
        seq.append(a&b)
    A,B,D,F,E,G,H=seq[6:]
    rep={}
    for j,(lst,tg) in enumerate([(vals+[c1],[l,h,l^h]),(vals+[c1,h],[l]),(vals+[c1,A,B,D,h],[l]),(vals+[c1,A,B,D,E^H,G,h],[l]),(vals+[c1,A,B,D,E^H,G],[l,h,l^h]),(vals+[A,B,D,E^H,G],[c1,h,l,c1^h,c1^l,c1^l^h])]):
        r=list(eqns(len(k),list(map(pack,lst)),list(map(pack,tg))))
        print(j,len(lst),[(t,len([1 for a in r if a[0]==t])) for t in range(len(tg))],r[:4],flush=True);rep[j]=r[:32]
    write('lift_table',dict(rows=i.tolist(),labels=k.tolist(),terms=rep))
if __name__=='__main__':build()
