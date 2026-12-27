# SPDX-License-Identifier: Apache-2.0
"""Explicit polarized linear convolution and middle-window Toeplitz/Hankel maps."""
from field_search import Field,leaf_sat,lift,unique,eval_cols,parity,cross,full
import json
from pathlib import Path

def representatives(f):
    used=set()
    for a in range(2,1<<f.n):
        if a in used:continue
        orbit=set()
        x=a
        while x not in orbit:
            orbit.add(x)
            used.add(x)
            x=f.mul(x,x)
        if len(orbit)==f.n:yield a

def crt(n,leaves):
    places=[]
    for degree,k in [(2,1),(3,2),(4,3),(6,4 if n==24 else 0)]:
        ff=Field(degree)
        for t in list(representatives(ff))[:k]:
            places.append((degree,t))
    length=2*n-1
    assert 3+sum(d for d,t in places)==length
    def column(i):
        # The three rational places are zero, one and infinity.
        out=(i==0)|2|((i==length-1)<<2)
        pos=3
        for d,t in places:
            out|=Field(d).pow(t,i)<<pos
            pos+=d
        return out
    recover=unique([(column(i),1<<i) for i in range(length)],length)
    T=[(1,0,0,1,recover[0]),((1<<n)-1,0,0,(1<<n)-1,recover[1]),
       (1<<(n-1),0,0,1<<(n-1),recover[2])]
    H=[(w,0,0,a,a) for a,b,c,h,w in T]
    pos=3
    for d,t in places:
        forms=[sum(((column(i)>>(pos+j))&1)<<i for i in range(n)) for j in range(d)]
        # With G_ij = [1] (e_i e_j), the trace-dual rearrangement
        # (W(z x), m) = (E^T G ((G^-1 W^T m)*x), z_input)
        # applies to each CRT field separately.
        ff=Field(d)
        G=[sum((ff.mul(1<<j,1<<k)&1)<<k for k in range(d)) for j in range(d)]
        dual=unique([(v,recover[pos+k]) for k,v in enumerate(G)],d)
        for a,b,c,h,w in leaves[d]:
            H.append((eval_cols(dual,a),eval_cols(forms,b),eval_cols(dual,c),eval_cols(forms,h),eval_cols(forms,eval_cols(G,w))))
            T.append(tuple(eval_cols(forms,v) for v in (a,b,c,h))+(eval_cols(recover,w<<pos),))
        pos+=d
    return T,places,H

def reverse(x,n):
    return int(format(x,'0%db'%n)[::-1],2)

def main():
    leaves={d:leaf_sat(d,r) for d,r in [(2,2),(3,4),(4,5)]}
    leaves[6]=lift(6,2,leaves[2])
    data={'leaves':leaves}
    for n in (12,24):
        T,places,H=crt(n,leaves)
        for i in range(n):
            for j in range(n):
                x=1<<i;y=1<<j
                assert cross(T,x,y)==full(T,x,y)^full(T,x,0)^full(T,0,y)==1<<(i+j)
        res={'places':places,'convolution':T,'reversed_convolution':[(a,reverse(b,n),c,reverse(d,n),w) for a,b,c,d,w in T]}
        for i in range(n):
            for j in range(n):assert cross(res['reversed_convolution'],1<<i,1<<j)==1<<(n-1+i-j)
        res['hankel']=H
        res['toeplitz']=[(a,reverse(b,n),c,reverse(d,n),w) for a,b,c,d,w in H]
        for i in range(2*n-1):
            for j in range(n):
                for key,k in [('hankel',i-j),('toeplitz',i+j-n+1)]:
                    assert cross(res[key],1<<i,1<<j)==((1<<k) if 0<=k<n else 0)
        data[n]=res
        print(n,{k:len(v) for k,v in res.items()})
    Path('receipts/convolution.json').write_text(json.dumps(data,indent=2))
if __name__=="__main__":main()
