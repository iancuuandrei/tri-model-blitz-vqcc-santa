# SPDX-License-Identifier: Apache-2.0
"""Measure high-sign constraints and restore costs on the exact qualified care set."""
import sys,json
from pathlib import Path
import numpy as np
from itertools import combinations
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'src'))
from oracle import words
from prefix import solve,compact
from core import norm_root
def sign_keys():
    seen={21:np.zeros(256,np.uint8),22:np.zeros(256,np.uint8)}
    witnesses={i:np.zeros(256,np.int64) for i in seen}
    for l in range(1,3133453,65536):
        x=np.arange(l,min(3133453,l+65536),dtype=np.int64)
        _,q,p,u,y,r=words(x,'root')
        for s in seen:
            key=(q&127)|((y>>(s-2)&1)<<7)
            b=y>>(s-1)&1
            np.bitwise_or.at(seen[s],key,(1<<b).astype(np.uint8))
            witnesses[s][key]=x
    data={}
    for s,values in seen.items():
        assert not (values==3).any()
        x=np.flatnonzero(values);z=values[x].astype(np.int64)-1
        columns,target,one=compact([x>>j&1 for j in range(8)],z)
        terms=[one];solutions=[]
        for d in range(1,9):
            for idx in combinations(range(8),d):
                a=one
                for j in idx:a&=columns[j]
                terms.append(a)
            sol=solve(terms,target)
            solutions.append(dict(degree=d,columns=len(terms),feasible=sol is not None))
            if sol is not None:break
        shifts=[]
        for v in range(1,256):
            clash=((values[x^v]!=0)&(values[x^v]!=values[x]))
            shifts.append((int(clash.sum()//2),v))
        bad,v=min(shifts)
        data[s]=dict(reachable_keys=len(x),conflicting_keys=0,degree_search=solutions,
                     min_projection_conflicts=bad,best_drop_direction=v,
                     lossless_directions=[v for n,v in shifts if not n])
        if bad:
            x0=int(next(i for i in x if values[i^v] and values[i]!=values[i^v]))
            data[s]['example']=[dict(x=int(witnesses[s][i]),key=i,sign=int(values[i]-1)) for i in [x0,x0^v]]
    return data
def norm():
    # The control truth values of the last three 8-place switches have
    # a don't-care wherever both data ports are zero. Minimize the joint
    # rank of all controls and the four returned scale bits.
    net=norm_root.NET11;slots=[(1<<(11-k))-1 for k in range(11)]
    base=[sum(((k>>i)&1)<<k for k in range(11)) for i in range(4)]
    def reduce(span,vector):
        while vector:
            pivot=vector.bit_length()-1
            if pivot not in span:return {**span,pivot:vector}
            vector^=span[pivot]
        return span
    basis={}
    for a in base:basis=reduce(basis,a)
    truth=[]
    for _,a,b,terms in net:
        bitmask=(1<<a)|(1<<b);must=0;free=0
        for k in range(11):
            exchange=sum(j<=k for j in terms)&1
            both=slots[k]&bitmask
            if both==0:free|=1<<k
            elif exchange:must|=1<<k
            if exchange and both!=bitmask and both:slots[k]^=bitmask
        truth.append((must,free))
    assert slots==[((1<<11)-(1<<k)) for k in range(11)]
    truth.sort(key=lambda t:t[1].bit_count())
    def search(pos,span,limit):
        if len(span)>limit:return False
        if pos==len(truth):return True
        must,free=truth[pos]
        t=free;opts=[]
        while True:
            ext=reduce(span,must|t)
            if ext is span:return search(pos+1,span,limit)
            if len(ext)<=limit:opts.append(ext)
            if not t:break
            t=(t-1)&free
        return any(search(pos+1,e,limit) for e in opts)
    result={k:search(0,basis,k) for k in range(4,9)}
    return dict(binary_rank=len(basis),rank_cap_feasible=result,
                control_rank_including_binary=min(k for k in result if result[k]))
if __name__=='__main__':
    data=dict(inputs=3133452,signs=sign_keys(),norm=norm())
    print(json.dumps(data,indent=2))
    (R/'logs/constraints.json').write_text(json.dumps(data,indent=2)+'\n')

