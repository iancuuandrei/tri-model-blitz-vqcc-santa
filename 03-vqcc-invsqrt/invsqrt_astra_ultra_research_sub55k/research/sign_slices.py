# SPDX-License-Identifier: Apache-2.0
"""Directional decompositions of the eight-input HMR sign restore relation."""
from words import *
from prefix import solve
from itertools import combinations
from functools import reduce
from collections import Counter
def table():
    w=get()
    a={}
    for x in chunks(65536):
        y=w['Y'][x-1].astype(I)
        v=w['q'][x-1].astype(I)&127
        val=v|(((y>>19)&7)<<7)
        for t in map(int,np.unique(val)):
            idx=t&255
            if idx in a:assert a[idx]==t>>8
            a[idx]=t>>8
    target=sorted([j,z&1,z>>1] for j,z in a.items())
    path=BASE/'scratch/sign21.txt'
    assert target==[list(map(int,l.split())) for l in path.read_text().splitlines()]
    return a
def tensor(a,mask=1):
    y={v:(f&mask).bit_count()&1 for v,f in a.items()}
    solve_deg=Counter();td=[]
    for d in range(1,256):
        p=d.bit_length()-1
        z=[v for v in range(256) if not v>>p&1 and v in y and (v^d) in y]
        r=sum((y[x]^y[x^d])<<j for j,x in enumerate(z))
        keys=[j for j in range(8) if j!=p]
        cols=[];lab=[]
        for deg in range(6):
            for group in combinations(keys,deg):
                m=sum(1<<j for j in group)
                cols.append(sum(((x&m)==m)<<j for j,x in enumerate(z)))
                lab.append(m)
            sol=solve(cols,r)
            if sol is not None:break
        w=[lab[j] for j in range(len(cols)) if sol>>j&1]
        solve_deg[deg]+=1
        td.append((deg,len(z),min(r.bit_count(),len(z)-r.bit_count()),d,w))
    print(mask,solve_deg,'min degeneracy',sorted(t[:4] for t in td)[:8],'imbalance',sorted([t[2],*t[:2],t[3]] for t in td)[:8])
    return dict(hist=dict(solve_deg),best=sorted(td)[:12])
def stats():
    a=table()
    print('keys',len(a))
    doc={str(m):tensor(a,m) for m in (1,2,3)}
    write('sign_slices',dict(n=N,rows=len(a),care=sorted(a.items()),projections=doc))
if __name__=='__main__':stats()
