# SPDX-License-Identifier: Apache-2.0
"""Regenerate all allowed profiles and verify orbit coverage without importing search code."""
from pathlib import Path
from itertools import combinations,combinations_with_replacement,product,islice
import numpy as np
import json,collections,subprocess
R=Path(__file__).resolve().parents[1]
def mul(a,b,d=4):
    v=0
    for i in range(d):
        if b&(1<<i):v^=a<<i
    while v>>d:v^=(19 if d==4 else 11)<<(v.bit_length()-1-d)
    return v
def span(seq):
    w=[0]
    for v in seq:w.extend([v^x for x in w])
    return w
def parity(x):return x.bit_count()&1
def candidates(d,r):
    n=2**d;h=n//2
    P=np.array([[parity(i&j)for i in range(n)]for j in range(n)],dtype=np.int16)
    inv=[0]+[next(x for x in range(n)if mul(a,x,d)==1)for a in range(1,n)]
    out=set();allcount=valid=0
    for p in range(n):
        low=P[p].copy();low[1:]+=2*d
        delta=r*h-int(low.sum())
        if delta<0 or delta%2:continue
        it=combinations_with_replacement(range(1,n),delta//2)
        while batch:=list(islice(it,4000)):
            allcount+=len(batch)
            a=np.tile(low,(len(batch),1))
            for col in zip(*batch):a[np.arange(len(batch)),col]+=2
            # For nonzero i the sum of weights over i-active slices is h*(r+m_i)/2.
            div=a@P[:,1:]*2-h*r
            good=np.all((div>=0)&(div%h==0),axis=1)
            for w,u in zip(a[good],div[good]//h,strict=True):
                valid+=1
                assert int(u.sum())==r and np.array_equal(P[:,1:]@u,w)
                tight=np.where(w==2*d)[0].tolist()
                for i,count in enumerate(u,1):
                    if count and not any(all(parity(inv[s]&v)for s in tight if parity(i&s))for v in range(n)):break
                else:out.add(bytes(w.tolist()))
    return out,dict(all=allcount,integral=valid,tight=len(out))
def check():
    gf8,counts8=candidates(3,11);gf16,b=candidates(4,17)
    assert not gf8 and counts8==dict(all=7,integral=7,tight=0) and len(gf16)==960
    M=[[mul(x,y)for x in range(16)]for y in range(16)]
    def sc(k,v):return M[k][v%16]+16*M[k][v//16]
    def scalar(a):return sum(sc(a,1<<i)<<(8*i) for i in range(8))
    def evals(m):return span([(m>>(8*i))&255 for i in range(8)])
    raw=(R/'tmp/pencils.dat').read_text().splitlines()
    data=[list(map(int,l.split()))for l in raw]
    jobs=json.loads((R/'results/pencil_specs.json').read_bytes())
    assert len(data)==120 and len(jobs)==20
    A={x for x in range(1,256) if not x&17}
    universe={frozenset(span([1,16,x,y])) for x,y in combinations(A,2)}
    assert len(universe)==651
    cover=set();matched=set()
    for key,(t,u,v,rows)in jobs.items():
        i=int(key);assert len(rows)==3 and all(sum(p)==4 for p in rows)
        basis=span([1,t,u,v]);assert len(set(basis))==16
        groups=[[0,2,2,1]]+rows
        w=[0]*16
        for x,s in enumerate(basis):
            w[s]=sum(n for l,g in enumerate(groups) for j,n in enumerate(g)if parity(x&(l+4*j)))
        orbit=set()
        for z in range(1,16):
            order=list(range(16))
            for _ in range(4):
                orbit.add(bytes([w[M[z][x]]for x in order]))
                order=[M[x][x]for x in order]
        assert not cover&orbit and orbit<=gf16
        cover.update(orbit)
        delta=M[t].index(1)^1
        needed={S for S in universe if all(sc(delta,x)not in S for x in S if x)}
        seen=set()
        for l in data:
            if l[0]!=i:continue
            k,j,t0,u0,v0,X,Y,P,Q,C,*counts=l
            assert (k,j)not in matched;matched.add((k,j))
            assert [t0,u0,v0,X,Y]==[t,u,v,scalar(u),scalar(v)]
            assert counts==[g[h]+(g[3]if h!=3 else 0)for h in (1,2,3)for g in rows]
            assert P^C==scalar(1) and Q^C==scalar(t)
            assert all(len(set(evals(z)))==16 for z in (P,Q,C))
            c=evals(C);S=set(c)
            assert all(c[x]==x and c[sc(delta,x)]==0 for x in S)
            # Directly enumerate every GL(2,16) change taking e1,e2 to a pair in S.
            norm=set()
            for a,b0 in product(S,repeat=2):
                if M[a&15][b0>>4]==M[a>>4][b0&15]:continue
                V=frozenset(x for x in range(256)if (sc(x%16,a)^sc(x//16,b0))in S)
                norm.add(V)
            assert norm<=needed and not norm&seen
            seen.update(norm)
        assert needed==seen
    assert cover==gf16
    exe=R/'tmp/replay40.exe'
    subprocess.run(['g++','-O3','-march=native','-Wall','-Wextra','-std=c++17','replay40.cpp','-o',exe],check=True)
    txt=subprocess.check_output([exe,R/'tmp/pencils.dat'],timeout=270,text=True)
    lines=[list(map(int,l.split()))for l in txt.splitlines()]
    assert len(lines)==len(matched)==120 and {(l[0],l[1])for l in lines}==matched
    expected={tuple(z[:2]):z[6:9]for z in [list(map(int,l.split()))for l in (R/'results/pencil_out.txt').read_text().splitlines()]}
    for i,j,x,y,c in lines:
        assert c==0 and expected[i,j][0]==x and (not x or expected[i,j][1]==y)
    print(counts8,b,len(cover),len(matched),sum(x[2]for x in lines),flush=True)
    doc=dict(VERIFIED=dict(gf8=counts8,gf16=b,covered=len(cover),jobs=len(jobs),frames=len(matched),
              surviving_first=[l for l in lines if l[2]],compatible=0),scope='Separated binary bilinear algorithms for one scalar times a two-word vector.')
    path=R/'results/independent40.json'
    if path.exists():assert json.loads(path.read_bytes())==doc
    else:path.write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':check()
