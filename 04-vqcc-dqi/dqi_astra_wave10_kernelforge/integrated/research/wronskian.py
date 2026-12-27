# SPDX-License-Identifier: Apache-2.0
"""Expand the Wronskian dictionary to the binary matrices underlying all
GF(16) leaf tensors A z + B z^4. A and B run over GF(16) independently."""
import json,sys,subprocess
from ranklab import *
from place_spaces import basis_of
def matrix(P,Q,A,B):
    vs=[mul(4,A,y)^mul(4,B,power(4,y,4)) for y in Q]
    return sum((mul(4,x,y)&1)<<(12*i+j) for i,x in enumerate(P) for j,y in enumerate(vs))
def extend():
    ws=json.loads((ROOT/'results/witnesses.json').read_text())
    sq=[mul(12,x,x) for x in basis(12)]
    rows=[]
    for f in (False,True):
        for P,W in geometry(12,4):
            Q=[linear(P,x) for x in sq] if f else P
            L=[matrix(P,Q,z,0)for z in basis(4)]+[matrix(P,Q,0,z)for z in basis(4)]
            assert rank(L)==8
            rows.extend(L)
    return rows
def reduce_system(rows):
    piv={}
    for i,r in enumerate(rows):
        flags=1<<i
        while r:
            k=r.bit_length()-1
            if k not in piv:piv[k]=r,flags;break
            v,g=piv[k];r^=v;flags^=g
    def coords(r):
        out=res=0
        while r:
            k=r.bit_length()-1
            if k not in piv:res|=1<<k;r^=1<<k;continue
            v,g=piv[k];r^=v;out^=g
        return out,res
    return coords
def form(a,b,c,d):
    return sum(((d if a>>j&1 else 0)^(b if c>>j&1 else 0))<<(12*j) for j in range(12))
def packing():
    from pysat.card import CardEnc
    planes=sorted({tuple(sorted((x,y,x^y))) for x in range(1,16) for y in range(x+1,16)})
    assert len(planes)==35
    s=SAT()
    choose=[s.var() for p in planes]
    for z in range(1,16):
        hits=[q for q,p in zip(choose,planes) if z in p]
        for i,j in combinations(hits,2):s.s.add_clause([-i,-j])
    for clause in CardEnc.atleast(choose,bound=9,top_id=s.num).clauses:
        s.num=max(s.num,max(map(abs,clause)))
        s.s.add_clause(clause)
    assert s.solve() is False
    return s.stats
def group_checks(ts):
    results=[]
    for i in range(5):
        sub=ts[5*i:5*i+5]+ts[25+5*i:30+5*i]
        m=[form(*t[:4]) for t in sub]
        out=[w for a,b,c,d,w in sub]
        masks=basis_of([sum((v>>j&1)<<t for t,v in enumerate(out))for j in range(24)])
        left=rank([z for a,b,c,d,w in sub for z in (a,c)])
        right=rank([z for a,b,c,d,w in sub for z in (b,d)])
        contraction=[]
        for x in range(1,1<<len(masks)):
            r=linear(m,linear(masks,x))
            contraction.append(rank([(r>>(j*12))&4095 for j in range(12)]))
        assert left==4 and len(masks)==8 and min(contraction)==4
        results.append(dict(left=left,right=right,outputs=len(masks),checked=len(contraction),minimum=min(contraction)))
    return results
def main():
    loc=ROOT/'results'
    ws=json.loads((loc/'witnesses.json').read_text())['wronskian']
    rows=extend()
    coords=reduce_system(rows)
    print('space',len(rows),rank(rows),flush=True)
    old=[coords(form(*t[:4]))for t in ws]
    print('witness contained',sum(not b for a,b in old),flush=True)
    assert rank(rows)==len(rows)==80 and all(not b for a,b in old)
    sigs=[coords(1<<j)[1]for j in range(144)]
    proj=basis_of(sigs)
    assert len(proj)==64
    pr=reduce_system(proj)
    data=' '.join(str(pr(s)[0]) for s in sigs)
    result=subprocess.check_output([str(ROOT/('span80.exe' if sys.platform=='win32' else 'span80'))],input=data,text=True)
    mats=set()
    for line in result.splitlines():
        p,q,a,b=map(int,line.split())
        z= form(p,b,q,a)
        v,r=coords(z)
        assert not r and v
        mats.add(v)
    assert all(v in mats for v,r in old)
    supports={}
    for v in sorted(mats):
        sites=tuple(i for i in range(10)if (v>>(8*i))&255)
        supports.setdefault(sites,[]).append(v)
    assert len(mats)==6375 and all(len(set(i%5 for i in s))==1 for s in supports)
    obj=dict(ambient=144,span=80,planes=4095*4094//6,matrices=len(mats),
             groups=group_checks(ws),length9_disjoint=packing(),exact_minimum_in_space=50,
             supports=[dict(sites=list(s),size=len(v))for s,v in supports.items()])
    print(obj,flush=True)
    (loc/'span80.json').write_text(json.dumps(obj,indent=2)+'\n')
    (loc/'span80_rows.json').write_text(json.dumps(sorted(mats))+'\n')
if __name__=='__main__':main()
