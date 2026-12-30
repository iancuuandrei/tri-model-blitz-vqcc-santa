# SPDX-License-Identifier: Apache-2.0
"""Lift quadratic coefficient sections to every degree, to test the high bits of the symmetric sum."""
from degree11 import BASE,EXP,product,insert
from itertools import combinations
import hashlib,json
K=[0]+EXP[:4095:65]
assert len(K)==64
def coords():
    m={0:0}
    for x in K:
        if x not in m:
            bit=len(m)
            m.update({a^x:b|bit for a,b in list(m.items())})
    assert sorted(m)==sorted(K)
    for x in K:
        for y in K:assert m[x^y]==m[x]^m[y] and product(x,y) in m
    return m
coord=coords()
def columns(rows,n):
    return [int.from_bytes(bytes((r>>j)&1 for r in rows),"little") for j in range(n)]
def mono(x,d):
    for t in range(1,d+1):
        for js in combinations(range(len(x)),t):
            p=x[js[0]]
            for j in js[1:]:p&=x[j]
            yield p
def pack(rows,bits):
    return [sum(((v>>j)&1)<<i for i,v in enumerate(rows)) for j in range(bits)]
def reduced(x,B):
    # Consistent linear normal form modulo the span, including all nonpivot positions.
    for j in sorted(B,reverse=True):
        if (x>>j)&1:x^=B[j]
    return x
def one(scale,d):
    vertices=[(product(scale,x),x) for x in K if 1<=product(scale,x)<4064]
    vertices.sort()
    data=[(coord[x^y]|(coord[product(x,y)]<<6),u) for (u,x),(v,y) in combinations(vertices,2)]
    n=len(data);A,B=zip(*data)
    assert len(set(A))==n
    z={};insert((1<<n)-1,z)
    for col in mono(pack(A,12),d):insert(col,z)
    Y=[reduced(w,z) for w in pack(B,12)]
    return n,len(z),Y
def check(d):
    span={};high={};out=[]
    for s in (1,2,4,8,16,32,64,127,253,3145):
        n,r,Y=one(s,d)
        for i in range(n):
            line=sum(((w>>i)&1)<<j for j,w in enumerate(Y))
            insert(line,span)
            insert(line>>(12-d),high)
        out.append(dict(scale=s,rows=n,input_rank=r,cumulative_output_rank=len(span),
                        remainder_sha256=hashlib.sha256(b''.join(w.to_bytes((n+7)//8,'little') for w in Y)).hexdigest()))
        if len(span)==12:break
    print("VERIFIED rank of min modulo degree",d,len(span),[(z['scale'],z['rows'],z['input_rank'],z['cumulative_output_rank']) for z in out],flush=True)
    return dict(degree=d,rank=len(span),rank_after_lower_cubes=len(high)+12-d,steps=out)
if __name__=="__main__":
    tests=[]
    for d in (5,4,3):
        q=check(d);tests.append(q)
        print("combined",d,q["rank_after_lower_cubes"])
    report=dict(scope="D_r=X(X+x)(X+y)Q with fixed large roots Q. x,y in a common scaled copy of GF(64) and nonzero. Min coefficient s, p=0.",tests=tests)
    (BASE/"receipts"/"planes64.json").write_text(json.dumps({"VERIFIED":report},indent=2)+"\n",encoding="utf-8")
