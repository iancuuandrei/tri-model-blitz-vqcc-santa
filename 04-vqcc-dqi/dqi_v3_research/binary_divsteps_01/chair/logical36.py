# SPDX-License-Identifier: Apache-2.0
"""Read witness *truth functions*, recover all input/AND masks and
evaluate only those masks on each of the 64 native field inputs."""
from quotient36 import *
from functools import cache
def fm(a,b):
    v=0
    for _ in range(6):
        if b&1:v^=a
        b>>=1;a=(a<<1)^(67 if a&32 else 0)
    return v
alpha=[1]
for i in range(62):alpha.append(fm(alpha[-1],2))
assert sorted(alpha)==list(range(1,64))
INV=[0]+[next(b for b in range(1,64) if fm(a,b)==1) for a in range(1,64)]
def columns(f):return [sum(((v>>i)&1)<<j for j,v in enumerate(f)) for i in range(6)]
X=columns(list(range(64)));Y=columns(INV)
@cache
def expand(z,shift):
    return sum(((z>>((i+shift)%63))&1)<<a for i,a in enumerate(alpha))
def ls(x,a):
    v=0
    while a:
        t=a&-a;v^=x[t.bit_length()-1];a^=t
    return v
def solve(d,x):
    r,y=reduce_by(d,x)
    assert r==0
    return y
def convert(w):
    b=list(X);gates=[]
    for level in range(5):
        d=matrix(b)
        for t in (0,21,42):
            x,y=[expand(int(s,16),t) for s in w[2*level:2*level+2]]
            u=solve(d,x);v=solve(d,y)
            assert x==ls(b,u) and y==ls(b,v)
            gates.append((u,v))
            b.append(x&y)
    d=matrix(b)
    out=[solve(d,y) for y in Y]
    assert len(gates)==15 and all(ls(b,u)==y for u,y in zip(out,Y))
    return gates,out,b,len(d)
def check(gates,out):
    for x,z in enumerate(INV):
        v=x
        for i,(l,r) in enumerate(gates):
            assert l and r and l!=r and max(l,r)<1<<(6+i)
            v|=(((v&l).bit_count()&(v&r).bit_count())&1)<<(6+i)
        assert sum(((q&v).bit_count()&1)<<i for i,q in enumerate(out))==z
def witnesses():return read(ROOT/'receipts/cascade.json')['VERIFIED']['witnesses']
def main():
    ws=witnesses()
    dist=Counter();w0=None
    for ix,w in enumerate(ws):
        gates,out,rows,rank=convert(w)
        check(gates,out)
        dist[str(rank)]+=1
        if not ix:w0=dict(gates=gates,output=out)
    print('VERIFIED',len(ws),dist,w0)
    save('logical',dict(first=w0,verified_witnesses=len(ws),native_modulus=67,all_outputs=INV,
                gates=15,instances=64*len(ws),span=dist,failures=0),
        scope='Boolean straight-line inverse on six bits. This is not a physical 12-wire implementation.')
if __name__=='__main__':main()
