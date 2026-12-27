# SPDX-License-Identifier: Apache-2.0
"""Exact Boolean normal forms of the emitted dirty-register circuit and adjoint."""
import sys,types,json
from pathlib import Path
from tensor import mul
from gen_inputs import GF2Field
km=types.ModuleType('kickmix')
km.GF2Field=GF2Field
sys.modules['kickmix']=km
import pair67
class Emit:
    def __init__(self):self.ops=[]
    def cx(self,c,t):
        assert c!=t
        self.ops.append((c,t))
    def ccx(self,c,d,t):
        assert len({c,d,t})==3
        self.ops.append((c,d,t))
def test(N):
    words=[list(range(i*12,(i+1)*12)) for i in range(2+3*N)]
    xs,ys=words[:2],words[2:N+2]
    targets=[words[2+N:2+2*N],words[2+2*N:]]
    b=Emit()
    pair67.accumulate(b,xs,ys,targets)
    n=sum(map(len,words))
    # Inputs linear, dirty targets retain all initial variables and quadratic terms.
    # Bit index i*n+j in 'q' encodes x_i x_j for ascending i<j.
    def run(ops):
        L=[1<<i for i in range(n)]
        Q=[0]*n
        for z in ops:
            if len(z)==2:
                a,t=z;L[t]^=L[a];Q[t]^=Q[a]
            else:
                a,d,t=z
                assert not Q[a] and not Q[d]
                l,r=L[a],L[d];L[t]^=l&r
                v=l|r
                while v:
                    s=v&-v;i=s.bit_length()-1
                    hi=~(2*s-1)
                    Q[t]^=(((r if s&l else 0)^(l if s&r else 0))&hi)<<(i*n)
                    v^=s
        assert L==[1<<i for i in range(n)]
        ref=[0]*n
        for x,row in zip(xs,targets):
            for y,dest in zip(ys,row):
                for i,u in enumerate(x):
                    for j,v in enumerate(y):
                        w=mul(1<<i,1<<j)
                        for k,t in enumerate(dest):
                            if w>>k&1:ref[t]^=1<<(u*n+v)
        assert Q==ref
    run(b.ops)
    run(reversed(b.ops))
    count=sum(len(x)==3 for x in b.ops)
    assert count==67*N+34
    return dict(N=N,bits=n,CCX=count,CX=len(b.ops)-count,inputs_preserved=True,dirty_outputs='exact',adjoint='exact',HMR=0,phase='identically zero')
if __name__=='__main__':
    data=[test(n) for n in (1,2,3,17)]
    print(data)
    Path('pair67-proof.json').write_text(json.dumps(data,indent=2))
