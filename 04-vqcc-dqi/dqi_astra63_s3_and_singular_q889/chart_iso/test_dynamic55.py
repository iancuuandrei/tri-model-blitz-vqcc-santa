# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Run the actual classical controller on many schedules at once, independently
checking every available closure and the exact rank of all erasure columns."""
import random,json,sys
from pathlib import Path
from trace_plan import bits, plan, SCAN
from dynamic55 import Shortener,W

class Word:
    __slots__=('v',)
    def __init__(self,v=0):self.v=v

class Packed:
    def __init__(self,n):
        self.all=(1<<n)-1
        self.stack=[self.all]
        self.ops=0
        self.peak=self.live=0
    def alloc_bits(self,n):
        self.live+=n
        self.peak=max(self.peak,self.live)
        return [Word()for i in range(n)]
    def free(self,bits):
        assert not any(t.v for t in bits)
        self.live-=len(bits)
    def push_condition(self,a):
        self.ops+=1
        self.stack.append(self.stack[-1]&a.v)
    def pop_condition(self):
        self.ops+=1
        self.stack.pop()
    def x(self,p):
        self.ops+=1
        p.v^=self.stack[-1]
    def cx(self,a,b):
        self.ops+=1
        b.v^=self.stack[-1]&a.v
    def bit_store(self,p,v,control=None):
        if isinstance(p,list):
            for t in p:self.bit_store(t,v,control)
        else:
            if control is None:m=self.stack[-1]
            elif isinstance(control,list):
                m=0
                for c in control:m|=c.v
                m&=self.stack[-1]
            else:m=self.stack[-1]&control.v
            self.ops+=1
            if v:p.v|=m
            else:p.v&=~m
    def swap(self,a,b):
        self.ops+=1
        v=self.stack[-1]&(a.v^b.v)
        a.v^=v;b.v^=v

def rank(cols):
    piv={}
    for v in cols:
        while v:
            bit=v.bit_length()
            if bit not in piv:
                piv[bit]=v;break
            v^=piv[bit]
    return len(piv)

def main():
    e,c,checks=plan()
    n=len(SCAN)
    cols=[0]*n
    for i,(l,h,j,w) in enumerate(checks):
        for k in range(l,h+1):
            if k==h or e[k]>>j&1:cols[k]|=1<<i
    assert sum(x.bit_count() for x in cols)==sum(w for l,h,j,w in checks)
    rng=random.Random(550889)
    missing=[set(),set(range(n)),{i for i in range(n)if c[i]>=0},{a for a,*_ in checks}]
    missing += [set(range(i,n,step)) for step in (2,3,7,17,31,63,127,255) for i in range(2)]
    missing += [set(range(l,h+1)) for l,h,_,_ in checks]
    missing += [{i} for i in range(n)]
    missing += [set(rng.sample(range(n),rng.choice((6,7,12,24,128,255,512,1024,3030))))for _ in range(512)]
    N=len(missing)
    off=[0]*n
    for i,Z in enumerate(missing):
        for z in Z:off[z]|=1<<i
    b=Packed(N)
    acc=[Word() for _ in range(W)]
    ctrl=Shortener(b,[[Word(b.all^m)] for m in off],acc)
    # A random codeword in ker H. Right endpoints are unique.
    close_mask=[]
    raw=[0]*W
    for i,(col,j) in enumerate(zip(e,c)):
        ctrl.prepare(i)
        kept=ctrl.close.v
        assert not kept&off[i] and not (j<0 and kept)
        if j>=0:
            s=raw[j]
            assert ((s^acc[j].v)&kept)==0, i
            close_mask.append(kept)
            raw[j]=0
            acc[j].v&=~kept
        else:s=rng.getrandbits(N)
        for k in bits(col):raw[k]^=s
        for p in ctrl.live[i]:
            assert not (ctrl.sel[p].v&off[i])
            acc[p].v ^= s&ctrl.sel[p].v
        ctrl.drop(i)
        if j>=0:assert not acc[j].v
    assert not any(raw) and not any(p.v for p in acc)
    ctrl.finish()
    assert not b.live and len(b.stack)==1
    for i,Z in enumerate(missing):
        assert sum((x>>i)&1 for x in close_mask)==255-rank(cols[z]for z in Z)
    info=dict(schedules=N,points=n,checks=len(checks),peak_extra_bits=b.peak,model_instructions=b.ops,errors=0,
              tests='no holes, all holes, starts, ends, strides, every interval, every single column, random sparse/dense')
    print(info)
    if len(sys.argv)>1:Path(sys.argv[1]).write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':main()
