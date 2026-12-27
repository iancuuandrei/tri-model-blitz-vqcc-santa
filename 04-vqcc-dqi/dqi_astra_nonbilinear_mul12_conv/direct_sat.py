# SPDX-License-Identifier: Apache-2.0
"""Bounded full-dimensional synthesis. UNKNOWN is deliberately not UNSAT."""
from tensor import *
from pysat.solvers import Cadical195
import time, itertools
class Query:
    def __init__(self):
        self.s=Cadical195(); self.n=0;self.clauses=0
    def add(self,*l):
        self.clauses+=1;self.s.add_clause(list(l))
    def var(self):self.n+=1;return self.n
    def AND(self,a,b):
        x=self.var();self.add(-x,a);self.add(-x,b);self.add(x,-a,-b)
        return x
    def XOR(self,a,b):
        x=self.var();self.add(-a,b,x);self.add(a,-b,x);self.add(a,b,-x);self.add(-a,-b,-x)
        return x
    def eq(self,lits,b):
        while len(lits)>1:
            lits=[self.XOR(u,v) for u,v in zip(lits[::2],lits[1::2])]+(lits[-1:] if len(lits)%2 else [])
        self.add(lits[0] if b else -lits[0])
    def word(self,d):return [self.var() for i in range(d)]
    def fix(self,word,value):
        for i,v in enumerate(word):self.add(v if value>>i&1 else -v)
    def lt(self,L,R):
        # Existence of a most significant pivot (L=0,R=1) with all larger bits equal.
        z=self.word(len(L));self.add(*z)
        for i,t in enumerate(z):
            self.add(-t,-L[i]);self.add(-t,R[i])
            for a,b in zip(L[i+1:],R[i+1:]):
                self.add(-t,-a,b);self.add(-t,a,-b)
def synth(name,n,outs,k,truth,polar=0,budget=1500,pins=(),unique=False):
    st=time.monotonic();q=Query()
    A=[q.word(n) for _ in range(k)]
    B=[q.word(n) for _ in range(k)]
    W=[q.word(outs) for _ in range(k)]
    for i,(a,b,w) in enumerate(zip(A,B,W)):
        q.add(*w);q.add(*a);q.add(*b)
        if i<len(pins):
            l,r,z=pins[i];q.fix(a,l);q.fix(b,r);q.fix(w,z)
        elif not polar:
            # quotient by GL2(2) on each wedge
            q.lt(a,b);q.lt(b,[q.XOR(x,y) for x,y in zip(a,b)])
        if unique and i>len(pins):q.lt(W[i-1],w)
    for i,j in combinations(range(n),2):
        if polar and not i<polar<=j:continue
        targets=truth(i,j)
        h=[q.XOR(q.AND(a[i],b[j]),q.AND(a[j],b[i])) for a,b in zip(A,B)]
        for bit in range(outs):
            q.eq([q.AND(w[bit],p) for w,p in zip(W,h)],targets>>bit&1)
    q.s.conf_budget(budget)
    res=q.s.solve_limited()
    report=dict(name=name,input_bits=n,outputs=outs,ands=k,projection=polar,unique_weights=unique,
                pins=len(pins),variables=q.n,clauses=q.clauses,conflict_budget=budget,stats=q.s.accum_stats(),
                result='UNKNOWN' if res is None else 'SAT' if res else 'UNSAT',seconds=time.monotonic()-st)
    if res:
        vals=set(q.s.get_model())
        def decode(w):return sum((z in vals)<<i for i,z in enumerate(w))
        t=[(decode(a),decode(b),decode(w)) for a,b,w in zip(A,B,W)]
        for i,j in combinations(range(n),2):
            if polar and not i<polar<=j:continue
            assert value(t,1<<i|1<<j)^value(t,1<<i)^value(t,1<<j)==truth(i,j)
        report['terms']=t
    q.s.delete()
    print(name,report['result'],report['seconds'],flush=True)
    (ROOT/'search'/(name+'.json')).write_text(json.dumps(report,indent=2))
    return res
def field_map(k,m):
    return lambda i,j:mul(1<<i,1<<(j-k),k,m) if i<k<=j else 0
def coupled(i,j):
    if i>=12 or j<12:return 0
    return mul(1<<i,1<<((j-12)%12))<<(0 if j<24 else 12)
def dotted(i,j):
    if i>=24 or j<24 or i//12!=(j-24)//12:return 0
    return mul(1<<(i%12),1<<(j%12))
def main():
    (ROOT/'search').mkdir(exist_ok=True)
    assert synth('check4',4,2,3,field_map(2,7),budget=20000) is True
    assert synth('check4neg',4,2,2,field_map(2,7),budget=20000) is False
    assert synth('check8pol',6,3,4,field_map(3,11),polar=3,budget=20000) is True
    # Distinct output weights are WLOG on the polarized side only when stipulated:
    # these direct trials deliberately keep all weights free.
    for r in (24,22):
        synth(f'pol{r}',24,12,r,field_map(12,0x1053),polar=12,budget=20000)
    synth('mc41',24,12,41,field_map(12,0x1053),budget=12000)
    # The 83-AND trials pin no prefix and allow arbitrary mixed controls.
    synth('coupled83',36,24,83,coupled,budget=2500)
    synth('dot83',48,12,83,dotted,budget=2500)
if __name__=='__main__':main()
