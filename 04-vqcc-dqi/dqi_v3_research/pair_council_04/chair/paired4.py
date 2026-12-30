# SPDX-License-Identifier: Apache-2.0
"""Transposed cofactor evaluation and 3-word Galois update, gate replay of the exact 17 blocks."""
import sys
from collections import Counter
from three_factor import OLD
from transpose import lower,transfer,packet,TREES,price,prepared
from update4 import plans
sys.path.insert(0,str(OLD/"chair"))
from locator import Work,step,plan,count

P=plans()
def sums():
    return dict(dual=sum(8*price(t)+468 for m,t in TREES.items()),updates=sum(4*p['T'] for p in P.values()))
class Paired(Work):
    def unscale(self,back):
        m=self.m
        b,v,a,u=self.words[m:m+4];d=self.words[37:37+m]
        before=self.o.copy()
        for x,g in [(a,u),(b,v)]:
            check=[self.v[w] for v in d for w in v]
            transfer(self,d,x,g,not back)
            assert [self.v[w] for v in d for w in v]==check
        delta=self.o-before
        assert count(delta)==4*price(TREES[m])+234
    def update(self,x,g):
        record=P[self.m]
        if record["plan"] is None:
            super().update(x,g)
            return
        before=self.o.copy()
        self.add(g,self.words[0])
        slots={("A",):x,("G",):g}
        for op,*args in record["plan"]:
            if op=="ALLOC_U3":slots[("U3",)]=self.product(x,0,x,1)
            elif op=="FREE_U3":self.product(x,0,x,1,erase=slots.pop(("U3",)))
            elif op=="ALLOC":slots[args[0]]=self.alloc(12)
            elif op=="HMR_FREE":
                key,u,y,b=args
                self.product(slots[u],0,slots[y],b,erase=slots.pop(key))
            else:
                assert op=="BURST"
                u,y,targets=args
                pattern=tuple(sorted((b,len(v)) for b,v in targets.items()))
                output=[self.words[w[1]] if w[0]=="R" else slots[w] for b,_ in pattern for w in targets[b]]
                factors,_=prepared(pattern)
                matrix=[(a,[j+12 for j in c],[j+24 for j in dst]) for a,c,dst in factors]
                lower(self,matrix,slots[u]+slots[y]+sum(output,[]))
        delta=self.o-before
        assert len(slots)==2 and count(delta)==record["T"] and delta["HMR"]==record["HMR"]
def paired_gates(Q,n,m,back):
    bills=[]
    def machine(data,bulk):
        t=Paired(data,n,m)
        if bulk:t.bulk(back)
        else:t.run_tellegen_lagrange(plan(m),reverse=back)
        t.stage("transposed evaluations and amplitude updates" if bulk else "joint contractions")
        bills.append(t.summary())
        return t.output()
    Q=machine(Q,back)
    packet=Q[m:m+4]
    out,b=step(packet if back else packet[2:]+packet[:2],n,back)
    bills.append(b)
    Q[m:m+4]=out[2:]+out[:2] if back else out
    Q=machine(Q,not back)
    total=sum((Counter(p['ops']) for p in bills),Counter())
    expected=42*(m+1)+4*price(TREES[m])+234+2*P[m]['T']+288+int(back)
    assert count(total)==expected and max(b['Q'] for b in bills)==876
    return Q,total
