# SPDX-License-Identifier: Apache-2.0
"""Search for zero-product sign corrections as a linear combination of
Clifford phases at several later instants. Only new directions after a
nonlinear instruction / measurement can add rank.
"""
import numpy as np,re,sys,time,json
from collections import defaultdict,Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'council58'/'skip'/'output'/'invsqrt.kmx'
def packed(v):return int.from_bytes(np.packbits(v,bitorder='little'),'little')
def example():
    return np.r_[np.arange(1,418),np.linspace(418,3133452,2201,dtype=np.int64),
                 np.random.default_rng(42).integers(1,3133453,1987),521286]
class Span:
    def __init__(self):
        self.map={};self.key=[]
    def add(self,v,idx,operand):
        if not v:return
        m=0
        while v:
            k=v.bit_length()
            if k not in self.map:
                self.map[k]=(v,m^(1<<len(self.key)))
                self.key.append((idx,operand))
                return
            x,y=self.map[k];v^=x;m^=y
    def express(self,v):
        m=0
        while v:
            k=v.bit_length()
            if k not in self.map:return None
            x,y=self.map[k];v^=x;m^=y
        return [self.key[i]for i in range(len(self.key)) if m>>i&1]
def parse(lines):
    cmd=[]
    for s in lines:
        t=s.split()
        cmd.append((t[0],[int(i[1:]) for i in t[1:] if i[0]=='q'],[int(i[1:])for i in t[1:] if i[0]=='b']))
    return cmd
def trace(cmd,x,n=36):
    one=(1<<len(x))-1
    w=[packed((x>>i)&1) for i in range(n)]
    inv=set();stack=[]
    taken={};states=[];meas={};debt=set();todos=defaultdict(list)
    for j,(op,q,b) in enumerate(cmd):
        if op=='BIT_INVERT':inv.symmetric_difference_update(b);debt.add(b[0])
        if op=='PUSH_CONDITION':stack.append(b[-1]);continue
        if op=='POP_CONDITION':stack.pop();continue
        if op=='HMR' and not stack:meas[b[0]]=(j,w[q[0]])
        ctrl=b[-1] if b and op not in ('HMR','BIT_INVERT')else None
        if ctrl is not None:
            todos[ctrl].append(j)
            if op in ('CCX','CCZ','CSWAP'):debt.add(ctrl)
        if any(s not in inv for s in stack) or ctrl is not None and ctrl not in inv:continue
        if op=='X':w[q[0]]^=one
        elif op=='CX':w[q[1]]^=w[q[0]]
        elif op=='SWAP':w[q[1]],w[q[0]]=w[q[0]],w[q[1]]
        elif op=='HMR':
            states.append((j,w[:],q));w[q[0]]=0
        elif op=='CCX':
            a,b0,c=q;states.append((j,w[:],[c]));w[c]^=w[a]&w[b0]
        elif op=='CSWAP':
            a,b0,c=q;states.append((j,w[:],[b0,c]));v=w[a]&(w[b0]^w[c]);w[b0]^=v;w[c]^=v
    assert all(w[i]==packed((x>>i)&1)for i in range(n))
    return states,{k:meas[k]for k in debt if k in meas},todos
def scan(cmd,length=407):
    x=example();one=(1<<len(x))-1
    states,debt,todos=trace(cmd,x)
    print('costly branches',len(debt),flush=True)
    stats=[]
    for start in range(0,len(cmd),length):
        hits=[]
        items=[(k,i,v)for k,(i,v) in debt.items() if start<=i<start+length]
        if not items:continue
        s=Span()
        ix=start+length*2
        # Expand in chronological order from each bucket's last outcome.
        # Row mixing is allowed, but a phase cannot precede its control.
        rows=[(idx,w,change)for idx,w,change in states if start<=idx<=ix]
        if not rows:continue
        s.add(one,rows[-1][0],[])
        for j,(idx,w,change) in enumerate(reversed(rows)):
            keep=list(range(len(w))) if not j else change
            for k,i,v in items:
                if i!=idx:continue
                sol=s.express(v)
                if sol is not None:hits.append(dict(m=k,start=i,end=todos[k][-1],sol=sol))
            for a in keep:
                if w[a]:
                    s.add(w[a],idx,[a])
                    for b in range(len(w)):
                        if a!=b:s.add(w[a]&w[b],idx,[a,b])
            if len(s.key)>=len(x)-16:break
        print(start,len(items),len(s.key),'hits',[(i['m'],len(i['sol'])) for i in hits],flush=True)
        stats+=hits
    return stats
if __name__=='__main__':
    data=scan(parse(BASE.read_text().splitlines()))
    (ROOT/'free_signs.json').write_text(json.dumps(data,indent=2))

