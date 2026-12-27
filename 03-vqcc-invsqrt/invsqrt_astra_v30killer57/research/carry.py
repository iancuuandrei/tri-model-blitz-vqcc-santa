# SPDX-License-Identifier: Apache-2.0
"""Two reusable carry bits, exact symbolic branch proof, and a finite signed DD6 interface."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from arithmetic import N,front,pair_table,main,reference,top_check
from angles import lp
OUT=Path(__file__).resolve().parent.parent/'receipts'
OUT.mkdir(exist_ok=True)
class Add:
    def __init__(self):
        self.ops=[];self.next=0
    def gate(self,g,*v,b=None):
        assert len(v)==len(set(v))
        self.ops.append((g,v,b))
    def cx(self,u,v):
        if u is not None:self.gate('CX',u,v)
    def measure(self,w):
        b=self.next;self.next+=1;self.gate('HMR',w,b=b);return b
    def maj(self,i,c,t):
        a=9+i if i<2 else None
        if a is None:self.gate('CCX',c,i,t)
        else:
            self.cx(c,a);self.cx(c,i);self.gate('CCX',a,i,t);self.cx(c,i);self.cx(c,a);self.cx(c,t)
    def basis(self,i,c,reverse=False):
        if i>=2:return c,i
        a=i+9
        if not reverse:self.cx(a,i)
        self.cx(c,a)
        if reverse:self.cx(a,i)
        return a,i
    def setcarry(self,i,c,t):
        a,d=self.basis(i,c)
        self.gate('CCX',a,d,t);self.basis(i,c,True);self.cx(c,t)
    def phase(self,i,c,b=None):
        if c is not None:self.gate('Z',c,b=b)
        a,d=self.basis(i,c);self.gate('CZ',a,d,b=b);self.basis(i,c,True)
    def clear(self,i,c,t):
        self.cx(c,t);m=self.measure(t)
        a,d=self.basis(i,c);self.gate('CZ',a,d,b=m);self.basis(i,c,True)
    def paytwo(self,i,c):
        # c[i+2] written in terms of c[i], the sum digits and the two addends.
        self.phase(i+1,c)
        if i+1<2:self.cx(10,i+1)
        self.gate('X',i+1)
        a,d=self.basis(i,c);self.gate('CCZ',a,d,i+1);self.basis(i,c,True)
        self.gate('X',i+1)
        if i+1<2:self.cx(10,i+1)
    def repair(self,G):
        for j in sorted(G,reverse=True):
            self.gate('PUSH_CONDITION',b=G[j])
            debt={};c={0:None};L=j-2
            for i in range(1,L+1):
                c[i]=11+(i-1)%2
                self.setcarry(i-1,c[i-1],c[i])
                if i in G:self.gate('Z',c[i],b=G[i])
                if 2<=i<L:
                    if i==2:self.clear(0,None,c[1])
                    else:debt[i-1]=self.measure(c[i-1])
            if j-1 in G:self.phase(j-2,c[L],G[j-1])
            self.paytwo(j-2,c[L])
            if L:self.clear(L-1,c[L-1],c[L])
            if L>=2:
                if L==2:self.clear(0,None,c[1])
                else:debt[L-1]=self.measure(c[L-1])
            if debt:self.repair(debt)
            for k in G:
                if k<j:self.gate('BIT_STORE0',G[k])
            self.gate('POP_CONDITION')
    def build(self):
        debts={};c=None
        for i in range(8):
            t=11+i%2;self.maj(i,c,t)
            if i<2:self.cx(9+i,i)
            if c is not None:
                self.cx(c,i);debts[i]=self.measure(c)
            c=t
        self.cx(c,8);debts[8]=self.measure(c)
        self.cut=len(self.ops)
        for i in range(9):self.gate('X',i)
        self.cx(9,0);G={};c={0:None}
        for i in range(1,8):
            c[i]=11+(i-1)%2;self.setcarry(i-1,c[i-1],c[i])
            self.gate('Z',c[i],b=debts[i])
            if i==1:self.cx(10,i)
            self.cx(c[i],i)
            if 2<=i<7:
                if i==2:self.clear(0,None,c[1])
                else:G[i-1]=self.measure(c[i-1])
        self.cx(c[7],8);self.gate('CCX',c[7],7,8)
        self.phase(7,c[7],debts[8])
        self.clear(6,c[6],c[7]);G[6]=self.measure(c[6])
        self.repair(G)
        for i in range(9):self.gate('X',i)
        return self
    def text(self):
        a=[]
        for g,v,b in self.ops:
            tail=''.join(' '+('b' if g=='BIT_STORE0' else 'q')+str(w) for w in v)
            if b is not None:tail+=(' b' if g=='HMR' else ' if b')+str(b)
            a.append(g+tail)
        return a
def proof(A):
    def planes(x):
        return [int.from_bytes(np.packbits((x>>i)&1,bitorder='little'),'little') for i in range(13)]
    x=np.arange(2048,dtype=np.int64)
    one=(1<<len(x))-1;orig=planes(x);cut=planes((x&~511)|((x+(x>>9))&511))
    stack=[];stop={};guards=set()
    for i,(g,w,b) in enumerate(A.ops):
        if g=='PUSH_CONDITION':stack.append(i);guards.add(b)
        if g=='POP_CONDITION':stop[stack.pop()]=i
    assert not stack
    result=Counter()
    def go(i,q,f,due,phase,cost,depth):
        while i<len(A.ops):
            if i==A.cut:assert q==cut and cost==8
            g,w,b=A.ops[i]
            if g=='HMR':
                v=q[w[0]];q[w[0]]=0
                if b in guards:
                    go(i+1,q[:],{**f,b:1},due.copy(),phase^v,cost,depth+1)
                    depth+=1;f[b]=0
                else:due[b]=v
            elif g=='PUSH_CONDITION':
                if not f[b]:i=stop[i]
            elif g=='BIT_STORE0':f[w[0]]=0
            elif g=='POP_CONDITION':pass
            elif g in ('CZ','Z','CCZ'):
                v=one
                for j in w:v&=q[j]
                if b is None:phase^=v
                elif b in guards:
                    if f[b]:phase^=v
                else:due[b]^=v
                cost+=g=='CCZ'
            else:
                assert g in ('X','CX','CCX') and b is None
                v=one
                for j in w[:-1]:v&=q[j]
                q[w[-1]]^=v;cost+=g=='CCX'
            i+=1
        assert q==orig and not phase and not any(due.values())
        result['probability']+=2.**-depth
        result['expected']+=cost*2.**-depth
        result['leaves']+=1
    go(0,orig[:],{},{},0,0,0)
    assert result['probability']==1 and result['expected']==20.78125
    return dict(result,forward=8,reverse=result['expected']-8,independent_H_K=2048,nonzero_signs=0,
                physical_wires=13,clean_temps=2,measurements=A.next,static_products=sum(g in ('CCX','CCZ') for g,v,b in A.ops))
def test():
    a=Add().build();pr=proof(a)
    print(pr,flush=True)
    (OUT/'adder.kmx').write_text('\n'.join(a.text())+'\n')
    x=np.arange(1,N+1,dtype=np.int64)
    k,d,a,p=front(x,6)
    H,pairs,_=pair_table(6,4)
    h=H[p];u=2*p+h
    s=2*p-1;K=(u>>12)-(s>>12)
    z=(s&4095)+h+1
    assert np.array_equal(z>>12,K)
    print('ranges',K.min(),K.max(),h.min(),h.max(),u.min(),u.max(),flush=True)
    # Use a signed pre-decrement in multiples of two if H can be less than -1.
    delta=-int(h.min())
    for delta in range(0,33):
        s=2*p-delta;K=(u>>12)-(s>>12)
        if K.min()>=0 and K.max()<=3:break
    assert K.min()==0 and K.max()==3
    h0=(s>>12)&511
    assert np.all((((h0+K)&511)<<12 | (u&4095))==(u&((1<<21)-1)))
    ix=np.argsort(u);eq=u[ix][1:]==u[ix][:-1]
    assert np.all(K[ix][1:][eq]==K[ix][:-1][eq])
    # Recovery by comparisons. Count maximal care intervals and give an
    # explicit single-bit dyadic expansion, not a purported lower bound.
    r=[]
    for b in range(2):
        words=u[ix]+(1<<20)
        truth=(K[ix]>>b)&1
        edges=np.flatnonzero(np.diff(truth,prepend=0,append=0))
        left=words[edges[::2]];right=np.append(words,1<<21)[edges[1::2]]
        assert np.all((np.searchsorted(np.sort(np.r_[left,right]),words,side='right')&1)==truth)
        hist=Counter()
        for x0,x1 in zip(left.tolist(),right.tolist()):
            while x0<x1:
                size=min(x0&-x0 if x0 else 1<<21,1<<((x1-x0).bit_length()-1))
                hist[21-(size.bit_length()-1)]+=1;x0+=size
        r.append(dict(runs=len(left),dyadic_controls=dict(hist),one_clean_products=sum(n*(0 if j<2 else 1 if j==2 else 2*j-4) for j,n in hist.items())))
    Y,_=main(d,6,u,rule=9)
    target,tol=reference(x)
    w=(Y<<k)&~1
    fit=lp(w,target,tol,32)
    assert fit['margin']>0
    doc=dict(adder=pr,inputs=N,pairs=pairs,split=12,pre_subtract=delta,K_histogram=np.bincount(K).tolist(),high_add_failures=0,
             recovery_conflicts=0,carry_decoders=r,single_retirement=top_check(d,Y,6),widths=[20,20,21,24],numerical_R32={k:fit[k] for k in ('margin','worst_x','charge','ratio')},
             K_recovery_cost=sum(row['one_clean_products'] for row in r),omitted=['reversible low-word map','pre-subtraction','phase routing and scale tagging on the new word'])
    print(doc,flush=True)
    (OUT/'carry.json').write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':test()
