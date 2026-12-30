# SPDX-License-Identifier: Apache-2.0
"""Fold C modulo the extracted quadratic once. Cross the root conversion with that polynomial remainder live."""
from paired4 import Paired,plan,count,step,P,Counter
from split4 import stencil

def remainder(t,s,p,c,restore):
    m=len(c);assert m>=3 and m%2
    # In the transformed array: c0+c1 X is the remainder, and c2.. are the quotient.
    def last():
        t.product(s,0,c[-1],0,target=c[-2])
        t.add(p,c[-2])
    if not restore:
        t.add(s,c[-1]);last()
        for j in reversed(range(1,m-2,2)):stencil(t,s,p,c,j,False)
        t.product(p,0,c[2],0,target=c[0])
    else:
        t.product(p,0,c[2],0,target=c[0])
        for j in range(1,m-2,2):stencil(t,s,p,c,j,True)
        last();t.add(s,c[-1])
def active_pair(t,back):
    m=t.m
    b,v,a,u=t.words[m:m+4];d=t.words[37:37+m]
    def qchange():
        p=t.product(a,0,b,0)
        t.add(a,b)
        remainder(t,b,p,d,restore=not back)
        t.add(a,b)
        t.product(a,0,b,0,erase=p)
    if back:t.update(b,v);t.update(a,u)
    if m==1:t.unscale(back)
    else:
        if back:qchange()
        t.product(a,0,d[1],0,target=d[0])
        t.scale(d[0],[u],divide=not back)
        t.add(a,b);t.product(b,0,d[1],0,target=d[0]);t.add(a,b)
        t.scale(d[0],[v],divide=not back)
        t.product(b,0,d[1],0,target=d[0])
        if not back:qchange()
    if not back:t.update(a,u);t.update(b,v)
def inactive_pair(t,back):
    m=t.m
    if not back:t.run_tellegen_lagrange(plan(m),reverse=False)
    if m>1:remainder(t,t.words[m+2],t.words[m+3],t.words[37:37+m],restore=back)
    if back:t.run_tellegen_lagrange(plan(m),reverse=True)
def shared_gates(Q,n,m,back):
    bills=[]
    def machine(data,bulk):
        t=Paired(data,n,m)
        (active_pair if bulk else inactive_pair)(t,back)
        t.stage("shared polynomial remainder")
        bills.append(t.summary())
        return t.output()
    Q=machine(Q,back)
    block=Q[m:m+4]
    out,b=step(block if back else block[2:]+block[:2],n,back)
    bills.append(b)
    Q[m:m+4]=out[2:]+out[:2] if back else out
    Q=machine(Q,not back)
    total=sum((Counter(p['ops']) for p in bills),Counter())
    evaluation=234+(42*(3*m-1) if m>1 else 0)
    expected=42*(m+1)+evaluation+2*P[m]['T']+288+int(back)
    assert count(total)==expected and max(b['Q'] for b in bills)==876
    return Q,total
