# SPDX-License-Identifier: Apache-2.0
"""Supplemental 15-group split pilots. Run from work with source compiler on PYTHONPATH."""
from loader import *
from bank import lookup,measure
import triplet
def four(H,J,terms,twist):
    # Groups of four high indices. One extra high product encodes the t0*t1 coefficient.
    full=(1<<H)-1
    def mon(m):return sum(int(i&m==m)<<i for i in range(H))
    base={128:full,**{j+3:mon(1<<j)for j in range(8)}}
    q=base.copy();ev=[];tower=[]
    first=11+J*7
    def add_product(x,y,i):
        S=lookup(q);a,b=solve(S,x),solve(S,y)
        assert a and b
        ev.append(('A',i,a,b,x&y));q[i]=x&y
    for m in range(1,64):
        if m.bit_count()==1:continue
        u=m&-m;v=m^u;slot=first+len(tower)
        add_product(mon(u),mon(v),slot);tower.append(slot)
    t0,t1=mon(64),mon(128)
    top=t0&t1
    slot=first+len(tower);add_product(t0,t1,slot);tower.append(slot)
    cache=lookup(q)
    def rebase():
        for ctrl in bits(solve(cache,pattern(H))):
            for dest in bits(twist):ev.append(('X',dest) if ctrl==128 else ('C',ctrl,dest))
    rebase()
    free=[i for i in range(first,128) if i not in q]
    ev.append(('L',free[:4]))
    def need(z,i):
        a,b,c,d=[(z>>(64*m))&((1<<64)-1)for m in range(4)]
        expand=lambda v:v*sum(1<<(64*r)for r in range(4))&full
        u,v=expand(a^c),expand(a^b)
        x,y=t0^u,t1^v
        add_product(x,y,i)
        rest=z^(x&y)
        correction=expand(rest&((1<<64)-1))
        assert not (rest^correction)&(full^top)
        expr=solve(cache,correction)^(1<<i)
        residue=rest^correction
        if residue:
            add_product(expand(residue>>192),top,i+1)
            expr^=1<<(i+1)
        return expr
    for y,z,h,g,fan in terms:
        a=need(h,free[4]);b=need(g,free[6])
        ev.append(('P',y,z,a,b,fan,free[8]))
        for i in free[4:8]:
            if i in q:ev.append(measure(q,i,H))
    ev.append(('D',));rebase()
    for i in reversed(tower):ev.append(measure(q,i,H))
    return base,ev,dict(H=H,initial=len(tower),high=sum(v[0]=='A' for v in ev))
if __name__=='__main__':
    triplet.table=four
    for J in [5,6]:
        for low in [3,4]:
            compile_file('r15-28joint','r15pilot'+str(J)+str(low),J,low,'fold',1)
