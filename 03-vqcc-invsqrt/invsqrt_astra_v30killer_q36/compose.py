# SPDX-License-Identifier: Apache-2.0
"""Retain each child quadratic until its parent has been measured."""
from core import *
from emit import control,plain,program,evaluate
from logic import factors

def compose(c,ws,t,cuts):
    groups=[]
    for sels,q in cuts:
        if len(sels)==1:groups.append([])
        assert len(sels)==1+len(groups[-1])
        groups[-1].append((sels[-1],q))
    for group in groups:
        def remove(u,q,v=None,ctl=None):
            m=c.hmr(u)
            plain(c,None,ws,q,m)
            if v is not None:
                with control(c,ws,ctl) as b:c.cz(b,v,m)
            c.free_([u])
            return m
        if len(c.free)>=len(group):
            tmp=c.alloc(len(group))
            for j in reversed(range(len(group))):
                sel,q=group[j];a=tmp[j]
                plain(c,a,ws,q)
                with control(c,ws,sel) as b:c.ccx(a,b,t if j==0 else tmp[j-1])
            for i,(_,q) in enumerate(group):
                if i+1<len(group):
                    remove(tmp[i],q,tmp[i+1],group[i+1][0])
                else:remove(tmp[i],q)
            continue
        assert len(group)==3 and len(c.free)==2
        (a,x),(b,y),(d,z)=group
        u,v=c.alloc(2)
        plain(c,u,ws,z)
        plain(c,v,ws,y)
        with control(c,ws,d) as r:c.ccx(u,r,v)
        remove(u,z)
        c.reclaim([u])
        plain(c,u,ws,x)
        with control(c,ws,b) as r:c.ccx(v,r,u)
        with control(c,ws,a) as r:c.ccx(u,r,t)
        remove(u,x,v,b)
        m=remove(v,y)
        # Pay d*z by Z and CZ for affine terms and one conditional product per quadratic term.
        lin,prod=factors(z)
        for i in lin:
            if i<0:
                with control(c,ws,d) as r:c.z(r,m)
            else:
                if d[1]:c.z(ws[i],m)
                for k in d[0]:
                    if k==i:c.z(ws[i],m)
                    else:c.cz(ws[k],ws[i],m)
        for f,g in prod:
            evaluate(c,ws,f,g,lambda x,y:c.cand_compute(x,y,u,m))
            with control(c,ws,d) as r:c.cz(r,u,m)
            evaluate(c,ws,f,g,lambda x,y:c.cand_erase(x,y,u,m))

