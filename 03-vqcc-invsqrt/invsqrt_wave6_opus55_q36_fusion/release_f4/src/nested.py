# SPDX-License-Identifier: Apache-2.0
"""One spare wire for a degree-four digit, with a conditioned phase repair."""
from core import *
from logic import plain,evaluate,factors
from contextlib import contextmanager
import json

@contextmanager
def control(c,ws,selection):
    (j,*rest),inv=selection
    a=ws[j]
    for k in rest:c.cx(ws[k],a)
    if inv:c.x(a)
    yield a
    if inv:c.x(a)
    for k in reversed(rest):c.cx(ws[k],a)

def nested(c,ws,t,name):
    assert name=='w23'
    from formulae import high_forms,selectors
    from polynomial import quadratic_forms
    l,k=selectors
    q0,q1,q2=quadratic_forms(high_forms)
    z=c.alloc()[0]
    plain(c,t,ws,q2)
    plain(c,z,ws,q1)
    with control(c,ws,k) as v:c.ccx(t,v,z)
    m=c.hmr(t);plain(c,None,ws,q2,m)
    plain(c,t,ws,q0)
    with control(c,ws,l) as u:c.ccx(u,z,t)
    m=c.hmr(z);plain(c,None,ws,q1,m)
    lin,prod=factors(q2)
    # Repay K*Q2 as quadratic phases plus conditioned temporary ANDs.
    for i in lin:
        if i<0:
            with control(c,ws,k) as u:c.z(u,m)
        else:
            if k[1]:c.z(ws[i],m)
            for j in k[0]:
                if j==i:c.z(ws[i],m)
                else:c.cz(ws[i],ws[j],m)
    for a,b in prod:
        evaluate(c,ws,a,b,lambda x,y:c.cand_compute(x,y,z,m))
        with control(c,ws,k) as u:c.cz(u,z,m)
        evaluate(c,ws,a,b,lambda x,y:c.cand_erase(x,y,z,m))
    c.free_([z])
