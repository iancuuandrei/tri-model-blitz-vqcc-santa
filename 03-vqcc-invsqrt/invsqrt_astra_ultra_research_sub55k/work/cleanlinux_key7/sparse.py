# SPDX-License-Identifier: Apache-2.0
"""Polynomial schedules for the narrow sign and inverse-digit circuits."""
from logic import evaluate
from core import ONE

def term(c,x,A,B,t=None,phase=None):
    if phase is None:
        evaluate(c,x,A,B,lambda a,b:c.ccx(a,b,t))
    else:
        evaluate(c,x,A,B,lambda a,b:c.cz(a,b,phase))

def small(c,x,t,key):
    # With inputs numbered in formula order find two product features A,B
    # such that the target is linear + two products, one using each.
    # The first product is replayed after B is measured. Both uses of A
    # are paid locally in the same branch.
    if key=='w23':
        a=([0,1,4,5],[2,3,4,5])
        b=([1,2,6],[4,5,6])
        lin=[3,5,7]
        first=([0,2,3,7],[1])
        last=([3,5,6],[4,5])
    else:
        assert key=='q19'
        a=([0,1,5],[2,3,4,5])
        b=([0,1,2,4,6],[5,6])
        lin=[0,1,2,3,6,7]
        first=([2,3,5,7],[4])
        last=([0,3,6],[1,3,6])
    h=c.alloc()[0]
    term(c,x,*a,t)
    term(c,x+[t],*b,h)
    p=c.hmr(t);term(c,x,*a,phase=p)
    term(c,x+[None,h],*first,t)
    if 7 in lin:c.cx(h,t)
    p=c.hmr(h)
    term(c,x,*a,h)
    term(c,x+[h],*b,phase=p)
    term(c,x+[h],*last,t)
    if 6 in lin:c.cx(h,t)
    p=c.hmr(h);term(c,x,*a,phase=p);c.free_([h])
    for j in lin:
        if j<6:c.cx(x[j],t)

def restore_top(c,x,t):
    # Hold a=m0, b=m0+m1. Overwrite a by m0+m2 since m2 only needs b.
    # The measurement of b needs m0 only on the active outcomes.
    a,b=c.alloc(2)
    m0=([0,1,2,4,5,6],[3,5,6])
    m1=([0,1],[2,4,7])
    m2=([0,3,7],[5,6,7])
    term(c,x,*m0,a)
    term(c,x+[a],*m1,b)
    c.cx(b,t);c.cx(a,b)
    term(c,x+[b],*m2,a)
    term(c,x,[1,3],[2,4],t)
    term(c,x+[b],[1,3,4,5,7],[2,7],t)
    term(c,x+[b,a],[0,4,5,8],[2,5,6,7],t)
    c.xor(t,x[0],x[1],x[4],x[5])
    p=c.hmr(a)
    term(c,x,*m0,phase=p)
    term(c,x+[b],*m2,phase=p)
    g=c.hmr(b)
    term(c,x,*m0,phase=g)
    evaluate(c,x,*m0,lambda u,v:c.cand_compute(u,v,a,g))
    term(c,x+[a],*m1,phase=g)
    evaluate(c,x,*m0,lambda u,v:c.cand_erase(u,v,a,g))
    c.free_([a,b])
