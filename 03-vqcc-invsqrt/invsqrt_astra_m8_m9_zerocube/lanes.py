# SPDX-License-Identifier: Apache-2.0
"""Six four-way rotations, with moving thresholds and measured token products."""
from core import *
from contextlib import contextmanager
from logic import plain
from itertools import combinations

def stage1(c,word,F):
    a,b=F[:2]
    for g in range(6):
        i=1+4*g
        u,w,x,z=word[i:i+4]
        c.cx(u,x); c.cx(w,z)
        c.ccx(b,x,u)
        c.cx(a,b); c.ccx(b,z,w); c.cx(a,b)
        c.cswap(a,u,w)
        c.cswap(a,x,z)
        c.cx(u,x); c.cx(w,z)

@contextmanager
def pair(c,F,value):
    a,b=F
    if not value&1:c.x(a)
    if not value&2:c.x(b)
    yield a,b
    if not value&2:c.x(b)
    if not value&1:c.x(a)

def step(c,F,r):
    a,b,l,h=F
    with pair(c,[a,b],r) as args:
        t=c.and_compute(*args)
        c.ccx(t,l,h)
        c.cx(t,l)
        c.and_erase(*args,t)

