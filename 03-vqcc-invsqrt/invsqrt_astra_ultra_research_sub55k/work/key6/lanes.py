# SPDX-License-Identifier: Apache-2.0
"""Basis orientation for scale tests."""
from contextlib import contextmanager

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
