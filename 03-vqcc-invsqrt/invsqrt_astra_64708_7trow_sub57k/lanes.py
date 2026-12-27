# SPDX-License-Identifier: Apache-2.0
"""Six four-way rotations, with moving thresholds and measured token products."""
from core import *
from contextlib import contextmanager
from logic import plain
from itertools import combinations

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
