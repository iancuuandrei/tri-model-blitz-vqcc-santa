# SPDX-License-Identifier: Apache-2.0
"""Charge-preserving transforms for the upper bits of the signed correction."""
from core import *
from emit import program, CP,emit_cuts
from hsearch import spec
def correction():return spec(8,13,4,-4,0)
def fold(c,T,n):
    for w in T[-1-n:-1]:c.cx(T[-1],w)
    return T[-1-n:-1]
def upper(c,T,lo,hi):
    CP.emit_acc(c,program('lift'),lo+fold(c,T,3),hi,len(c.free))
    fold(c,T,3)

