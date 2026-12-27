# SPDX-License-Identifier: Apache-2.0
"""Shared two-scalar border over five rational and three degree-two places."""
from functools import cache
from tensor import lift,check,mul
import os

@cache
def plan():
    groups,_=lift()
    lin=check(sum(groups,[]))
    return groups,lin

def accumulate(b,xs,ys,targets):
    from polarized_gf16_kernels import _emit_same_reg_fanout as emit
    (cross,lhs,rhs),lin=plan()
    # X-only corrections, including their ANF diagonal
    for x,row in zip(xs,targets,strict=True):
        for j,w in enumerate(lin[:12]):
            for dest in row:
                for k in range(12):
                    if w>>k&1:b.cx(x[j],dest[k])
        for u,v,w in lhs:emit(b,x,u,v,row,[w]*len(row))
    for j,y in enumerate(ys):
        dst=[row[j] for row in targets]
        for i,w in enumerate(lin[12:]):
            for t in dst:
                for k in range(12):
                    if w>>k&1:b.cx(y[i],t[k])
        for u,v,w in rhs:emit(b,y,u>>12,v>>12,dst,[w]*len(dst))
        for x,t in zip(xs,dst,strict=True):
            xy=[*x,*y]
            for u,v,w in cross:emit(b,xy,u,v,[t],[w])

def install(f,counts):
    def pair(b,A,H,Q,U,S):
        assert len(A)==18 and len(U)==len(S)==17
        accumulate(b,[H,Q],A[:-1],[U,S])
        counts['pair67_border']+=1
    f['_border']=pair
