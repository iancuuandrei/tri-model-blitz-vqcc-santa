# SPDX-License-Identifier: Apache-2.0
from limited import *
import math,itertools,collections
def nc(n):
    if not n:
        yield []
        return
    for b in range(1,n,2):
        for a in nc(b-1):
            for c in nc(n-b-1):
                yield [(0,b)]+[(i+1,j+1) for i,j in a]+[(i+b+1,j+b+1)for i,j in c]
def maps(edges):
    M=list(range(11))
    for a,b in edges:M[a]=b;M[b]=a
    return [M[-1]]+M[:-1],M,M[1:10]+[M[0],M[10]]

