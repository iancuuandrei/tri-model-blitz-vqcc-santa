# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""A calibrated XOR of already computed digits. Each tap is uncomputed by
the inverse. The selector has no dependence on the idle wire itself."""
import numpy as np
from numeric import main

TAPS = {'const': (0,), 'seed': (19, 18, 15, 9, 8, 7, 6, 5, 3), 'v': (0, 1, 3, 5, 6), 'init': (19, 21, 22), 'orient16': (14,), 'post16': (19, 22), 'orient15': (14,), 'post15': (17, 19, 21, 22, 23), 'post14': (17, 20, 21), 'post13': (17, 21), 'post12': (17, 20), 'post11': (14, 15, 16, 17, 18, 19, 20), 'post10': (15, 16, 17, 18), 'post9': (11, 12, 14, 15, 18), 'post8': (10, 12, 13, 15, 16, 17), 'post7': (10, 15, 16), 'post6': (8, 13), 'post5': (7, 8, 10, 11, 12, 13), 'post4': (7, 8, 9, 10, 13), 'post3': (5, 10, 12), 'post2': (6, 7, 9, 10), 'post1': (4, 8, 9)}

def tap(c,key,reg,v,F):
    for i in TAPS.get(key,()):
        if key=='const':
            c.x(reg[0])
        else:
            c.cx((v if key=='v' else F if key=='k' else reg)[i],reg[0])

def folded_bit(q,u,k):
    d=2*q+1
    out=np.zeros_like(u)
    def take(name,x,frame=None):
        for i in TAPS.get(name,()):
            out[:]^=(x>>i)&1
            if frame is not None and i<23:out[:]^=frame
    take('const',1)
    take('seed',u)
    take('v',q)
    take('k',np.minimum(k,7))
    rem=(1<<27)+u-3*d*(1<<17)
    take('init',rem)
    for t in (16,15,14):
        s=(rem>=0).astype(np.int64)
        take('orient'+str(t),rem,s)
        rem=rem-(2*s-1)*(d<<t)
        take('post'+str(t),rem,s)
    for t in range(13,0,-1):
        rem=rem-np.where(rem<0,-d,d)*(1<<t)
        take('post'+str(t),rem)
    return out

def adjusted(q,u,k):
    return main(q,u^folded_bit(q,u,k))
