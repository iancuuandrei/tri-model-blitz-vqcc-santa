# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""A calibrated XOR of already computed digits. Each tap is uncomputed by
the inverse. The selector has no dependence on the idle wire itself."""
import numpy as np
from numeric import main

TAPS = {'seed': (17, 16, 11, 9, 7, 6, 5, 4, 3, 1), 'v': (2, 5), 'k': (2,), 'init': (19, 20, 21), 'orient16': (14,), 'post16': (18, 19, 20, 21), 'post15': (19, 20, 21, 22), 'post14': (17, 19, 20, 22), 'post13': (16, 17, 18, 21), 'post12': (17, 20), 'post11': (13, 14, 17, 18, 19), 'post10': (14, 16, 19), 'post9': (13, 17), 'post8': (10, 11, 12, 16), 'post7': (11, 13, 14, 16), 'post6': (8, 12, 14, 15), 'post5': (7, 9, 10, 13, 14), 'post4': (6, 8, 12, 13), 'post3': (6, 11, 12), 'post2': (5, 6, 7, 9, 10), 'post1': (4, 5, 6, 7)}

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
