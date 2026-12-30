# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""A calibrated XOR of already computed digits. Each tap is uncomputed by
the inverse. The selector has no dependence on the idle wire itself."""
import numpy as np
from numeric import main

TAPS = {'const': (0,), 'seed': (17, 16, 15, 13, 10, 8, 7, 5, 3), 'v': (3, 5), 'init': (20, 21, 22, 23), 'post16': (20, 23), 'post15': (17, 18, 19, 22, 23), 'post14': (17, 21, 22, 23), 'post13': (16, 21), 'post12': (17, 19, 21), 'post11': (14, 17, 18, 20), 'post10': (13, 16, 17, 18), 'post9': (11, 12, 14, 15, 16, 17), 'post8': (11, 13, 15, 16), 'post7': (11, 13, 15), 'post6': (8, 12, 14, 15), 'post5': (7, 9, 12, 13, 14), 'post4': (7, 8, 9, 12, 13), 'post3': (6, 8, 11, 12), 'post2': (5, 9, 11), 'post1': (3, 7, 8)}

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
