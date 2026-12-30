# SPDX-License-Identifier: Apache-2.0
"""A calibrated XOR of already computed digits. Each tap is uncomputed by
the inverse. The selector has no dependence on the idle wire itself."""
import numpy as np
from numeric import main

TAPS = {'const': (0,), 'seed': (11, 10, 9, 8, 7, 5, 4, 2, 1), 'v': (2, 6), 'init': (22, 23), 'post16': (18, 21, 22), 'orient15': (14,), 'post15': (19, 20), 'orient14': (14,), 'post14': (16, 18, 20, 21, 23), 'post13': (15, 16, 17, 20, 21), 'post12': (14, 15, 16, 18, 19, 20, 21), 'post11': (17, 18, 19), 'post10': (14, 17), 'post9': (13, 14, 17, 18), 'post8': (10, 15, 17), 'post7': (11, 13), 'post6': (12, 13), 'post5': (8, 10, 12, 13, 14), 'post4': (6, 11, 12), 'post3': (10, 11), 'post2': (4, 6, 7, 8, 9, 10), 'post1': (3, 5)}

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
