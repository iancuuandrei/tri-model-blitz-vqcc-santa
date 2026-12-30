# SPDX-License-Identifier: Apache-2.0
"""A calibrated XOR of already computed digits. Each tap is uncomputed by
the inverse. The selector has no dependence on the idle wire itself."""
import numpy as np
from numeric import main

TAPS = {'seed': (18, 15, 14, 13, 12, 10, 8, 7, 6, 2), 'v': (0, 3, 4, 5, 6), 'init': (19,), 'orient16': (14,), 'post16': (18, 20, 23), 'orient15': (14,), 'post15': (18, 19, 20, 21), 'orient14': (14,), 'post14': (18, 20, 21, 22, 23), 'post13': (15, 19, 20), 'post12': (14, 15, 18, 20, 21), 'post11': (14, 15, 16, 17, 19), 'post10': (13, 15, 16, 17, 18, 19), 'post9': (13, 14, 16, 17, 18), 'post8': (10, 11, 13, 14, 15, 17), 'post7': (13, 15, 16), 'post6': (8, 11, 12, 13, 14), 'post5': (9, 11, 13), 'post4': (7, 8, 9, 10, 11, 12), 'post3': (5, 6), 'post2': (7,), 'post1': (4, 5, 6, 8, 9, 10)}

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
