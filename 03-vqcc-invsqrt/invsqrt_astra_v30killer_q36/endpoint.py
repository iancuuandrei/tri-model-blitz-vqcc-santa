# SPDX-License-Identifier: Apache-2.0
"""Exchange the leading divisor and quotient digits, then pay the measurement signs."""
from core import *
from emit import via,program
from scale import unscale
def recode(c,v,reg):
    c.flip(reg[2:])
    word=reg[2:]
    z=c.alloc()[0]
    from nested import nested
    nested(c,v[::-1][:5]+[word[-1]],z,'y5')
    w=c.alloc()[0]
    via(c,v[::-1][:4]+[z],w,program('y4'),reg[:2])
    c.ccx(v[5],w,v[6]);c.x(v[6])
    word=word+[z,w,v[6]]
    marks=[]
    for q in v[3:6]:
        marks.append(c.hmr(q));c.free_([q])
    def restore():
        for j,q in enumerate(v[3:6]):
            c.reclaim([q])
            ns=word[::-1][:6-j]+[v[j+2]]
            if j==1:
                nested(c,ns,q,'y5')
            else:via(c,ns,q,program('y6' if j==0 else 'y4'),reg[:2])
            c.z(q,marks[j])
        c.x(v[6]);c.ccx(v[5],w,v[6])
        for a,b in [(w,15),(z,14)]:
            c.ops.append(('HMR',a,c.owed[b]));c.free_([a])
        c.flip(reg[2:])
    return word,restore

def endpoint(c,F,v,reg,coeff):
    c.tag('END')
    ledger={}
    i=len(c.ops)
    def record(label):
        nonlocal i
        ledger[label]=c.toffolis_exp(c.ops[i:])
        i=len(c.ops)
    word,restore=recode(c,v,reg);record('digits')
    flags,close=unscale(c,F,word,v,reg[:2]);record('class')
    from router import route
    route(c,flags,word,coeff);record('rotations')
    close();record('unclass')
    restore();record('undigits')
    return ledger

