# SPDX-License-Identifier: Apache-2.0
"""Materialize a calibrated temporal XOR on the idle least significant input."""
from cascade import *
from bus import express,get,main,I
from post import make_post
def install_bus(z,info,inputs=None):
    chosen=[tuple(t) for t in info['taps']]
    cfg={}
    for step,j in chosen:cfg.setdefault(step,[]).append(j)
    w=(get() if inputs is None else inputs)[:255];q=w['q'].astype(I);u=w['U'].astype(I)
    y,r=main(q,u^express(w,chosen))
    a,b,_,_=make_post(q,y,r,log=True)
    (z/'idle.py').write_text('''# SPDX-License-Identifier: Apache-2.0
"""A calibrated XOR of already computed digits. Each tap is uncomputed by
the inverse. The selector has no dependence on the idle wire itself."""
import numpy as np
from numeric import main

TAPS = '''+repr({k:tuple(v) for k,v in cfg.items()})+'''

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
''',encoding='utf-8',newline='\n')
    f=z/'bm.py'
    replace(f,'    init(c,v,reg)',"""    from idle import tap
    for name in ('const','seed','v','k'):tap(c,name,reg,v,F)
    init(c,v,reg)
    tap(c,'init',reg,v,F)""")
    replace(f,'        plus(c,src,reg[t:])',"""        tap(c,'orient'+str(t),reg,v,F)
        plus(c,src,reg[t:])
        tap(c,'post'+str(t),reg,v,F)""")
    replace(f,'        if t == 13:',"""        if t>0:tap(c,'post'+str(t),reg,v,F)
        if t == 13:""")
    replace(z/'oracle.py','    y,r=main(q,u)',"    from idle import adjusted\n    y,r=adjusted(q,u,k)")
    replace(z/'angles.py','    y,_=main(q,2*p+correction()[(p>>7)+2048])',"    from idle import adjusted\n    y,_=adjusted(q,2*p+correction()[(p>>7)+2048],k)")
    f=z/'scale.py'
    replace(f,'    y, r = main(q_in, u)',"    from idle import adjusted\n    y, r = adjusted(q_in, u, k_route)")
    replace(f,'(1203308483, 1499788860, 220579636)',repr(tuple(a)))
    replace(f,'(1462809590, 1365052160, 362454663)',repr(tuple(b)))
    replace(z/'verify_logic.py','    y,r=main(q,u)',"    from idle import adjusted\n    y,r=adjusted(q,u,k)")
    return dict(model=info,POST_Q1=a,POST_Q2_L=b)
def create(name,src='bus_winner'):
    info=json.loads((BASE/'receipts'/(src+'.json')).read_text())['winner']
    z=combined(name,False)
    rotate(z,cert=info['fit'])
    switch(z);static_patch(z)
    report=install_bus(z,info)
    write(name+'_basis',report)
    return z
if __name__=='__main__':create(*sys.argv[1:])
