# SPDX-License-Identifier: Apache-2.0
"""Specialize chair/fusion36/reduced.py for a delayed U[2].
The deferred low wire can be borrowed through the leading four rows.
Adapted from the MAIN experiment in grid_terminal. The scale tags in
U[0] and U[1] are kept live, including all x < 256.
"""
from reduced import init,via,program,SPEC,rotate,NW,ONE
from formulae import frame16,frame15,frame14

def prefix(c,v,F,reg,src):
    z=reg[23];debts={}
    spare=reg[2]
    c.free_([spare])
    assert len(c.free)==3
    at=len(c.ops)
    init(c,v,reg)
    def frame(p,ins,flip):
        q=reg[14]
        for w in reg[15:23]:c.cx(q,w)
        if flip:c.x(q)
        via(c,ins,q,p,reg[3:6],initial_zero=False)
        for w in reg[15:23]:c.cx(q,w)
    for t,table in zip((16,15,14),(frame16,frame15,frame14)):
        frame(table,v[::-1][:4]+[z],t==16)
        debts[t]=NW.fwd(c,src,reg[t:],None)
    c.x(z)
    frame(program('w23'),v[::-1][:5]+[z],False)
    c.x(z)
    for w in reg[13:23]:c.xor(w,ONE,z)
    debts[13]=NW.fwd(c,src,reg[13:23],None)
    for w in reg[13:23]:c.xor(w,ONE,z)
    top=c.bit()
    c.join_sign=c.bit()
    def reverse():
        c.free_([z])
        pivot=reg[13]
        def frame_side():
            for w in reg[14:22]:c.cx(pivot,w)
            c.z(pivot,top)
            for a in (v[3],v[4],reg[22]):c.cz(pivot,a,c.join_sign)
        frame_side()
        c.x(reg[22])
        via(c,v[::-1][:6]+[reg[22]],pivot,program('w22'),reg[3:6],initial_zero=False)
        c.x(reg[22])
        frame_side()
        assert len(c.free)==4
        for t in (13,14,15,16):
            tgt=reg[t:23]
            debt=debts[t]
            c.flip(tgt)
            NW.game_add(c,src,tgt,None,debt,4,last_debt=debt.get(len(tgt)-1))
            c.flip(tgt)
            charges=[m for j,m in c.owed.items() if t>=j]
            def side():
                for w in reg[14:22]:c.cx(pivot,w)
                for m in charges:c.z(pivot,m)
            side()
            spec=SPEC[t]
            rotate(c,v[8-spec[1]:]+[reg[22]],pivot,spec)
            if t==16:c.x(pivot)
            side()
        i=len(c.ops)
        init(c,v,reg[:23])
        undo=c.rev(c.ops[i:])
        del c.ops[i:]
        c.ops.extend(undo)
        c.reclaim([z])
    c.install(at,reverse)
    c.reclaim([spare])
    c.extra.append(z)
    return z,top
