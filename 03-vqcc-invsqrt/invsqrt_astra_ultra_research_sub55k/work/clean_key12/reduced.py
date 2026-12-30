# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""A prefix using a 24-bit projection on entry and 23 bits in the adjoint.
The final frame doubles as the repair for two endpoint measurements.
The low arithmetic data, the endpoint debts and the rounding selector cross
that boundary via different reversible wires."""
from core import ONE,NW
from idle import TAPS,tap
from program import via,program
from logic import evaluate
from head import init

SPEC = {16: [16, 5, 8, 16, 22, 36, 48, 77, 1, 84, 200, 0, 0, 236], 15: [15, 6, 7, 19, 25, 96, 120, 167, 1, 419, 8, 0, 0, 443], 14: [14, 6, 13, 22, 11, 71, 46, 66, 1, 385, 346, 0, 0, 211], 13: [13, 6, 13, 22, 26, 78, 55, 73, 2, 467, 316, 8, 208, 196]}

def rotate(c,ins,pivot,g):
    # Three hidden ANDs followed by a quadratic of rank two or four.
    _,n,*z=g
    assert len(ins)==n and len(c.free)>=3
    x=list(ins)
    def pair(a,b,fn):
        def terms(w):
            assert 0<w<(1<<len(x))
            return [j for j in range(len(x)) if w>>j&1]
        evaluate(c,x,terms(a),terms(b),fn)
    w=c.alloc(3)
    for i,r in enumerate(w):
        pair(z[2*i],z[2*i+1],lambda a,b:c.and_compute(a,b,r))
        x.append(r)
    for i in range(z[6]):
        pair(z[7+2*i],z[8+2*i],lambda a,b:c.ccx(a,b,pivot))
    lin=z[-1]
    if lin>>len(x):c.x(pivot)
    for j,r in enumerate(x):
        if lin>>j&1:c.cx(r,pivot)
    for i in (2,1,0):
        r=x.pop()
        pair(z[i*2],z[i*2+1],lambda a,b:c.and_erase(a,b,r))

def prefix(c,v,F,reg,src):
    from formulae import frame16,frame15,frame14
    tables={16:frame16,15:frame15,14:frame14}
    z=reg[23];debts={}
    start=len(c.ops)
    init(c,v,reg)
    tap(c,'init',reg,v,F)
    def frame(p,ins,flip):
        q=reg[14]
        for w in reg[15:23]:c.cx(q,w)
        if flip:c.x(q)
        via(c,ins,q,p,reg[:3],initial_zero=False)
        for w in reg[15:23]:c.cx(q,w)
    for t in (16,15,14):
        frame(tables[t],v[::-1][:4]+[z],t==16)
        tap(c,'orient'+str(t),reg,v,F)
        debts[t]=NW.fwd(c,src,reg[t:],None)
        tap(c,'post'+str(t),reg,v,F)
    c.x(z)
    frame(program('w23'),v[::-1][:5]+[z],False)
    c.x(z)
    for w in reg[13:23]:c.xor(w,ONE,z)
    debts[13]=NW.fwd(c,src,reg[13:23],None)
    for w in reg[13:23]:c.xor(w,ONE,z)
    tap(c,'post13',reg,v,F)
    top=c.bit()
    c.join_sign=c.bit()
    def reverse():
        # Move the phase charges to the two sides of the same involution.
        # The difference of the pivot is w22, with the old sign on wire 22
        # unchanged throughout. The retired sign slot is now the third AND.
        c.free_([z])
        tap(c,'post13',reg,v,F)
        transfer=23 in TAPS.get('post14',())
        if transfer:c.x(reg[0])
        pivot=reg[13]
        def frame_side():
            for w in reg[14:22]:c.cx(pivot,w)
            c.z(pivot,top)
            for a in (v[3],v[4],reg[22]):c.cz(pivot,a,c.join_sign)
            if transfer:c.cx(pivot,reg[0])
        frame_side()
        c.x(reg[22])
        via(c,v[::-1][:6]+[reg[22]],pivot,program('w22'),reg[:3],initial_zero=False)
        c.x(reg[22])
        frame_side()
        assert len(c.free)==3
        for t in (13,14,15,16):
            if t!=13:
                for i in TAPS.get('post'+str(t),()):
                    if i!=23:c.cx(reg[i],reg[0])
            tgt=reg[t:23]
            debt=debts[t]
            last=debt.get(len(tgt)-1)
            c.flip(tgt)
            NW.game_add(c,src,tgt,None,debt,3,last_debt=last)
            c.flip(tgt)
            if t!=13:tap(c,'orient'+str(t),reg,v,F)
            # At 16 use y16 itself. The other three decisions are
            # y[t+1] XOR y[t]. Their suffix XORs equal the actual digits.
            # Pay all requested digits with zero products. A tap of bit 22
            # in the old frame needs the same suffix XOR on the idle bit.
            charges=[m for j,m in c.owed.items() if t>=j]
            correct=sum(22 in TAPS.get('post'+str(j),()) for j in range(14,t+1))&1
            q=reg[13]
            def side():
                for w in reg[14:22]:c.cx(q,w)
                for m in charges:c.z(q,m)
                if correct:c.cx(q,reg[0])
            side()
            g=SPEC[t]
            rotate(c,v[8-g[1]:]+[reg[22]],q,g)
            if t==16:c.x(q)
            side()
        assert 23 not in TAPS.get('init',())
        tap(c,'init',reg,v,F)
        # Reuse the leading arithmetic network with one fewer extension.
        i=len(c.ops)
        init(c,v,reg[:23])
        undo=c.rev(c.ops[i:])
        del c.ops[i:]
        c.ops.extend(undo)
        c.reclaim([z])
    c.install(start,reverse)
    c.extra.append(z)
    return z,top
