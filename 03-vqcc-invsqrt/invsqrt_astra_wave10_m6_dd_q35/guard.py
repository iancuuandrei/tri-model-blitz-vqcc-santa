# SPDX-License-Identifier: Apache-2.0
"""A non-materialized least column of the signed parity adder.
Its incoming, operand and prefix digits are affine forms on the unchanged limb.
Every use of the first carry is a majority of those three forms.
"""
from core import NW,ONE
from logic import evaluate,factors

GHOST=-1_000_000_000
SRC=GHOST-1

def majority(n,A,B,C):
    # ANF of A xor (B xor A)(C xor A). GF(2) rank <= two.
    def terms(mask):
        return [i for i in range(n) if mask>>i&1]+([-1] if mask>>n&1 else [])
    out={(i,) if i>=0 else () for i in terms(A)}
    for x in terms(B^A):
        for y in terms(C^A):
            out.symmetric_difference_update([tuple(sorted({x,y}-{-1}))])
    linear,prods=factors(out)
    assert len(prods)<=1
    return linear,prods

def materialize(c,ops,T,expr):
    from lift import subst
    saved=c.ops
    c.ops=[]
    linear,prods=expr
    result=[]
    for o in ops:
        if GHOST not in o and SRC not in o:
            c.ops.append(o);continue
        if o[0]=='CX' and o[2]==GHOST:continue
        result.extend(subst(c,c.ops,T,None));c.ops=[]
        assert o[0] in ('ANDC','CANDC','ANDE','CANDE') and {o[1],o[2]}=={GHOST,SRC},o
        erase=o[0] in ('ANDE','CANDE')
        ctl=o[4] if o[0] in ('CANDC','CANDE') else None
        t=o[3]
        def product(x,y):
            if erase:
                if ctl is None:c.and_erase(x,y,t,free=False)
                else:c.cand_erase(x,y,t,ctl)
            else:
                if ctl is None:c.and_compute(x,y,t)
                else:c.cand_compute(x,y,t,ctl)
        def affine():
            for j in linear:
                if j<0:c.x(t,ctl)
                else:c.cx(T[j],t,ctl)
        if erase:affine()
        for a,b in prods:evaluate(c,T,a,b,product)
        if not erase:affine()
        result.extend(c.ops);c.ops=[]
    result.extend(subst(c,c.ops,T,None))
    c.ops=saved
    return result

def add(c,T,W,word,carry,previous,replay=False):
    # Use dummy low operands only as markers in the narrow adder scheduler.
    n=len(T)
    expr=majority(n,previous,word[0],carry)
    src=[SRC]+[None if not m else ONE if m==1<<n else -m for m in word[1:]]
    target=[GHOST]+W
    start=len(c.ops)
    if replay:
        NW.game_add(c,src,target,None,{},len(c.free))
        c.ops[start:]=materialize(c,c.ops[start:],T,expr)
        return previous^word[0]^carry
    debts=NW.fwd(c,src,target,None)
    c.ops[start:]=materialize(c,c.ops[start:],T,expr)
    def inverse():
        c.flip(W)
        beg=len(c.ops)
        NW.game_add(c,src,target,None,debts,len(c.free))
        c.ops[beg:]=materialize(c,c.ops[beg:],T,expr)
        c.flip(W)
    c.install(start,inverse)
    f=c.ops[start:]
    c.rows.append([c.tags[-1][1],list(W),word,carry,len(c.free),len(c.free),c.toffolis_exp(f),c.toffolis_exp(c.rev(f))])
    return previous^word[0]^carry

def accumulate(c,T,W,terms,bias,replay=False):
    from lift import addword,packed
    rows=packed(terms,bias,len(T),len(W)+1)
    parity=0
    for word,carry in rows:
        if word[0]:parity=add(c,T,W,word,carry,parity,replay)
        else:
            start=len(c.ops)
            addword(c,T,W,word[1:],carry)
            if replay:
                assert len(W)==2 and not any(op[0]=='HMR' for op in c.ops[start:])
                c.ops[start:]=[op for op in c.ops[start:] if op[0] not in ('BBEG','BEND')]
    z=(bias&1)<<len(T)
    for i,k in terms.items():
        if k&1:z^=i
    assert z==parity
