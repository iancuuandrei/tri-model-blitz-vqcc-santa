# SPDX-License-Identifier: Apache-2.0
"""A four-lane router for normal binary k and a 25-bit fractional word."""
from net import *
from contextlib import contextmanager

@contextmanager
def linear(c,items,inv=False):
    a=items[0]
    for b in items[1:]:c.cx(b,a)
    if inv:c.x(a)
    yield a
    if inv:c.x(a)
    for b in reversed(items[1:]):c.cx(b,a)

def lane(c,F,word,coeff,rem):
    assert len(c.free)>=2,(c.free,c.live)
    s,t=c.alloc(2)
    lo,up,d,g=F
    start=len(c.ops)
    for j in range(0,24,4):
        a,b,x,y=word[j:j+4]
        c.cswap(lo,a,b);c.cswap(lo,x,y)
        with linear(c,[up,lo]) as z:c.cswap(z,a,x)
        c.cswap(up,b,y)
    inv=c.mirror(c.ops[start:])
    # Cancellation of the fixed 1/8-turn offset of the complemented digits.
    c.x(s);c.zp(s,1<<62);c.x(s)
    for lam in range(4):
        # h = floor(k/4) + [k mod 4 > lam]. Each lane is shifted by h groups.
        def crossing(phase=None):
            expr=[[(0,),(1,),(0,1)],[(1,)],[(0,1)],[]][lam]
            plain(c,t,F[:2],expr,phase)
        def set_hi(reverse):
            if lam==3:return
            crossing()
            if reverse:c.cx(t,d)
            c.ccx(t,d,g)
            if not reverse:c.cx(t,d)
            crossing(c.hmr(t))
        set_hi(False)
        def third(undo):
            if lam>=2:return
            if undo:c.and_erase(d,g,t,free=False)
            else:c.and_compute(d,g,t)
        third(False)
        # Compute B, the shifted (word[24],1,0,0) token, once per lane.
        # It never contributes when h=3, so its h=3 mask may be omitted.
        def last_group(close):
            perm=[[up,lo],[up],[up,lo],[up]][lam]
            with linear(c,[lo],lam&1) as u:
                y=word[24]
                c.and_compute(u,y,s);c.xor(s,u,y)
            with linear(c,perm,lam<2) as a:
                if close:c.and_erase(a,s,t,free=False)
                else:c.and_compute(a,s,t)
            with linear(c,[lo],lam&1) as u:
                c.xor(s,u,y);c.and_erase(u,y,s,free=False)
        for group in range(9):
            if group==6:
                third(True);last_group(False)
            j=4*group+lam
            sources=[word[4*(group-u)+lam] if 0<=group-u<6 else t if group-u==6 else None for u in range(4)]
            def data(phase=None):
                if sources[0] is not None:
                    if phase is None:c.cx(sources[0],s)
                    else:c.z(sources[0],phase)
                for ctl,inds in ((d,(0,1)),(g,(0,2)),(t,(0,1,2,3))):
                    if ctl==t and lam>=2:continue
                    wires=[sources[i] for i in inds if sources[i] is not None]
                    if group>=6 and ctl==t:
                        wires=[q for q in wires if q!=t]
                    if not wires:continue
                    with linear(c,wires) as w:
                        if group>=6 and ctl==t:
                            if phase is None:
                                for _ in range(2):
                                    c.ccx(d,g,lo);c.ccx(lo,w,s)
                            else:
                                c.cand_compute(d,g,s,phase);c.cz(w,s,phase);c.cand_erase(d,g,s,phase)
                        elif phase is None:c.ccx(ctl,w,s)
                        else:c.cz(ctl,w,phase)
            data()
            if j<33:
                c.x(s)
                c.zp(s,coeff['angles'][j])
                c.x(s)
            elif j==33:
                c.x(s);c.zp(s,-(1<<61));c.x(s)
            else:c.zp(s,1<<(j+28))
            b=c.hmr(s)
            data(b)
        last_group(True)
        set_hi(True)
    c.ops.extend(inv)
    c.free_([s,t])

if __name__=='__main__':
    import json
    c=Tape(36);c.tag('router');c.alloc(12)
    coeff=json.loads((ROOT.parent/'work/angles33.json').read_text())
    F=list(range(25,29))
    lane(c,F,list(range(25)),coeff,[29,30])
    print('cost',c.toffolis_exp(),flush=True)
    s=K.Sim(16384,36);s.fire=[]
    k=np.arange(s.n)%11;v=np.random.default_rng(42).integers(1<<25,1<<26,size=s.n)
    s.set_word(range(25),v);s.set_word(F,k);s.set_word([29,30],v>>4)
    start=s.q.copy();s.run(c.ops)
    w=v<<k
    assert np.array_equal(start,s.q) and not s.sign.any()
    for i,fire in enumerate(s.fire[1:]):
        j=i//9+4*(i%9)
        assert np.all(fire==(((w>>j)&1)^int(j<=33))),j
    print('router correct',flush=True)

