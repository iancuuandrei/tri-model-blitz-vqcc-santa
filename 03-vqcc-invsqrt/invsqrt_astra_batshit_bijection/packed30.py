# SPDX-License-Identifier: Apache-2.0
"""Folded thermometer on seven independent controls. One more line suffices."""
import json, hashlib
import numpy as np
from core import K, Tape, norm_root, ROOT, ONE
from packed32 import N, encode, decode

def folded(c):
    fewer = c.cap==29
    p=[None]+c.alloc(7 if fewer else 8)
    tm=20 if fewer else p[8]
    c.xor(p[1],ONE,20,21)
    c.xor(20,ONE,21,p[1])
    for j in range(2,8 if fewer else 9):
        a,b=23-2*j,22-2*j
        c.flip([a,b])
        c.and_compute(p[j-1],a,20)
        c.and_compute(20,b,p[j])
        c.and_erase(p[j-1],a,20,free=False)
        c.flip([a,b])
    # Fold P8 into P4. Always P8=P7 & ~(P4 XOR P8).
    if fewer:
        c.flip([7,6])
        c.and_compute(p[7],7,tm)
        c.ccx(tm,6,p[4])
        c.and_erase(p[7],7,tm,free=False)
        c.flip([7,6])
        c.x(p[4])
        c.and_compute(p[7],p[4],tm)
        c.flip([5,4])
        for _ in range(2):
            c.ccx(tm,5,p[6])
            c.ccx(p[6],4,p[1])
        c.flip([5,4])
    else:
        c.cx(tm,p[4])
        c.x(p[4])
        c.flip([5,4])
        c.and_compute(tm,5,20)
        c.ccx(20,4,p[1])
        c.and_erase(tm,5,20,free=False)
        c.flip([5,4])
    c.and_erase(p[7],p[4],tm,free=False)
    c.x(p[4])
    c.x(p[1])
    c.and_compute(p[7],p[1],tm)
    c.x(p[1])
    if not fewer:
        c.xor(20,ONE,21,p[1],tm)
    c.flip([3,2])
    for _ in range(2):
        c.ccx(tm,3,p[6])
        c.ccx(p[6],2,p[2])
    c.flip([3,2])
    if fewer:
        c.xor(20,ONE,21,p[1])
    else:
        c.x(p[1])
        c.and_erase(p[7],p[1],tm,free=False)
        c.x(p[1])
    # The seven columns are P1+P9,P2+P10,P3,P4+P8,P5,P6,P7.
    for _,a,b,terms in norm_root.NET11:
        assert all((l in terms)==(h in terms) for l,h in [(1,9),(2,10),(4,8)])
        t,*rest=[p[j] for j in terms if j<=7]
        c.xor(t,*rest)
        for i in [0,1]:
            c.cswap(t,2*a+i,2*b+i)
        c.xor(t,*rest)
    c.cx(21,20)
    def mark(j,w):
        c.cx(w,2*j-1)
        if j>1:
            c.cx(w,2*j-3)
    for j in range(1,8):
        mark(j,p[j])
    for low,high in [(1,9),(2,10),(4,8)]:
        if fewer:
            # One product shared across all marker targets by conjugation.
            lead=2*low-1
            rest=[2*high-3,2*high-1]+([2*low-3] if low>1 else [])
            for w in rest:
                c.cx(lead,w)
            c.x(p[low])
            c.ccx(p[7],p[low],lead)
            for w in rest:
                c.cx(lead,w)
            if low==1:
                # The missing swap control is P9. Temporarily borrow P6.
                c.cx(0,20)
                for _ in range(2):
                    c.ccx(p[7],p[low],p[6])
                    c.ccx(p[6],20,0)
                c.cx(0,20)
            c.x(p[low])
            if low==1:
                c.cswap(p[1],20,0)
            continue
        c.x(p[low])
        c.and_compute(p[7],p[low],tm)
        c.x(p[low])
        mark(low,tm)
        mark(high,tm)
        if low==1:
            c.cx(tm,p[1])
            c.cswap(p[1],20,0)
            c.cx(tm,p[1])
        c.x(p[low])
        c.and_erase(p[7],p[low],tm,free=False)
        c.x(p[low])
    # Convert the first two compressed bits to P9 and P10.
    c.x(20)
    c.cx(20,p[1])
    c.x(1)
    c.ccx(20,1,p[2])
    c.x(1)
    def erase(ctrl,marker,z):
        c.x(marker)
        c.and_erase(ctrl,marker,z)
        c.x(marker)
    erase(p[1],17,p[2])
    if fewer:
        tm=c.alloc()[0]
    c.x(13)
    c.and_compute(p[7],13,tm)
    erase(tm,15,p[1])
    c.cx(tm,p[4])
    c.and_erase(p[7],13,tm)
    c.x(13)
    for j in range(7,3,-1):
        erase(p[j-1],2*j-3,p[j])
    c.x(1)
    w=c.and_compute(20,1)
    erase(w,3,p[3])
    c.and_erase(20,1,w)
    c.x(1)
    c.x(20)

def run(width=30):
    c=Tape(width)
    c.tag("PACK"+str(width))
    folded(c)
    assert c.live==22
    undo=c.rev(c.ops)
    for a in range(1,N+1,65536):
        x=np.arange(a,min(a+65536,N+1),dtype=np.int64)
        s=K.Sim(len(x),width)
        s.set_word(range(22),x)
        s.run(c.ops)
        z,k=encode(x)
        n,k1=decode(z)
        assert np.array_equal(n,x<<(2*k)) and np.array_equal(k,k1)
        assert np.array_equal(s.get_word(range(22)),z) and not s.q[22:].any()
        s.run(undo)
        assert np.array_equal(s.get_word(range(22)),x) and not s.q[22:].any()
        assert not s.sign.any()
    txt=K.kmx_text(c,list(range(22))).encode("ascii")
    (ROOT/f"analysis/pack{width}.kmx").write_bytes(txt)
    stats=dict(inputs=N,Q=c.peak,cut=c.live,forward=c.toffolis_exp(),reverse=c.toffolis_exp(undo),
               sha256=hashlib.sha256(txt).hexdigest())
    print(stats,flush=True)
    (ROOT/f"analysis/pack{width}.json").write_text(json.dumps(stats,indent=2)+"\n")

if __name__=="__main__":
    run()
    run(29)
