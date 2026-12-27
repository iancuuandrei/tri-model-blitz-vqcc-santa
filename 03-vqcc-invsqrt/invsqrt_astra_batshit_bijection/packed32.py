# SPDX-License-Identifier: Apache-2.0
"""A short packed normalizer. Ten clean temporary wires, all erased at the cut."""
from core import Tape, K, norm_root, ROOT
from packing import N, MASK
import hashlib, json
import numpy as np


def norm(c):
    p = [None] + c.alloc(10)
    c.xor(p[1], '1', 20, 21)
    # P1 is free on x < 3*2^20. Cash out the linear dependence during the prefix.
    c.xor(20, '1', 21, p[1])
    for j in range(2,11):
        a,b = 23-2*j, 22-2*j
        c.flip([a,b])
        c.and_compute(p[j-1], a, 20)
        c.and_compute(20, b, p[j])
        c.and_erase(p[j-1], a, 20, free=False)
        c.flip([a,b])
    c.xor(20, '1', 21, p[1])
    for _,a,b,terms in norm_root.NET11:
        t, *others = [p[i] for i in terms]
        c.xor(t, *others)
        for i in [0,1]:
            c.cswap(t, 2*a+i, 2*b+i)
        c.xor(t, *others)
    return p


def pack(c, p):
    c.cx(21,20)
    c.cswap(p[1],20,0)
    for j in range(1,11):
        c.cx(p[j],2*j-1)
        if j<10:
            c.cx(p[j+1],2*j-1)
    for j in range(10,1,-1):
        a = 2*j-3
        c.x(a)
        c.and_erase(p[j-1],a,p[j])
        c.x(a)
    c.xor(p[1], '1', 20)
    c.free_([p[1]])


def encode(x):
    k = (21-np.floor(np.log2(x)).astype(int))//2
    n = x << (2*k)
    h = n >> 21
    z = ((n & MASK) | (h << 21) |
        np.where(k==0,1<<20, (1 << np.maximum(0,2*k-1)) | (((n>>20)^h)&1)))
    return z, k


def decode(z):
    p1 = 1 ^ ((z>>20)&1)
    k = p1.copy()
    p = p1.copy()
    n = z.copy()
    for j in range(1,11):
        nextp = p & (1 ^ ((z>>(2*j-1))&1))
        n ^= (p^nextp) << (2*j-1)
        k += nextp
        p = nextp
    n ^= (n & p1) * ((1<<20)+1)
    n ^= ((n>>21)&1)<<20
    return n,k


def verify():
    c = Tape(32)
    c.tag("PACK32")
    pp = norm(c)
    pack(c,pp)
    assert c.live == 22
    undo = c.rev(c.ops)
    for s in range(1,N+1,1<<16):
        x = np.arange(s,min(s+(1<<16),N+1),dtype=np.int64)
        sim = K.Sim(len(x),32)
        sim.set_word(range(22),x)
        sim.run(c.ops)
        z,k = encode(x)
        n,k1 = decode(z)
        assert np.array_equal(n,x<<(2*k)) and np.array_equal(k,k1)
        assert np.array_equal(sim.get_word(range(22)),z) and not sim.q[22:].any()
        sim.run(undo)
        assert np.array_equal(sim.get_word(range(22)),x) and not sim.q[22:].any()
        assert not sim.sign.any()
    txt = K.kmx_text(c,list(range(22))).encode("ascii")
    (ROOT/"analysis/pack32.kmx").write_bytes(txt)
    d = dict(inputs=N, forward=c.toffolis_exp(), reverse=c.toffolis_exp(undo),
             Q=c.peak, cut=c.live, sha256=hashlib.sha256(txt).hexdigest())
    print(d,flush=True)
    (ROOT/"analysis/pack32.json").write_text(json.dumps(d,indent=2)+"\n")

if __name__=="__main__":
    verify()
