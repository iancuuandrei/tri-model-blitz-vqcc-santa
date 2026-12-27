# SPDX-License-Identifier: Apache-2.0
"""Exact 22-wire leading-base-four normalization. No extra lines or measurements."""
import hashlib
import json
from pathlib import Path
import numpy as np
from core import K, ROOT

N = 3_133_452
MASK = (1 << 20) - 1


def dirty_mcx(c, a, dst):
    """Borrow any other wire, returning every borrowed wire exactly."""
    n = len(a)
    if n == 1:
        c.cx(a[0], dst)
        return
    if n == 2:
        c.ccx(*a, dst)
        return
    free = sorted(set(range(22)).difference(a, [dst]))
    assert free, (n, dst)
    if len(free) >= n - 2:
        # Toggle the chain twice. Each pass propagates the change of the lowest AND.
        # All terms involving an initial borrowed value then occur twice.
        b = free[:n-2]
        for _ in range(2):
            c.ccx(b[-1], a[-1], dst)
            for i in range(n-3, 0, -1):
                c.ccx(b[i-1], a[i+1], b[i])
            c.ccx(a[0], a[1], b[0])
            for i in range(1, n-2):
                c.ccx(b[i-1], a[i+1], b[i])
        return
    probe = free[0]
    split = (n+1)//2
    for _ in range(2):
        dirty_mcx(c, a[:split], probe)
        dirty_mcx(c, [probe]+a[split:], dst)


def emit():
    c = K.Circ(22)
    t, h = 20, 21
    c.cx(h, t)
    def roll():
        for lane in (0,1):
            for i in range(18+lane, lane, -2):
                c.cswap(h, i, i-2)
    roll()
    for j in range(9,0,-1):
        # If t=0 and the top j pairs are zero, set h and delimiter together.
        # A previous match has h=1 and the current top j pairs all zero.
        c.cx(h, 19)
        controls = [t] + list(range(20-2*j,20))
        for w in controls:
            c.x(w)
        dirty_mcx(c, controls, h)
        for w in controls:
            c.x(w)
        c.cx(h, 19)
        roll()
    return c


def expected(x):
    k = (21 - np.floor(np.log2(x)).astype(np.int64)) >> 1
    j = np.maximum(0, k-1)
    raw = (x << (2*j)) & MASK
    marker = np.where(j > 0, 1 << (2*j-1), 0)
    z = raw | marker | ((k == 0).astype(np.int64) << 20)
    z |= np.where(k == 0, x >> 21, (k > 1).astype(np.int64)) << 21
    return z, k


def unpack(z):
    h = z >> 21
    top = (z >> 20) & 1
    p = z & MASK
    j = np.zeros_like(z)
    for i in range(9,0,-1):
        j = np.where((p >> (2*i-1)) & 1, i, j)
    j = np.where((top == 0) & (h == 1), j, 0)
    k = np.where(top, 0, 1+j)
    n = np.where(top, p | ((1+h) << 20), (p >> (2*j)) << (2+2*j))
    return n,k


def verify():
    c = emit()
    def sim(u, ops):
        v = list(u)
        for op in ops:
            if op[0] == "X":
                v[op[1]] ^= (1<<len(x))-1
            elif op[0] == "CX":
                v[op[2]] ^= v[op[1]]
            elif op[0] == "CCX":
                v[op[3]] ^= v[op[1]] & v[op[2]]
            elif op[0] == "CSWAP":
                _, cond, a, b = op
                w = (v[a] ^ v[b]) & v[cond]
                v[a] ^= w
                v[b] ^= w
            else:
                raise ValueError(op)
        return v
    def bits(a):
        return [int.from_bytes(np.packbits((a>>j)&1,bitorder="little"),"little") for j in range(22)]
    for s in range(1, N+1, 1<<18):
        x = np.arange(s,min(s+(1<<18),N+1),dtype=np.int64)
        z,k = expected(x)
        n,k1 = unpack(z)
        assert np.array_equal(k,k1) and np.array_equal(n,x << (2*k))
        assert np.all((n >= 1<<20) & (n < 1<<22))
        u = bits(x)
        v = sim(u,c.ops)
        if v != bits(z):
            errors = [(j, ((a^b)&-(a^b)).bit_length()-1+s) for j,(a,b) in enumerate(zip(v,bits(z))) if a!=b]
            raise AssertionError(errors)
        assert u == sim(v,reversed(c.ops))
    out = ROOT/"analysis"
    out.mkdir(exist_ok=True)
    file = out/"pack22.kmx"
    file.write_bytes(K.kmx_text(c,list(range(22))).encode("ascii"))
    stats = dict(inputs=N, Q=c.peak, forward=c.toffolis(), reverse=c.toffolis(),
                 swaps=sum(o[0]=="CSWAP" for o in c.ops),
                 sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    print(stats)
    (out/"pack22.json").write_text(json.dumps(stats,indent=2)+"\n")

if __name__=="__main__":
    verify()
