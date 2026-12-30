# SPDX-License-Identifier: Apache-2.0
"""Fixed reversible schedule. Word macros are simulated at their exact function.
All loops and controls are chosen from the round number and public constants.
No data-dependent lookup or reading a bit is an operation of the circuit.
The vector/log tables below are classical simulation of GF(4096) only.
"""
from functools import lru_cache
from collections import Counter
import math
import numpy as np
from boolean import mul, frob
from retain import N, T, Z, W, H, verify, power
from check import exp, terms

P = np.tile(exp[1:], 2)
L = np.zeros(4096, dtype=np.uint16)
L[exp[1:]] = np.arange(4095, dtype=np.uint16)
FROB = [np.array([power(x, 1 << p) for x in range(4096)], np.uint16) for p in (0, 1, 2, 3, 4)]
INV = np.array([0] + [power(x, 4094) for x in range(1,4096)], np.uint16)


def vm(x, y):
    return P[L[x]+L[y]] * ((x != 0) & (y != 0))


def inv_counts():
    # N,T,Z,W,H into disjoint 6,3,3,6,12 bits. Reverse W,Z,T,N.
    vals = verify()
    assert vals == [15,6,3,12,30]
    assert all(power(i,4094) == INV[i] for i in range(4096))
    return 2*sum(vals[:-1])+vals[-1]


@lru_cache(None)
def same_cost(p):
    def twist(f):
        return sum(((f & int(FROB[p][1 << i])).bit_count() & 1) << i for i in range(12))
    return sum(twist(f) != f for f, _ in terms)


def verify_forms():
    assert len(terms) == 42
    for i in range(12):
        for j in range(12):
            t = 0
            for u, v in terms:
                if u >> i & u >> j & 1:
                    t ^= v
            assert t == mul(1 << i, 1 << j)
    for p in (1,2,4):
        for x in range(4096):
            y = int(FROB[p][x])
            z = 0
            for f, b in terms:
                if (f&x).bit_count() & (f&y).bit_count() & 1:
                    z ^= b
            assert z == mul(x,y)
    assert inv_counts() == 102
    return dict(inverse_xor=102, conditional_scale_per_target=120,
                self_product={str(p):same_cost(p) for p in (1,2,4)}, multiplier=42)


def program(n, off, phase):
    """Emit a small schedule for the current cursor, offsets are zero based."""
    lo = 2*off
    seq = list(range(lo,lo+2*n))
    ev, od = seq[::2], seq[1::2]
    prev = None if off == 0 else lo-2
    if phase == 'series':
        yield 'index', prev, seq[:n]
        yield 'rotate', seq, -1, False
        yield 'scale', seq[0], seq[1:], True
        for p in (1,2,4):
            for i in range(2*n-1,(1<<p)-1,-1):
                yield 'power', seq, i, p, 2*n-i
        yield 'rotate', seq, -1, True
        for h in range(2,n+1):
            yield 'shuffle', seq[:2*h], h, prev, False
        # Completes a permutation even for a non-promised zero prefix + nonzero tail.
        if n > 1:
            yield 'shuffle', seq, 0, prev, False
        yield 'index', prev, ev
    elif phase == 'merge':
        yield 'index', prev, ev
        for i in range(1,n):
            yield 'swap_if', ev[i], od[i], i
        yield 'rotate', ev, 0, False
        for j in range(n-1,0,-1):
            yield 'shear', ev, od, j
        if n > 1:
            yield 'add_even', ev[:-1], od[:-1]
            yield 'scale', ev[-1], ev[:-1], False
        yield 'rotate', ev, 0, True
        yield 'index', prev, ev
    else:
        raise ValueError(phase)


@lru_cache(None)
def transpose_plan(n):
    # Middle product: entry r of right receives sum_l d_{m+r-l} left_l.
    # Vandermonde transpose gives n-1 unit-product shears with no ancilla.
    assert 2 <= n <= 35
    m = n//2
    out = []
    check = np.zeros((n-m,m,n-1), np.uint16)
    for a in range(n-1):
        poly = [1]
        den = 1
        for b in range(n-1):
            if a != b:
                poly = [mul(b,x)^y for x,y in zip(poly+[0],[0]+poly)]
                den = mul(den,a^b)
        d = [mul(x,power(den,4094)) for x in poly]
        l = [power(a,i) for i in reversed(range(m))]
        r = [power(a,i) for i in range(n-m)]
        for i,x in enumerate(r):
            for j,y in enumerate(l):
                check[i,j] ^= vm(np.uint16(mul(x,y)),np.array(d,np.uint16))
        out.append((l,d,r))
    for i in range(n-m):
        for j in range(m):
            assert np.array_equal(check[i,j],np.arange(n-1)==m-1+i-j)
    return out


class Lower:
    """One word vector per register. MCX uses a clean AND ladder, never HMR.
    CCX costs of the lowered macros are counted independently of lane values.
    """
    def __init__(self, x):
        assert len(x) == 70 and all(v.dtype == np.uint16 for v in x)
        self.w = [a.copy() for a in x]
        self.h = np.zeros_like(x[0])
        self.peak = 0
        self.t = Counter()
        self.st = ''
        self.steps = 0
        self.events = Counter()

    def charge(self, what, cost, bits):
        # The six bits of h stay reserved even at the boundary.
        assert 6+bits <= 36
        self.t[self.st+'.'+what] += cost
        self.peak = max(self.peak,6+bits)
        self.events[what] += 1

    def mc(self, k, tied, label):
        # X,CX,CCX or k-2 clean compute bits, CCX, k-2 clean uncompute bits.
        self.charge(label,max(0,2*k-3),tied+max(0,k-2))

    def active(self, prev, tied=1):
        if prev is None:
            return np.ones_like(self.h,dtype=bool)
        self.mc(12,tied,'marker')
        return self.w[prev] != 0

    def index(self, prev, ids):
        # B_i = active AND [first i entries zero]. Retain one bit per block.
        # h ^= i at a transition B_(i-1) -> B_i.
        levels = [self.active(prev)]
        for a in range(0,len(ids),6):
            cur = [levels[-1]]
            for i in range(a,min(a+6,len(ids))):
                self.mc(13,len(levels)+len(cur),'marker')
                cur.append(cur[-1] & (self.w[ids[i]] == 0))
                self.h ^= (cur[-1] ^ cur[-2]) * np.uint16(i+1)
            for i in range(len(cur)-2,0,-1):
                self.mc(13,len(levels)+i+1,'marker')
                assert not (cur[i] ^ (cur[i-1] & (self.w[ids[a+i-1]]==0))).any()
            levels.append(cur[-1])
        for a in reversed(range(0,len(ids),6)):
            target = levels.pop()
            cur = [levels[-1]]
            for i in range(a,min(a+6,len(ids))):
                self.mc(13,len(levels)+len(cur),'marker')
                cur.append(cur[-1] & (self.w[ids[i]] == 0))
            assert np.array_equal(cur[-1],target)
            for i in range(len(cur)-2,0,-1):
                self.mc(13,len(levels)+i+1,'marker')
                assert not (cur[i] ^ (cur[i-1] & (self.w[ids[a+i-1]]==0))).any()
        assert len(levels) == 1 and np.array_equal(self.active(prev),levels[0])

    def ge(self, j, tied=1):
        # Decompose [j,64) into aligned binary intervals, XOR disjoint predicates.
        assert 1 <= j
        if j==1:
            self.mc(6,tied,'compare')
            return self.h != 0
        r = np.zeros_like(self.h,dtype=bool)
        while j < 64:
            k = (j & -j).bit_length()-1
            self.mc(6-k,tied,'compare')
            r ^= (self.h >> k) == (j >> k)
            j += 1<<k
        return r

    def valid(self, j, tied=1):
        # 0 < h <= j.
        return self.ge(1,tied) ^ self.ge(j+1,tied)

    def swap(self,i,j,c):
        assert i != j
        w = self.w
        if c is None:
            w[i],w[j] = w[j],w[i]
        else:
            d = c*(w[i]^w[j])
            w[i] ^= d
            w[j] ^= d
            self.charge('CSWAP',12,2)

    def perm(self, ids, order, c, rev):
        # Public wire permutation out[i]=in[order[i]] via swaps within each cycle.
        assert sorted(order) == list(range(len(ids)))
        visited = set()
        swaps = []
        for i in range(len(ids)):
            if i not in visited:
                j = i
                while order[j] != i:
                    visited.add(j)
                    swaps.append((ids[j],ids[order[j]]))
                    j = order[j]
                visited.add(j)
        for a,b in (reversed(swaps) if rev else swaps):
            self.swap(a,b,c)

    def rotate(self, ids, adjust, rev):
        k = len(ids)
        if adjust:
            self.perm(ids, [(i+adjust)%k for i in range(k)],None,rev)
        for i in range(6):
            self.perm(ids,[(j+(1<<i))%k for j in range(k)],(self.h>>i)&1,rev)

    def shuffle(self, ids, j, prev, rev):
        def control():
            if j:
                self.mc(6,1,'compare')
                return self.h == j
            active = self.active(prev,2)
            self.mc(7,2,'compare')
            assert np.array_equal(active,self.active(prev,2))
            return active & (self.h==0)
        c = control()
        m = len(ids)//2
        self.perm(ids, [k for i in range(m) for k in (i,i+m)],c,rev)
        assert np.array_equal(control(),c)

    def scale(self, d, ids, divide):
        if not ids:
            return
        assert d not in ids
        self.charge('inverse',102,30)
        inv = INV[self.w[d]]
        c = self.ge(1,13)
        assert not (c & (self.w[d]==0)).any()
        x,y = (inv,self.w[d]) if divide else (self.w[d],inv)
        for i in ids:
            # t=x*w. Conditional swaps w<->t and x<->y. Erase t with live factors.
            v = self.w[i]
            t = vm(x,v)
            delta = c*(v^t)
            v ^= delta
            t ^= delta
            sw = c*(x^y)
            x ^= sw
            y ^= sw
            t ^= vm(x,v)
            assert not t.any()
            x ^= sw
            y ^= sw
            self.charge('transfer',2*42+3*12,25)
        assert np.array_equal(c,self.ge(1,13))
        assert np.array_equal(inv,INV[self.w[d]])
        self.charge('inverse',102,30)

    def power(self, ids, i, p, last):
        # z <- z * z^(2^p) mod the active precision. The constant 1 is implicit.
        c = self.valid(last)
        z = np.zeros_like(self.h)
        def delta(back):
            rng = range(1,(i>>p)+1)
            for j in (reversed(rng) if back else rng):
                l = i-(j<<p)
                assert 0<j<i and 0<=l<i
                a = FROB[p][self.w[ids[j]]]
                if not l:
                    z[:] ^= a
                else:
                    z[:] ^= vm(a,self.w[ids[l]])
                    self.charge('reciprocal',42 if j!=l else same_cost(p),13)
        delta(False)
        self.w[ids[i]] ^= c*z
        self.charge('truncate',12,13)
        delta(True)
        assert not z.any() and np.array_equal(c,self.valid(last))

    def shear(self, ev, od, j):
        c = self.ge(j)
        z = self.w[od[j-1]]*c
        self.charge('mask',12,13)
        for i in range(len(ev)-j):
            assert od[j+i] not in (od[j-1],ev[i])
            self.w[od[j+i]] ^= vm(z,self.w[ev[i]])
            self.charge('convolution',42,13)
        z ^= self.w[od[j-1]]*c
        self.charge('mask',12,13)
        assert not z.any() and np.array_equal(c,self.ge(j))

    def add_even(self, ev, od):
        c = self.ge(1)
        for x,y in zip(ev,od,strict=True):
            self.w[y] ^= self.w[x]*c
            self.charge('add_even',12,1)
        assert np.array_equal(c,self.ge(1))

    def swap_if(self, a, b, j):
        c = self.valid(j)
        self.swap(a,b,c)
        assert np.array_equal(c,self.valid(j))

    def step(self, off, phase, rev):
        self.st = phase
        n = 35-off
        ops = list(program(n,off,phase))
        assert not self.h.any()
        for name,*args in (reversed(ops) if rev else ops):
            if rev and name in ('scale','shuffle','rotate'):
                args[-1] = not args[-1]
            getattr(self,name)(*args)
            self.steps += 1
        assert not self.h.any()

    def low(self, indices, rev):
        # In place N_(34-i) -> S_i. Inverse in the opposite order.
        self.st = 'low'
        n = len(indices)
        if n <= 1:
            return
        m = n//2
        left,right = indices[:m],indices[m:]
        self.low(right if rev else left,rev)
        def linear(words,mask):
            out = np.zeros_like(self.h)
            for a,x in zip(words,mask,strict=True):
                if x:
                    out ^= vm(self.w[a],np.uint16(x))
            return out
        for l,d,r in transpose_plan(n):
            # One nonzero linear form in each source block is prepared in an
            # invertible CX basis. r[0]=1, so a CX conjugation suffices to fan out.
            assert l[-1] == r[0] == 1 and any(d)
            p = vm(linear(left,l),linear(list(range(1,2*n-1,2)),d))
            for j,x in zip(right,r,strict=True):
                if x:
                    self.w[j] ^= vm(p,np.uint16(x))
            self.charge('middle',42,0)
        self.low(left if rev else right,rev)

    def walk(self, rev=False):
        for phase in (('merge','series') if rev else ('series','merge')):
            for j in (range(35) if ((phase=='series') != rev) else reversed(range(35))):
                self.step(j,phase,rev)

