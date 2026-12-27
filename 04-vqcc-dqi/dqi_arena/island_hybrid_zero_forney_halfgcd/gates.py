# SPDX-License-Identifier: Apache-2.0
"""A streaming KMX backend. A word is an ordered tuple of 12 wire addresses."""
from collections import Counter
from contextlib import contextmanager, ExitStack
from functools import cache
from field import (TENSOR, PUBLIC, INTERNAL, apply, bits, transpose, mul, inv,
                   scale, sq, unit, interpolation, powers)


@cache
def synth(cols):
    """Eliminate rows over GF(2), folding the last permutation into the output view."""
    n = len(cols)
    rows = list(transpose(cols,n))
    free = set(range(n))
    labels = [0]*n
    net = []
    for i in range(n):
        k = min((k for k in free if rows[k] >> i & 1),key=lambda k:(rows[k].bit_count(),k))
        free.remove(k)
        labels[k] = i
        for j in range(n):
            if k != j and rows[j] >> i & 1:
                rows[j] ^= rows[k]
                net.append((k,j))
    return tuple(labels),tuple(reversed(net))


@cache
def rank_terms(n,left,right,out):
    def form(matrix,u):
        return sum(((c&u).bit_count()&1) << i for i,c in enumerate(matrix))
    result = []
    for u,w in TENSOR[n]:
        x,y,z = bits(form(left,u)),bits(form(right,u)),bits(apply(out,w))
        if x and y and z:
            result.append((x,y,z))
    return result


@cache
def phase_terms(left,right,out):
    return tuple((i,j,k) for i,a in enumerate(left) for j,b in enumerate(right)
                 for k in bits(apply(out, mul(a,b))))


class Circuit:
    def __init__(self,emit=None,m=4095):
        self.emit = emit
        self.stage = 'input'
        self.peak = 0
        self.pool = []
        self.live = set()
        self.t = Counter()
        self.width = Counter()
        self.bit = m*12
        self.maxbit = self.bit
        self.m = m

    def alloc(self,n=12):
        if len(self.pool) < n:
            extra = n-len(self.pool)
            self.pool.extend(reversed(range(self.peak,self.peak+extra)))
            self.peak += extra
        q = tuple(self.pool.pop() for _ in range(n))
        self.live.update(q)
        self.width[self.stage] = max(len(self.live),self.width[self.stage])
        return q

    def release(self,q):
        for k in reversed(q):
            self.live.remove(k)
            self.pool.append(k)

    def words(self,n):
        return [self.alloc() for _ in range(n)]

    def classical(self,n=1):
        a = self.bit
        self.bit += n
        self.maxbit = max(self.maxbit,self.bit)
        return tuple(range(a,a+n))

    def measure(self,q):
        b = self.classical(len(q))
        if self.emit:
            self.emit(''.join(f'HMR q{x} b{y}\n' for x,y in zip(q,b)))
        self.release(q)
        return b

    def line(self,s):
        if self.emit:
            self.emit(s+'\n')

    def begin(self,n):
        rows = self.words(n)
        if self.emit:
            for i,a in enumerate(rows):
                self.line(f'REGISTER r{i} "S{i}"')
                self.emit(''.join(f'APPEND_TO_REGISTER q{x} r{i}\n' for x in a))
            for j in range(self.m):
                self.line(f'REGISTER r{n+j} "E{j}"')
                self.emit(''.join(f'APPEND_TO_REGISTER b{x} r{n+j}\n' for x in range(12*j,12*j+12)))
        return [self.transform(a,INTERNAL) for a in rows]

    def finish(self,rows):
        self.stage = 'restore'
        wires = [x for a in rows for x in self.transform(a,PUBLIC)]
        assert set(wires) == self.live and len(wires)==len(self.live)
        locations = {q:i for i,q in enumerate(wires)}
        for dst,src in enumerate(wires):
            if src == dst:
                continue
            self.line(f'SWAP q{src} q{dst}')
            if dst in locations:
                wires[locations[dst]] = src
                locations[src] = locations[dst]
            else:
                del locations[src]
            locations[dst] = dst
            wires[dst] = dst

    def x(self,q):
        self.line(f'X q{q}')

    def cx(self,a,b):
        self.line(f'CX q{a} q{b}')

    def ccx(self,a,b,c):
        self.t[self.stage] += 1
        self.line(f'CCX q{a} q{b} q{c}')

    def swap(self,f,a,b):
        assert len(a)==len(b)
        self.t[self.stage] += len(a)
        if self.emit:
            self.emit(''.join(f'CSWAP q{f} q{x} q{y}\n' for x,y in zip(a,b)))

    def gate(self,f,a,b,phase=False):
        assert len(a)==len(b)
        if not phase:
            self.t[self.stage] += len(a)
        if self.emit:
            if phase:
                self.emit(''.join(f'CZ q{f} q{x} if b{y}\n' for x,y in zip(a,b)))
            else:
                self.emit(''.join(f'CCX q{f} q{x} q{y}\n' for x,y in zip(a,b)))

    def transform(self,q,cols):
        if not self.emit:
            return q
        labels, net = synth(cols)
        r = tuple(q[i] for i in labels)
        self.emit(''.join(f'CX q{r[x]} q{r[y]}\n' for x,y in net))
        return r

    def linear(self,a,b,cols=None,phase=False):
        if not self.emit:
            return
        cols = cols or unit(len(a))
        if phase:
            self.emit(''.join(f'Z q{x} if b{b[k]}\n' for x,v in zip(a,cols,strict=True) for k in bits(v)))
        else:
            self.emit(''.join(f'CX q{x} q{b[k]}\n' for x,v in zip(a,cols,strict=True) for k in bits(v)))

    def z(self,a,b):
        self.linear(a,b,phase=True)

    def product(self,a,b,c,left=None,right=None,out=None,phase=False):
        if not (a and b and c):
            return
        n = len(a)
        assert n==len(b)==len(c)
        left,right,out = left or unit(n),right or unit(n),out or unit(n)
        if phase:
            if self.emit:
                self.emit(''.join(f'CZ q{a[i]} q{b[j]} if b{c[k]}\n'
                                  for i,j,k in phase_terms(left,right,out)))
            return
        self.t[self.stage] += len(TENSOR[n])
        if not self.emit:
            return
        assert not (set(a)&set(b) or set(c)&(set(a)|set(b)))
        lines = []
        for x,y,z in rank_terms(n,left,right,out):
            p,r,t = a[x[0]],b[y[0]],c[z[0]]
            around = (''.join(f'CX q{a[j]} q{p}\n' for j in x[1:]) +
                      ''.join(f'CX q{b[j]} q{r}\n' for j in y[1:]) +
                      ''.join(f'CX q{t} q{c[j]}\n' for j in z[1:]))
            lines.extend((around,f'CCX q{p} q{r} q{t}\n',around))
        self.emit(''.join(lines))

    def dot(self,products,linear=(),constant=0):
        """Temporary sum of products. X measurements leave only bilinear feedback."""
        @contextmanager
        def use():
            q = self.alloc()
            for phase in (False,True):
                if phase:
                    yield q
                    q = self.measure(q)
                for k in bits(constant):
                    if phase:
                        self.line(f'NEG if b{q[k]}')
                    else:
                        self.x(q[k])
                for a in linear:
                    self.linear(a,q,phase=phase)
                for a,b,*mods in products:
                    self.product(a,b,q,*mods,phase=phase)
        return use()

    @contextmanager
    def zero(self,a):
        assert len(a) > 1
        for x in a:
            self.x(x)
        chain = [a[0]]
        for x in a[1:]:
            w, = self.alloc(1)
            self.ccx(chain[-1],x,w)
            chain.append(w)
        for x in a:
            self.x(x)
        yield chain[-1]
        for x in a:
            self.x(x)
        for x in reversed(a[1:]):
            mask, = self.measure((chain.pop(),))
            self.line(f'CZ q{chain[-1]} q{x} if b{mask}')
        for x in a:
            self.x(x)

    @contextmanager
    def flag(self,a):
        """A narrow zero test for a long-lived predicate."""
        q, = self.alloc(1)
        with self.zero(a) as z:
            self.cx(z,q)
        yield q
        with self.zero(a) as z:
            self.cx(z,q)
        self.release((q,))

    @contextmanager
    def reciprocal(self,a):
        """Total inverse, including 0 -> 0. Quadratic norms down to GF(8)."""
        if len(a)==3:
            q = self.alloc(3)
            for phase in (False,True):
                if phase:
                    yield q
                    q = self.measure(q)
                cols = tuple(inv(k) for k in unit(3))
                self.linear(a,q,cols,phase)
                for i in range(3):
                    for j in range(i):
                        effect = inv((1<<i)^(1<<j)) ^ cols[i] ^ cols[j]
                        first,*other = (q[k] for k in bits(effect))
                        if phase:
                            for bit in (first,*other):
                                self.line(f'CZ q{a[i]} q{a[j]} if b{bit}')
                        else:
                            for bit in other:
                                self.cx(first,bit)
                            self.ccx(a[i],a[j],first)
                            for bit in other:
                                self.cx(first,bit)
            return
        n = len(a)//2
        u,v = a[:n],a[n:]
        norm = self.alloc(n)
        for phase in (False,True):
            if phase:
                norm = self.measure(norm)
            self.linear(u,norm,sq(n),phase)
            self.linear(v,norm,tuple(mul(1 if n==3 else 8,x) for x in sq(n)),phase)
            self.product(u,v,norm,phase=phase)
            if not phase:
                with self.reciprocal(norm) as h:
                    out = self.alloc(2*n)
                    self.product(u,h,out[:n])
                    self.product(v,h,out[n:])
                    self.linear(out[n:],out[:n])
                    yield out
                    self.linear(out[n:],out[:n])
                    mask = self.measure(out)
                    self.product(u,h,mask[:n],phase=True)
                    self.product(v,h,mask[n:],phase=True)

    def mix(self,row,weights,output=False):
        """Fold a field-linear form into one pivot. Transpose for the output."""
        k = next(i for i,t in enumerate(weights) if t)
        s = inv(weights[k])
        if self.emit:
            for i,c in enumerate(weights):
                if not c or i==k:
                    continue
                a,b = (row[k],row[i]) if output else (row[i],row[k])
                self.linear(a,b,scale(mul(c,s)))
        return row[k],weights[k]

    def bilinear(self,x,y,z,factors,left=None,right=None):
        for a,b,c in factors:
            if not any(a) or not any(b) or not any(c):
                continue
            u,ca = self.mix(x,a)
            v,cb = self.mix(y,b)
            w,cc = self.mix(z,c,True)
            self.product(u,v,w,left,right,scale(mul(ca,mul(cb,cc))))
            if self.emit:
                self.mix(z,c,True)
                self.mix(y,b)
                self.mix(x,a)

    def convolve(self,x,y,z,offset=0):
        """z += (x*y)[offset:offset+len(z)] with rank |x|+|y|-1."""
        if not x or not y or not z:
            return
        n = len(x)+len(y)-1
        assert offset >= 0 and offset+len(z)<=n
        self.bilinear(x,y,z,((powers(p,len(x)),powers(p,len(y)),w[offset:offset+len(z)])
                             for p,w in interpolation(n)))

    def moments(self,x,y,z,shift=0):
        """z[r] ^= sum_i x[i]*y[i+r-shift], zero outside the window."""
        n = len(x)+len(z)-1
        assert 0<=shift and shift+len(y)<=n
        self.bilinear(x,y,z,((powers(p,len(x)),w[shift:shift+len(y)],powers(p,len(z)))
                             for p,w in interpolation(n)))
