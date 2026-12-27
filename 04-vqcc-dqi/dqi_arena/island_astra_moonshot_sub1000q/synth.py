# SPDX-License-Identifier: Apache-2.0
"""Streaming reversible gates. Only the two prescribed types of register are named."""
from contextlib import contextmanager
from collections import Counter
from functools import cache
import field as f


@cache
def linear_plan(cols):
    """Gaussian elimination with wire permutations folded into the compiler."""
    mat = list(f.transpose(cols, len(cols)))
    ops, perm = [], []
    for i in range(len(cols)):
        j = min((k for k, r in enumerate(mat) if k not in perm and (r >> i) & 1),
                key=lambda k: mat[k].bit_count())
        perm.append(j)
        for k, r in enumerate(mat):
            if k != j and (r >> i) & 1:
                mat[k] ^= mat[j]
                ops.append((j, k))
    return tuple(perm.index(i) for i in range(len(cols))), tuple(reversed(ops))


@cache
def cz_table(la, lb, out):
    return [(i, j, k) for i, a in enumerate(la) for j, b in enumerate(lb)
            for k in f.ones(f.apply(out, f.mul(a, b)))]


@cache
def mac_plan(la, lb, out):
    # Binary forms are visited in groups sharing a pivot. Use the difference
    # between successive forms instead of undoing each temporary parity.
    n = len(la)
    def row(cols, mask):
        return sum(((c & mask).bit_count() & 1) << j for j, c in enumerate(cols))
    forms = [(row(la, x), row(lb, x), f.apply(out, z)) for x, z in f.terms[n]]
    forms = [g for g in forms if all(g)]
    def step(p, v):
        same = p & v
        return (p ^ v).bit_count() if same else p.bit_count() + v.bit_count() - 2
    state = [(0, None)]*3
    ops = []
    def update(i, mask):
        nonlocal state
        old, p = state[i]
        if p is not None and mask & (1 << p):
            change = old ^ mask
        else:
            if old:
                for k in f.ones(old ^ (1 << p)):
                    ops.append((i, k, p) if i < 2 else (i, p, k))
            if not mask:
                return
            p = next(f.ones(mask))
            change = mask ^ (1 << p)
        for k in f.ones(change):
            ops.append((i, k, p) if i < 2 else (i, p, k))
        state[i] = mask, p
    while forms:
        a = min(forms, key=lambda a: sum(step(h, x) for (h, _), x in zip(state, a)))
        forms.remove(a)
        for i, mask in enumerate(a):
            update(i, mask)
        ops.append((3, *(p for _, p in state)))
    for i in range(3):
        update(i, 0)
    return tuple(ops)


class Circuit:
    def __init__(self, write, n=70, m=4095):
        self.write = write
        self.n, self.m = n, m
        self.peak = 0
        self.free = []
        self.cls = m*12
        self.cost, self.width = Counter(), Counter()
        self.stage = 'registers'
        self.dry = write is None

    def alloc(self, size=12):
        out = []
        for _ in range(size):
            if self.free:
                out.append(self.free.pop())
            else:
                out.append(self.peak)
                self.peak += 1
        self.width[self.stage] = max(self.width[self.stage], self.peak - len(self.free))
        return out

    def release(self, *words):
        for word in words:
            self.free.extend(reversed(word))

    def measure(self, word):
        rec = list(range(self.cls, self.cls + len(word)))
        self.cls += len(word)
        if not self.dry:
            self.write(''.join(f'HMR q{q} b{b}\n' for q, b in zip(word, rec)))
        self.release(word)
        return rec

    def cx(self, a, b):
        if not self.dry:
            self.write(f'CX q{a} q{b}\n')

    def ccx(self, a, b, t):
        self.cost[self.stage] += 1
        if not self.dry:
            self.write(f'CCX q{a} q{b} q{t}\n')

    def swap_if(self, ctrl, x, y):
        self.cost[self.stage] += len(x)
        if not self.dry:
            self.write(''.join(f'CSWAP q{ctrl} q{a} q{b}\n' for a, b in zip(x, y, strict=True)))

    def flip(self, qubits):
        if not self.dry:
            self.write(''.join(f'X q{a}\n' for a in qubits))

    def cphase(self, a, b, bit):
        if not self.dry:
            self.write(f'CZ q{a} q{b} if b{bit}\n')

    def xor(self, src, dest):
        if not self.dry:
            self.write(''.join(f'CX q{a} q{b}\n' for a, b in zip(src, dest, strict=True)))

    def phase(self, src, mask):
        if not self.dry:
            self.write(''.join(f'Z q{a} if b{b}\n' for a, b in zip(src, mask, strict=True)))

    def linear(self, src, dest, cols, erase=False):
        if not self.dry:
            if erase:
                self.write(''.join(f'Z q{a} if b{dest[i]}\n' for a,c in zip(src, cols)
                                   for i in f.ones(c)))
            else:
                self.write(''.join(f'CX q{a} q{dest[i]}\n' for a,c in zip(src, cols)
                                   for i in f.ones(c)))

    def transform(self, word, cols):
        perm, ops = linear_plan(tuple(cols))
        new = [word[k] for k in perm]
        if not self.dry:
            self.write(''.join(f'CX q{new[a]} q{new[b]}\n' for a,b in ops))
        return new

    def product(self, x, y, z, left=None, right=None, out=None):
        d = len(x)
        assert len(y) == len(z) == d
        self.cost[self.stage] += len(f.terms[d])
        if self.dry:
            return
        words = (x, y, z)
        inst = []
        for op in mac_plan(left or f.unit(d), right or f.unit(d), out or f.unit(d)):
            i, a, b, *c = op
            if i == 3:
                inst.append(f'CCX q{x[a]} q{y[b]} q{z[c[0]]}\n')
            else:
                inst.append(f'CX q{words[i][a]} q{words[i][b]}\n')
        self.write(''.join(inst))

    def product_sign(self, x, y, rec, left=None, right=None, out=None):
        if not self.dry:
            tab = cz_table(left or f.unit(len(x)), right or f.unit(len(y)), out or f.unit(len(rec)))
            self.write(''.join(f'CZ q{x[i]} q{y[j]} if b{rec[k]}\n' for i,j,k in tab))

    @contextmanager
    def zero(self, word):
        self.flip(word)
        chain = [word[0]]
        for x in word[1:]:
            q, = self.alloc(1)
            self.ccx(chain[-1], x, q)
            chain.append(q)
        self.flip(word)
        yield chain[-1]
        self.flip(word)
        for x in reversed(word[1:]):
            b, = self.measure([chain.pop()])
            self.cphase(chain[-1], x, b)
        self.flip(word)

    @contextmanager
    def norm(self, word):
        d = len(word)//2
        a, b = word[:d], word[d:]
        sq = f.squared(d)
        delta_sq = tuple(f.mul(8 if d == 6 else 1, k) for k in sq)
        g = self.alloc(d)
        self.linear(a, g, sq)
        self.linear(b, g, delta_sq)
        self.product(a, b, g)
        yield g
        rec = self.measure(g)
        self.product_sign(a, b, rec)
        self.linear(a, rec, sq, True)
        self.linear(b, rec, delta_sq, True)

    def tiny_inv(self, x, y, erase=False):
        # The 3-bit inverse has algebraic degree two.
        self.linear(x, y, tuple(map(f.inv, f.unit(3))), erase)
        for i in range(3):
            for j in range(i):
                w = f.inv((1 << i) ^ (1 << j)) ^ f.inv(1 << i) ^ f.inv(1 << j)
                p, *other = [y[k] for k in f.ones(w)]
                if erase:
                    for m in [p, *other]:
                        self.cphase(x[i], x[j], m)
                else:
                    for q in other:
                        self.cx(p, q)
                    self.ccx(x[i], x[j], p)
                    for q in other:
                        self.cx(p, q)

    @contextmanager
    def reciprocal(self, word, flag=None):
        n = len(word)
        if n == 3:
            x = self.alloc(3)
            self.tiny_inv(word, x)
            if flag is None:
                yield x
            else:
                y = self.alloc(3)
                for a, b in zip(x, y):
                    self.ccx(flag, a, b)
                yield y
                for a, b in zip(x, self.measure(y)):
                    self.cphase(flag, a, b)
            self.tiny_inv(word, self.measure(x), True)
            return
        d = n//2
        a, b = word[:d], word[d:]
        with self.norm(word) as g, self.reciprocal(g, flag) as h:
            z = self.alloc(n)
            self.product(a, h, z[:d])
            self.product(b, h, z[d:])
            self.xor(z[d:], z[:d])
            yield z
            self.xor(z[d:], z[:d])
            mask = self.measure(z)
            self.product_sign(a, h, mask[:d])
            self.product_sign(b, h, mask[d:])

    def start(self):
        h = [self.alloc() for _ in range(self.n)]
        if not self.dry:
            for i, r in enumerate(h):
                self.write(f'REGISTER r{i} "S{i}"\n')
                for k in r:
                    self.write(f'APPEND_TO_REGISTER q{k} r{i}\n')
            for j in range(self.m):
                self.write(f'REGISTER r{self.n+j} "E{j}"\n')
                for k in range(12):
                    self.write(f'APPEND_TO_REGISTER b{12*j+k} r{self.n+j}\n')
        return [self.transform(x, f.internal) for x in h]

    def finish(self, h):
        self.stage = 'restore'
        wires = sum((self.transform(word, f.public) for word in h), [])
        assert sorted(wires+self.free) == list(range(self.peak))
        for i in range(12*self.n):
            q = wires[i]
            if q != i:
                if not self.dry:
                    self.write(f'SWAP q{q} q{i}\n')
                if i in wires:
                    wires[wires.index(i)] = q
                wires[i] = i
