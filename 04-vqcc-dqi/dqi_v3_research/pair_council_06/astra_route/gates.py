# SPDX-License-Identifier: Apache-2.0
"""Fixed Boolean gate schedules, simulated as vectors of bit planes.
One fresh, independent HMR outcome per HMR. Charge parity is checked per outcome.
"""
from collections import Counter
import hashlib

class Circuit:
    def __init__(self, base):
        self.base = base
        self.ops = []
        self.stages = {}
        self.cut = 0

    def gate(self, op, *w):
        assert len(w) == len(set(w)) and all(0 <= i < 876 for i in w)
        self.ops.append((op, *w))

    def x(self, i): self.gate('X', i)
    def cx(self, i, j): self.gate('CX', i, j)
    def ccx(self, i, j, k): self.gate('CCX', i, j, k)
    def swap(self, i, j): self.gate('SWAP', i, j)
    def cswap(self, g, i, j): self.gate('CSWAP', g, i, j)

    def pay_and(self, z, a, b, inclusive_or=False):
        self.gate('HMR', z)
        if inclusive_or:
            self.gate('Z_IF', a)
            self.gate('Z_IF', b)
        self.gate('CZ_IF', a, b)

    def linear(self, src, dst):
        for i in src:
            if i is None: self.x(dst)
            else: self.cx(i, dst)

    def combine(self, src, dest):
        # The pivot is taken from the nonconstant terms. None is the constant 1.
        assert src and src[-1] is not None
        pivot = src[-1]
        self.linear(src[:-1], pivot)
        dest(pivot)
        self.linear(reversed(src[:-1]), pivot)

    def stage(self, name):
        c = Counter(o[0] for o in self.ops[self.cut:])
        self.cut = len(self.ops)
        self.stages[name] = dict(T=c['CCX']+c['CSWAP'], HMR=c['HMR'])

    def stats(self):
        c = Counter(o[0] for o in self.ops)
        q = max(self.base, max(max(o[1:]) for o in self.ops)+1)
        assert c['CZ_IF'] == c['HMR']
        ops_sha = hashlib.sha256(''.join(' '.join(map(str,o))+'\n' for o in self.ops).encode()).hexdigest()
        return dict(T=c['CCX']+c['CSWAP'], Q=q, ops=dict(c), stages=self.stages,
                    gate_stream_sha256=ops_sha)

    def run(self, planes, n):
        assert len(planes) <= 876
        w = list(planes)+[0]*(876-len(planes))
        one = (1 << n)-1
        pending = None
        for op in self.ops:
            g, a = op[:2]
            assert pending is None or g in ('Z_IF','CZ_IF')
            if g == 'CX':
                w[op[2]] ^= w[a]
            elif g == 'CCX':
                w[op[3]] ^= w[a] & w[op[2]]
            elif g == 'CSWAP':
                b,c = op[2:]
                d = w[a] & (w[b] ^ w[c])
                w[b] ^= d
                w[c] ^= d
            elif g == 'SWAP':
                b = op[2]
                w[a],w[b] = w[b],w[a]
            elif g == 'X':
                w[a] ^= one
            elif g == 'HMR':
                pending = w[a]
                w[a] = 0
            elif g == 'Z_IF':
                pending ^= w[a]
            else:
                assert g == 'CZ_IF'
                pending ^= w[a] & w[op[2]]
                assert pending == 0, 'unpaid coefficient of an HMR outcome'
                pending = None
        assert pending is None
        return w

def unary(c, rows, wires, scratch, visit, reverse=False):
    """Pruned binary decision tree. rows are public (code, action) pairs.
    The actual wire value NEVER controls the emitted schedule. A missing child
    is outside the input promise. Identical actions share their leaf.
    """
    def rec(r,k,parent,free):
        if all(v == r[0][1] for _,v in r):
            assert parent is not None
            visit(r[0][1],parent)
            return
        assert k >= 0
        low = [p for p in r if (p[0]>>k)&1 == 0]
        high = [p for p in r if (p[0]>>k)&1]
        if not low or not high:
            rec(low or high,k-1,parent,free)
            return
        x = wires[k]
        if parent is None:
            z = x
            def toggle(): c.x(z)
        else:
            z,*free = free
            c.ccx(parent,x,z)
            def toggle(): c.cx(parent,z)
        if reverse: rec(high,k-1,z,free)
        toggle()
        rec(low,k-1,z,free)
        toggle()
        if not reverse: rec(high,k-1,z,free)
        if parent is not None: c.pay_and(z,parent,x)
    rec(rows,len(wires)-1,None,list(scratch))
