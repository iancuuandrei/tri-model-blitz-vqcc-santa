"""XOR/AND compiler. Each affine expression is a bit set with bit 0 = one.
Rows are triangular permutations. No copy of the input or output word is made.
"""
from functools import reduce
from operator import xor
from collections import Counter

def var(i):
    return 2 << i

def indices(a):
    a &= ~1
    while a:
        b = a & -a
        yield b.bit_length() - 2
        a -= b

def parity(bits):
    return reduce(xor, bits, 0)

def expand(a, mapping):
    return (a & 1) ^ parity(mapping[i] for i in indices(a))

def affine(c, q, expr):
    assert not (expr & var(q))
    if expr & 1:
        c.x(q)
    for i in indices(expr):
        c.cx(i,q)

def product_gate(c, u, v, t, erase=False):
    """Expose two independent affine forms with CNOTs, without adding wires."""
    # Both operands have zero constant normally, but substitution of the
    # pre-state after changing a target can introduce constants.
    assert u>>1 and v>>1 and (u^v)>>1
    a = next(indices(u))
    # A second pivot is chosen after clearing the first in the new basis.
    vp = v ^ (u ^ var(a) if v & var(a) else 0)
    b = next(i for i in indices(vp) if i!=a)
    affine(c,a,u^var(a))
    affine(c,b,vp^var(b))
    if erase:
        c.and_erase(a,b,t)
    else:
        c.and_compute(a,b,t)
    affine(c,b,vp^var(b))
    affine(c,a,u^var(a))

class Graph:
    def __init__(self,n):
        self.n = n
        self.nodes = []
        self.products = {}
        self.actions = []
        self.probes = []

    def mul(self, a, b):
        # Sharing a product also allows (a+b)*a = a*b+a etc.
        adjust = (b if a&1 else 0) ^ (a if b&1 else 0) ^ ((a&b)&1)
        a &= ~1
        b &= ~1
        if not a or not b or a==b:
            return adjust ^ (a&b)
        x,y,_ = sorted([a,b,a^b])
        key = x,y
        if key not in self.products:
            self.products[key] = var(self.n+len(self.nodes))
            self.nodes.append(key)
        return self.products[key] ^ adjust ^ (x if y not in (a,b) else y if x not in (a,b) else 0)

    def maj(self,a,b,d):
        return a ^ self.mul(a^b,a^d)

    def column(self, terms, last=False):
        """One column of a weighted bit heap. Carries have weight two."""
        if last:
            return parity(terms),[]
        terms = [v for v in terms if v]
        carry = []
        while len(terms)>1:
            # Merge duplicates or complements without products.
            seen = set()
            for u in terms:
                if u in seen or u^1 in seen:
                    terms.remove(u)
                    if u in seen:
                        terms.remove(u)
                        carry.append(u)
                    else:
                        terms.remove(u^1)
                        terms.append(1)
                    break
                seen.add(u)
            else:
                if len(terms)==2:
                    carry.append(self.mul(*terms))
                    return parity(terms),carry
                u,v,w = terms[:3]
                carry.append(self.maj(u,v,w))
                terms = terms[3:] + [u^v^w]
        return parity(terms),carry

    def heap(self, bins):
        out = []
        carry = []
        for i,col in enumerate(bins):
            bit,carry = self.column(list(col)+carry,i==len(bins)-1)
            out.append(bit)
        return out

    def cone(self, exprs):
        needed = set()
        for v in exprs:
            needed.update(i for i in indices(v) if i>=self.n)
        for k in range(len(self.nodes)-1,-1,-1):
            if k+self.n in needed:
                for v in self.nodes[k]:
                    needed.update(i for i in indices(v) if i>=self.n)
        return sorted(needed)

    def emit(self,c,actions=None,expose=()):
        """Actions are in increasing triangular order. Write high to low.
        The input affine form is still available after writing the outputs
        by substituting x_old = x_new XOR delta(x_lower, products).
        """
        actions = self.actions if actions is None else actions
        cone = self.cone([v for q,v in actions]+list(expose))
        mapping = {i:var(i) for i in range(self.n)}
        for k in cone:
            u,v = self.nodes[k-self.n]
            q = c.alloc()[0]
            product_gate(c,expand(u,mapping),expand(v,mapping),q)
            mapping[k] = var(q)
        probes = [(v,expand(v,mapping)) for v in expose]
        stop = len(c.ops)
        for q,v in reversed(actions):
            affine(c,q,expand(v,mapping))
        for q,v in actions:
            mapping[q] ^= expand(v,mapping)
        for k in reversed(cone):
            u,v = self.nodes[k-self.n]
            # Every product used in delta precedes products that read x.
            x,y = expand(u,mapping),expand(v,mapping)
            t = next(indices(mapping[k]))
            assert not ((x|y)&var(t)) and all(i not in c.free for i in indices(x|y))
            product_gate(c,x,y,t,True)
        return len(cone),stop,probes

    def eval(self,inputs):
        m = list(inputs)
        for u,v in self.nodes:
            m.append(expand(u,m)&expand(v,m))
        return m

def table(g,controls,values,width):
    """Split a small truth table into cofactor polynomials shared by all outputs."""
    coeff = list(map(int,values))
    assert len(coeff)==1<<len(controls)
    for i in range(len(controls)):
        for mask in range(len(coeff)):
            if mask>>i & 1:
                coeff[mask] ^= coeff[mask^(1<<i)]
    n = len(controls)//2
    def monomial(mask):
        return reduce(g.mul,(b for j,b in enumerate(controls) if mask>>j&1),1)
    out = []
    for bit in range(width):
        y = 0
        for hi in range(1<<(len(controls)-n)):
            lo = parity(monomial(k) for k in range(1<<n) if (coeff[(hi<<n)+k]>>bit)&1)
            if lo:
                y ^= g.mul(monomial(hi<<n),lo)
        out.append(y)
    return out

