"""Fold one control out of an angle lookup and erase the correction by two half-decoders."""
from dataclasses import dataclass
from qrom import bits, compile_anf, layout
import kickmix as km


def linear_basis(values):
    """Factor a binary matrix into XOR coordinates and an independent output basis."""
    vectors, pivots, coords = [], {}, []
    for value in values:
        key = 0
        while value:
            bit = value.bit_length()-1
            if bit not in pivots:
                pivots[bit] = len(vectors)
                vectors.append(value)
            i = pivots[bit]
            value ^= vectors[i]
            key ^= 1 << i
        coords.append(key)
    return vectors, coords


def closure(monomials):
    """All nontrivial half-products and their predecessor dependencies."""
    needed = set()
    for x in monomials:
        while x.bit_count() >= 2 and x not in needed:
            needed.add(x)
            x &= x-1
    return sorted(needed)


@dataclass
class Fold:
    bit: int
    rank: int
    terms: list
    basis: list
    erase: list
    half: int
    products: list
    T: int
    anc: int

    def compile(self, order, n, beta, j):
        # The rank extra bits, like the outputs, are contiguous. Only declare word bits.
        temp = n + beta*j
        lines = compile_anf(self.terms, order, n, beta, j, extra=self.rank, lines_only=True)
        for k, vec in enumerate(self.basis):
            first, *others = list(bits(vec))
            target = n + first
            spread = [f"CX q{target} q{n+d}" for d in others]
            lines.extend(spread)
            lines.append(f"CCX q{self.bit} q{temp+k} q{target}")
            lines.extend(reversed(spread))
        for k in range(self.rank):
            lines.append(f"HMR q{temp+k} b{1+k}")
        # A phase (-1)^(r.h) remains. Recreate only the two half-products
        # of each h term, using classically controlled Clifford corrections.
        refs = {1<<i:i for i in range(n)}
        undo = []
        for jx, x in enumerate(self.products):
            a, b = refs[x & -x], refs[x & (x-1)]
            d = refs[x] = temp+jx
            lines.extend([f"R q{d}", f"CCX q{a} q{b} q{d}"])
            undo.append((a,b,d))
        for x, val in self.erase:
            ab = [refs[y] for y in (x & self.half, x & ~self.half) if y]
            phase = ("NEG","Z","CZ")[len(ab)] + "".join(f" q{q}" for q in ab)
            lines.extend(f"{phase} if b{1+k}" for k in bits(val))
        for a,b,d in reversed(undo):
            lines.extend([f"HMR q{d} b0", f"CZ q{a} q{b} if b0"])
        return km.Circuit("\n".join(lines))


def fold(terms, order, bit, word_width, available):
    """For f=g XOR x*h, load g into z while computing a basis of h on clean scratch."""
    sel = 1 << bit
    vector = [(x ^ sel, v) for x,v in terms if x & sel]
    if not vector:
        return None
    basis, coords = linear_basis(v for _,v in vector)
    rank = len(basis)
    if rank > available:
        return None
    erase = [(x,h) for (x,v),h in zip(vector,coords)]
    combined = {x:v for x,v in terms if not (x & sel)}
    for x,h in erase:
        combined[x] = combined.get(x,0) | (h << word_width)
    joined = list(combined.items())
    T, anc = layout(joined, order)
    if rank + anc > available:
        return None
    ids = [i for i in order if i != bit]
    half = sum(1 << i for i in ids[:len(ids)//2])
    products = closure(y for x,_ in erase for y in (x & half, x & ~half))
    if len(products) > available:
        return None
    return Fold(bit,rank,joined,basis,erase,half,products,T+rank+len(products),
                max(rank+anc,len(products)))
