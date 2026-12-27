"""Care-aware, vector-valued positive polarity Reed-Muller synthesis for Angles_k."""
from dataclasses import dataclass
import numpy as np
import kickmix as km
from optimizer import decode


def bits(x):
    while x:
        bit = x & -x
        yield bit.bit_length()-1
        x ^= bit


def as_ints(rows, beta):
    return [sum(int(v) << (j*beta) for j, v in enumerate(row)) for row in rows]


def interpolate(data, order):
    """f = g XOR x*h. g covers the union, h only the intersection of care masks.

    data[a] = (required bits, their value). Return a list of (monomial, output mask).
    The construction shares intermediate products between all output bits.
    """
    out = []
    # Reindex once so recursion splits on the high bit of a dense table.
    perm = [0]*(1 << len(order))
    for k,i in enumerate(order):
        d = 1 << i
        for a in range(len(perm)):
            if a & d:
                perm[a] |= 1 << (len(order)-1-k)

    def visit(rows, i, prefix):
        size = 1 << (len(order)-i)
        if not rows or not any(value for _, value in rows.values()):
            return [0]*size
        if size == 1:
            out.append((prefix, rows[0][1]))
            return [rows[0][1]]
        split = size >> 1
        lo = {a: pair for a, pair in rows.items() if a < split}
        hi = {a-split: pair for a, pair in rows.items() if a >= split}
        h = {}
        for k in hi.keys() & lo.keys():
            m0, v0 = lo[k]
            m1, v1 = hi[k]
            if m0 & m1:
                h[k] = m0 & m1, (v0 ^ v1) & m0 & m1
        # A free h bit can become 1. Its actual value must be subtracted
        # at every high-only constraint before filling the low cofactor.
        dh = visit(h, i+1, prefix | (1 << order[i]))
        for k, (m1, v1) in hi.items():
            m0, v0 = lo.get(k, (0,0))
            lo[k] = m0 | m1, v0 | ((v1 ^ dh[k]) & m1 & ~m0)
        g = visit(lo, i+1, prefix)
        return g + [a ^ b for a,b in zip(g,dh)]
    visit({perm[a]: pair for a,pair in data.items()}, 0, 0)
    return out


def evaluate_lut(terms, n, size):
    """Zeta transform over GF(2) for the completed truth table."""
    a = [0]*(1 << n)
    for x, val in terms:
        a[x] ^= val
    for bit in range(n):
        d = 1 << bit
        for start in range(d, len(a), 2*d):
            for i in range(start, start+d):
                a[i] ^= a[i-d]
    return a[:size]


def trie(terms, order):
    tree = {}
    for mask, value in terms:
        t = tree
        for i in order:
            if mask & (1 << i):
                t = t.setdefault(i, {})
        t[None] = value
    return tree


def layout(terms, order):
    """AND count and depth of the factored monomial trie. Last AND can hit a dirty word."""
    tree = trie(terms, order)
    def cost(t, depth):
        n = int(depth >= 2)
        d = depth
        for i, sub in t.items():
            if i is not None:
                count, high = cost(sub, depth+1)
                n += count
                d = max(d, high)
        return n, d
    T, degree = cost(tree, 0)
    return T, max(0,degree-2)


def compile_anf(terms, order, width, beta, j, *, extra=0, lines_only=False):
    """Prefixes use measurement-based uncompute. Leaves XOR straight into dirty targets."""
    lines = []
    out = width
    scratch = width + beta*j + extra
    for reg, (name, lo, size) in enumerate([('selection', 0, width)] +
            [(f'word_{k}', width+k*beta, beta) for k in range(j)]):
        lines.append(f'REGISTER r{reg} "{name}"')
        lines.extend(f'APPEND_TO_REGISTER q{i} r{reg}' for i in range(lo,lo+size))

    def fan(t, ctrl):
        for k in bits(t.get(None, 0)):
            lines.append(f"X q{out+k}" if ctrl is None else f"CX q{ctrl} q{out+k}")

    def emit(t, ctrl, depth):
        fan(t, ctrl)
        for i, sub in t.items():
            if i is None:
                continue
            if ctrl is None:
                emit(sub, i, 1)
            elif len(sub) == 1 and None in sub:
                # Conjugate a target by fanout so each selected dirty bit is XORed.
                first, *others = list(bits(sub[None]))
                dest = out + first
                cascade = [f"CX q{dest} q{out+k}" for k in others]
                lines.extend(cascade)
                lines.append(f"CCX q{ctrl} q{i} q{dest}")
                lines.extend(reversed(cascade))
            else:
                q = scratch + depth - 1
                lines.extend([f"R q{q}", f"CCX q{ctrl} q{i} q{q}"])
                emit(sub, q, depth+1)
                lines.extend([f"HMR q{q} b0", f"CZ q{ctrl} q{i} if b0"])
    emit(trie(terms, order), None, 0)
    return lines if lines_only else km.Circuit("\n".join(lines))


def unary_circuit(delta, n, beta, j):
    """Straight kickmix unary-iteration QROM, also a valid arbitrary-target XOR."""
    b = km.CircuitBuilder()
    a = b.create_quantum_register(n, name="selection")
    targets = [q for k in range(j) for q in b.create_quantum_register(beta, name=f"word_{k}")]
    with b.unary_iteration(a, range(len(delta))) as cursor:
        for index, match in cursor:
            for k in bits(delta[index]):
                b.cx(match, targets[k])
    return b.finish_circuit()


@dataclass
class Batch:
    delta: list
    T: int
    anc: int
    terms: list | None
    order: tuple
    forced_rows: int
    folded: object = None

    def compile(self, n, beta, j):
        if self.folded is not None:
            c = self.folded.compile(self.order,n,beta,j)
        elif self.terms is None:
            c = unary_circuit(self.delta, n, beta, j)
        else:
            c = compile_anf(self.terms, self.order, n, beta, j)
        if c.num_qubits > 128:
            raise ValueError(f"Oversize oracle: {c.num_qubits}")
        if self.terms is not None and (c.operation_statistics().num_toffoli_like != self.T or
                                       c.num_qubits != self.anc + n + beta*j):
            raise ArithmeticError("Planner disagrees with compiled circuit")
        return c


def plan(words, tree, beta, j, *, mode="care", orders=4):
    """Plan a complete differential stream. The next batch sees actual, completed words."""
    m, edges = words.shape
    n = (m-1).bit_length()
    if not (1 <= j <= edges and 2 <= beta <= 60 and mode in {"care","fixed","unary"}):
        raise ValueError("Invalid batch, precision or compiler")
    workspace = 128 - n - j*beta
    if workspace < 0:
        return None
    v, live = decode(words, tree, beta, True)
    if mode != "care":
        live.fill(True)
    padded = (-edges) % j
    table = np.pad(words, ((0,0),(0,padded)))
    care = np.pad(live, ((0,0),(0,padded)), constant_values=True)
    mask = (1 << beta)-1
    prev = [0]*m
    candidates = [tuple(range(n)), tuple(reversed(range(n)))]
    rng = np.random.default_rng(763)
    candidates.extend(tuple(map(int,rng.permutation(n))) for _ in range(max(0,orders-2)))
    batches = []
    filled = np.empty_like(table)
    for k in range(0, edges, j):
        target = as_ints(table[:, k:k+j], beta)
        masks = as_ints(care[:, k:k+j].astype(np.int64)*mask, beta)
        data = {a:(b,(target[a]^prev[a])&b) for a,b in enumerate(masks) if b}
        if mode == "unary":
            if workspace < n:
                return None
            delta = [v ^ p for v,p in zip(target, prev)]
            batch = Batch(delta, 0, n, None, (), m)
        else:
            best = None
            for order in candidates[:orders]:
                terms = interpolate(data, order)
                T, anc = layout(terms, order)
                if anc <= workspace and (best is None or (T,anc) < best[:2]):
                    best = (T,anc,terms,order)
            if best is None:
                return None
            T,anc,terms,order = best
            delta = evaluate_lut(terms, n, m)
            batch = Batch(delta,T,anc,terms,order,len(data))
        prev = [v ^ p for v,p in zip(delta,prev)]
        if any((v^t)&b for v,t,b in zip(prev,target,masks)):
            raise ArithmeticError("Interpolation error")
        for idx in range(j):
            filled[:, k+idx] = [(x >> (idx*beta)) & mask for x in prev]
        batches.append(batch)
    if np.any(filled[:,edges:]) or not np.array_equal(v, decode(filled[:,:edges], tree, beta)):
        raise ArithmeticError("Free angle changed an orbital or violated padding")
    return batches, filled[:, :edges].copy()


def fold_batches(batches, n, beta, j):
    from fold import fold
    result = []
    for b in batches:
        best = b
        for bit in b.order:
            candidate = fold(b.terms,b.order,bit,j*beta,128-n-beta*j)
            if candidate and candidate.T < best.T:
                best = Batch(b.delta,candidate.T,candidate.anc,b.terms,b.order,b.forced_rows,candidate)
        result.append(best)
    return result
