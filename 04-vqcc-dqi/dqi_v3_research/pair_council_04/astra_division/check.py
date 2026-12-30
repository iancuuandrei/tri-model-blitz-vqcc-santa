# SPDX-License-Identifier: Apache-2.0
r"""Physical Boolean-plane check of the conditional F split/merge and the remainder bridge.
Use python -I -B ..\guard.py check.py from the assigned directory.
Only the two root-selector XOR interfaces are fixtures. No oracle circuit is assumed here.
"""
import json, sys, time
from pathlib import Path
from functools import lru_cache
from collections import Counter
import psutil
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "pair_council_03"
sys.path.insert(0, str(OLD / "chair"))
from dual import inputs, directed, sha
from quad import step as old_sorted
from check import terms, pack, exp
from boolean import mul, bits
from retain import Retain, power

PRIOR = json.loads((OLD / "receipts/locator.json").read_text(encoding="utf-8"))["VERIFIED"]
assert PRIOR["known_T"] == 200774
QMAX = 876
QUICK = False
CAP = 400_000_000


def count(o):
    return sum(o.get(g, 0) for g in ("CCX", "CSWAP", "CCZ"))


def live(r):
    i = 35-r
    return 840 if i < 6 else 855-3*i


def max_block(r, held):
    return 2 + (QMAX-live(r)-held)//12


def blocks(n, B):
    assert B >= 2
    return [min(n-j, B) for j in range(0, n, B)]


@lru_cache(None)
def xtable(k):
    return tuple((i, j) for i in range(12) for j in bits(mul(k, 1 << i)))


@lru_cache(None)
def charges(k):
    # Exact quadratic coefficient table on disjoint words. Each listed term is CZ_IF.
    phase = [[] for _ in range(12)]
    for i in range(12):
        for j in range(12):
            for t in bits(mul(k, mul(1 << i, 1 << j))):
                phase[t].append((i, j))
    return phase


@lru_cache(None)
def transformed(k):
    return [(u, mul(k, v)) for u, v in terms]


def vanishing(X):
    f = [1]
    for x in X:
        f = [mul(x, a) ^ b for a, b in zip(f+[0], [0]+f)]
    return f


@lru_cache(None)
def interpolation(B):
    # An affine subspace with one point removed for 3,7; otherwise consecutive labels.
    pts = list(range(1, B+1)) if B in (3, 7) else list(range(B))
    E = vanishing(pts)
    rows = []
    for x in pts:
        g = vanishing(t for t in pts if t != x)
        den = 0
        for c in reversed(g):
            den = mul(den, x) ^ c
        assert den
        w = [mul(c, power(den, 4094)) for c in g]
        rows.append((x, [power(x, j) for j in range(B)], w))
    # Verify the full tensor for all B source coefficients and both factor coordinates.
    for j in range(B):
        for h in (0, 1):
            t = E[:] if h == 1 and j == B-1 else [0]*(B+1)
            for x, v, w in rows:
                for i, y in enumerate(w):
                    t[i] ^= mul(y, mul(v[j], x if h else 1))
            assert t == [int(i == j+h) for i in range(B+1)]
    return rows, E


@lru_cache(16)
def compiled_product(terms0):
    plan = []
    for f, d in terms0:
        xx, zz = bits(f), bits(d)
        x, z = xx[0], 24+zz[0]
        prep = ([(i, x) for i in xx[1:]] + [(12+i, 12+x) for i in xx[1:]]
                + [(z, 24+j) for j in zz[1:]])
        plan.append((x, x+12, z, prep, prep[::-1]))
    return plan, sum(2*len(t[3]) for t in plan)


class Machine(Retain):
    """Retain supplies literal CX/CCX, product, scale and individual pending HMR signs.
    Physical wire IDs can change purpose, including freeing an old input via HMR.
    Inactive registers count against the budget; they are inaccessible.
    """
    def __init__(self, data, n, r, held=0):
        self.one = (1 << n)-1
        self.v = [t for w in data for t in w]
        size = len(self.v)
        self.idle = live(r)+held-size
        assert self.idle >= 0
        self.v += [0]*(QMAX-self.idle-size)
        self.words = [list(range(i, i+12)) for i in range(0, size, 12)]
        self.free = list(reversed(range(size, len(self.v))))
        self.spare = set(self.free)
        self.peak = QMAX-len(self.spare)
        self.o = Counter()
        self.pending = None
        self.terms = terms

    def event(self, op, *args):
        self.o[op] += 1

    def alloc(self, n=1):
        assert len(self.free) >= n
        w = [self.free.pop() for _ in range(n)]
        for t in w:
            self.spare.remove(t)
            assert self.v[t] == 0
        self.peak = max(self.peak, QMAX-len(self.spare))
        return w if n > 1 else w[0]

    def release(self, bit):
        assert self.v[bit] == 0 and bit not in self.spare
        self.spare.add(bit)
        self.free.append(bit)

    def vals(self, words):
        return [[self.v[t] for t in w] for w in words]

    def finish(self, words, held=0):
        ids = [t for w in words for t in w]
        assert len(set(ids)) == len(ids) == len(self.v)-len(self.spare)
        assert not self.spare.intersection(ids)
        assert self.pending is None and all(self.v[t] == 0 for t in self.spare)
        assert self.idle+len(ids) == self.boundary+held
        assert self.peak <= QMAX
        return self.vals(words), dict(T=count(self.o), Q=self.peak, ops=dict(self.o))

    def cxmul(self, a, dest, k):
        for i, j in xtable(k):
            self.cx(a[i], dest[j])

    def product(self, a, i, b, j, target=None, erase=None, **kw):
        # Frequent disjoint accumulate. Replay every elementary operation from a compiled plan.
        if target is None or i or j or kw or erase is not None or a == b:
            return super().product(a, i, b, j, target=target, erase=erase, **kw)
        assert len(set(a+b+target)) == 36 and not self.spare.intersection(a+b+target)
        code, nx = compiled_product(tuple((f, g) for f, g in self.terms))
        self.o["CCX"] += len(code)
        self.o["CX"] += nx
        wires = a+b+target
        v = [self.v[t] for t in wires]
        for x, y, z, prep, undo in code:
            for l, t in prep:
                v[t] ^= v[l]
            v[z] ^= v[x] & v[y]
            for l, t in undo:
                v[t] ^= v[l]
        for t, val in zip(wires, v):
            self.v[t] = val
        return target

    def distribute(self, a, b, targets, weights):
        assert len(targets) == len(weights)
        i = next(j for j, k in enumerate(weights) if k)
        d = targets[i]
        h = power(weights[i], 4094)
        other = [(t, mul(k, h)) for t, k in zip(targets, weights) if t != d and k]
        for t, k in other:
            self.cxmul(d, t, k)
        self.terms = transformed(weights[i])
        self.product(a, 0, b, 0, target=d)
        self.terms = terms
        for t, k in other:
            self.cxmul(d, t, k)

    def erase(self, word, linear, products):
        # One independent coefficient is checked before the next measurement.
        for bit, t in enumerate(word):
            self.measure(t)
            for y in linear:
                self.pay(y[bit])
            for a, b, k in products:
                for i, j in charges(k)[bit]:
                    self.pay(a[i], b[j])
            self.finish_measure()

    def erase_p(self, p, a, b):
        self.erase(p, [], [(a, b, 1)])

    def divide(self, d, s, p, exact):
        # Monic degree m+2 -> low remainder and monic degree m, physically in d.
        m = len(d)-2
        assert m > 0 and m % 2 == 1
        c = d[2:]
        self.add(s, d[m+1])
        if m > 1 or not exact:
            self.add(p, d[m])
        for j in range(m-2, 0, -2):
            x, y = c[j], c[j+1]
            self.distribute(s, y, d[j+1:j+3], [1, 1])
            self.add(s, p)
            self.add(y, x)
            self.product(p, 0, x, 0, target=d[j+1])
            self.add(y, x)
            self.add(s, p)
            if j == 1 and exact:
                self.product(p, 0, x, 0, target=d[2])
            else:
                self.distribute(p, x, d[j:j+2], [1, 1])
        if exact:
            self.erase(d[0], [], [(p, c[0], 1)])
            self.erase(d[1], [p] if m == 1 else [],
                       [(s, c[0], 1)] + ([(p, c[1], 1)] if m > 1 else []))
        else:
            self.product(p, 0, c[0], 0, target=d[0])
            self.product(s, 0, c[0], 0, target=d[1])

    def merge(self, d, s, p, B):
        m = len(d)-2
        j = 0
        for size in blocks(m, B):
            self.tile(d, s, p, j, size)
            j += size
        self.add(s, d[m+1])
        self.add(p, d[m])

    def tile(self, d, s, p, j, B):
        c = d[j+2:j+2+B]
        if B == 1:
            self.product(p, 0, c[0], 0, target=d[j])
            self.product(s, 0, c[0], 0, target=d[j+1])
            return
        rows, E = interpolation(B)
        for t in range(B-2):
            d[j+2+t] = self.alloc(12)
            self.add(c[t], d[j+2+t])
        for x, v, w in rows:
            self.cxmul(s, p, x)
            for k in range(1, B):
                self.cxmul(c[k], c[0], v[k])
            self.distribute(p, c[0], d[j:j+B], w)
            for k in range(1, B):
                self.cxmul(c[k], c[0], v[k])
            self.cxmul(s, p, x)
        for t in range(B-2):
            self.erase(c[t], [d[j+t+2]],
                       [(s, c[t+1], 1), (p, c[t+2], 1), (s, c[-1], E[t+2])])
        self.distribute(s, c[-1], d[j:j+B+1], E)

    def factor_xor(self, d, out, ref, val, clear):
        # Fixture ONLY. The real invocation is on these D wires and these accumulator wires.
        # Neither an in-place oracle nor an unpriced destructive inverse is used.
        assert self.vals(d) == ref
        assert len(self.spare) == QMAX-self.boundary-24
        assert self.pending is None
        for w, v in zip(out, val, strict=True):
            for i, z in zip(w, v, strict=True):
                assert self.v[i] == (z if clear else 0)
                self.v[i] ^= z
                if clear:
                    self.release(i)
        assert self.vals(d) == ref

    def convert(self, packet, reverse, mode, n):
        if mode == "sp":
            assert len(self.spare) >= 36
            # packet before is [s,p,M0,M1], after is [b,V,a,U]. This also pays every HMR.
            result, bill = old_sorted(self.vals(packet), n, reverse)
            self.peak = max(self.peak, QMAX-len(self.spare)+bill["Q"]-840)
            self.o.update(bill["ops"])
            for w, z in zip(packet, result):
                for i, t in zip(w, z):
                    self.v[i] = t
            return
        a, b, u, v = packet
        if reverse:
            self.add(v, u)
        else:
            self.product(a, 0, u, 0, target=v)
        self.add(a, b)
        self.scale(b, [v], divide=not reverse)
        self.add(a, b)
        if reverse:
            self.product(a, 0, u, 0, target=v)
        else:
            self.add(v, u)

    def two_values(self, c, a, b, u, v, reverse):
        # R = C mod q. Its two evaluations are the denominators on the promised points.
        if len(c) == 1:
            for x, y in ((a, u), (b, v)):
                self.add(x, c[0])
                self.scale(c[0], [y], divide=not reverse)
                self.add(x, c[0])
            return
        self.product(a, 0, c[1], 0, target=c[0])
        self.scale(c[0], [u], divide=not reverse)
        self.add(a, b)
        self.product(b, 0, c[1], 0, target=c[0])
        self.add(a, b)
        self.scale(c[0], [v], divide=not reverse)
        self.product(b, 0, c[1], 0, target=c[0])

def F(D, pair, C, n, r, reverse, mode):
    ab = mode == "ab"
    m = r-2
    B = max_block(r, 36 if ab else 24)
    w = Machine(pair+C if reverse else D, n, r)
    w.boundary = live(r)
    if not reverse:
        d = w.words
        a, b = w.alloc(12), w.alloc(12)
        w.factor_xor(d, [a, b], D, pair, False)
    else:
        a, b = w.words[:2]
        d = [w.alloc(12), w.alloc(12)] + w.words[2:]
    if ab and m == 1 and not reverse:
        # p = D1+s*C0. Hence D0 = D1*C0+s*C0^2. This only uses a selector, not direct F3.
        w.add(a, b)
        w.add(b, d[2])
        for i, t in enumerate(d[0]):
            w.measure(t)
            for x, y in charges(1)[i]:
                w.pay(d[1][x], d[2][y])
            for j in range(12):
                for k in range(12):
                    if (mul(1 << j, mul(1 << k, 1 << k)) >> i) & 1:
                        w.pay(b[j], d[2][k])
            w.finish_measure()
        w.add(a, b)
        w.erase(d[1], [], [(a, b, 1), (a, d[2], 1), (b, d[2], 1)])
    else:
        if ab:
            p = w.product(a, 0, b, 0)
            w.add(a, b)
            s = b
        else:
            s, p = a, b
        if reverse:
            w.merge(d, s, p, B)
        else:
            w.divide(d, s, p, True)
        if ab:
            w.add(a, b)
            w.erase_p(p, a, b)
    if reverse:
        w.factor_xor(d, [a, b], D, pair, True)
    y, bill = w.finish(d if reverse else [a, b]+d[2:])
    assert y == (D if reverse else pair+C)
    k = (m+len(blocks(m, B))) if reverse else 3*((m-1)//2)
    k += int(ab and (m > 1 or reverse))
    assert bill["T"] == 42*k
    if reverse:
        bill["tile_sizes"] = blocks(m, B)
    return y, bill


def bridge(before, after, n, r, reverse, mode):
    # SP: [s,p,M0,M1,C] -> [b,v,a,u,C].
    # AB: [a,b,M0,M1,C,(p)] -> [a,b,u,v,C]. Extra p only for r>=5, carried from F.
    ab = mode == "ab"
    m = r-2
    extra = 12 if ab and m > 1 else 0
    retain = ab and QMAX-live(r) >= 48
    w = Machine(after if reverse else before, n, r, 0 if reverse else extra)
    w.boundary = live(r)
    packet = w.words[:4]
    c = w.words[4:4+m]
    def roots():
        if ab:
            return packet
        b, v, a, u = packet
        return a, b, u, v
    def make_product():
        a, b, u, v = roots()
        return w.product(a, 0, b, 0)
    def transform(back, symmetric, p):
        if symmetric:
            s, p = packet[:2]
        else:
            a, s, u, v = roots()
            w.add(a, s)
        if back:
            w.merge(c, s, p, max_block(r, 0 if symmetric else 12))
        else:
            w.divide(c, s, p, False)
        if not symmetric:
            w.add(a, s)
    if m > 1:
        if reverse:
            p = make_product()
        else:
            p = w.words[-1] if ab else None
        transform(False, not ab and not reverse, p)
        if (ab or reverse) and not retain:
            w.erase_p(p, *roots()[:2])
            p = None
    if reverse:
        w.two_values(c, *roots(), True)
    w.convert(packet, reverse, mode, n)
    if not reverse:
        w.two_values(c, *roots(), False)
    if m > 1:
        if (ab or not reverse) and not retain:
            p = make_product()
        transform(True, not ab and reverse, p)
        if not reverse:
            w.erase_p(p, *roots()[:2])
    out, bill = w.finish(packet+c+([p] if reverse and extra else []), extra if reverse else 0)
    assert out == (before if reverse else after)
    q = 159 if ab else 288+int(reverse)
    wanted = q+234
    if m > 1:
        B = max_block(r, 0 if reverse and not ab else 12)
        n0 = m-2
        k = 3*((n0-1)//2)+2+n0+len(blocks(n0, B))+3
        k += (1+int(not retain and reverse)) if ab else 1
        if ab and not reverse and retain:
            k -= 1
        wanted += 42*k
        bill["tile_sizes"] = blocks(n0, B)
    assert bill["T"] == wanted, (bill, wanted)
    return out, bill


def reference_setup():
    logs = np.zeros(4096, np.uint16)
    logs[exp[1:]] = np.arange(4095, dtype=np.uint16)
    powers = np.tile(exp[1:], 2)
    def vm(a, b):
        result = powers[logs[a]+logs[b]]
        result[(a == 0) | (b == 0)] = 0
        return result
    for i in range(12):
        for j in range(12):
            z = 0
            for u, c in terms:
                if ((u >> i) & (u >> j) & 1):
                    z ^= c
            assert z == mul(1 << i, 1 << j)
    assert len(terms) == 42
    return vm


def fixtures():
    x = directed() if QUICK else inputs()
    assert QUICK or sha(x[:102440]) == PRIOR["pair_sha256"]
    # Extra upper boundary at every degree. Repeated padding and singular weights are in directed().
    rows = []
    for k in range(36):
        roots = [0]*(35-k)+list(range(4096-k,4096))
        rows.append(roots+[4095 if t else 0 for t in roots])
    x = np.vstack((x, np.array(rows, np.uint16)))
    assert np.all(x[:, :34] <= x[:, 1:35])
    assert np.all((x[:, :34] == 0) | (x[:, :34] != x[:, 1:35]))
    assert np.all((x[:, :35] == 0) == (x[:, 35:] == 0))
    return x


def stream_sha(x, prefix=()):
    import hashlib
    h = hashlib.sha256()
    for i in range(0,len(x),1024):
        t = x[i:i+1024]
        if prefix:
            t = np.column_stack([z[i:i+len(t)] for z in prefix]+[t])
        h.update(t.tobytes())
    return h.hexdigest()


def main():
    start = time.monotonic()
    vm = reference_setup()
    x = fixtures()
    n = len(x)
    print("Cohort", n, "RSS", psutil.Process().memory_info().peak_wset, flush=True)
    records = {mode: [] for mode in ("sp", "ab")}
    poly = np.empty((n,35), np.uint16, order="F")
    poly[:,0] = x[:,34]
    def append_factor(k,a):
        poly[:,k] = poly[:,k-1] ^ a
        for j in range(k-1,0,-1):
            poly[:,j] = poly[:,j-1] ^ vm(poly[:,j],a)
        poly[:,0] = vm(poly[:,0],a)
    def value(c, a):
        z = np.ones(n, dtype=np.uint16)
        for t in c.T[::-1]:
            z = vm(z, a) ^ t
        return z
    def planes(*cols):
        return pack(np.column_stack(cols))
    c = poly[:,:1]
    C = pack(c)
    for r in range(3, 36, 2):
        i = 35-r
        a, b, u, v = (x[:, j] for j in (i, i+1, 35+i, 36+i))
        s, p = a ^ b, vm(a, b)
        A, B = value(c, a), value(c, b)
        assert np.all((a == 0) | (A != 0)) and np.all((b == 0) | (B != 0))
        U, V = vm(A, u), vm(B, v)
        M = planes(U ^ V, vm(a, U) ^ vm(b, V))
        if not QUICK:
            assert stream_sha(c[:102440],(s,p)) == PRIOR["cut_hashes"][str(r)][1]
        append_factor(r-2,b)
        append_factor(r-1,a)
        d = poly[:,:r]
        if not QUICK:
            assert stream_sha(d[:102440]) == PRIOR["cut_hashes"][str(r)][0]
        D = pack(d)
        for mode in records:
            ab = mode == "ab"
            pair = planes(a, b) if ab else planes(s, p)
            packet, fwd = F(D, pair, C, n, r, False, mode)
            old, inv = F(D, packet[:2], packet[2:], n, r, True, mode)
            assert old == D
            before = packet[:2]+M+packet[2:]+(planes(p) if ab and r > 3 else [])
            after = (planes(a, b, u, v) if ab else planes(b, v, a, u))+C
            y, z = bridge(before, after, n, r, False, mode)
            xback, w = bridge(before, y, n, r, True, mode)
            assert xback == before
            # At the fused boundary one transmitted p replaces the F-forward erase and F-backward build.
            # The HMR table has 12 rows, and its number of CZ_IF terms is exactly the tensor weight.
            stats = dict(r=r, live=live(r), selector_scratch=QMAX-live(r)-24,
                         F=fwd, I=inv, bridge=z, bridge_inverse=w,
                         fused_saving_vs_standalone_F=42*int(ab and r > 3))
            records[mode].append(stats)
            del packet, before, after, y, xback, old
        if not QUICK:
            (HERE/"partial.json").write_text(json.dumps(records),encoding="utf-8")
        c, C = d, D
        print("r", r, "T(F+I)", *(t[-1]["F"]["T"]+t[-1]["I"]["T"] for t in records.values()),
              "elapsed", round(time.monotonic()-start, 1), "private",psutil.Process().memory_info().private,flush=True)
    totals = {}
    for mode, levels in records.items():
        def price(key):
            return sum(L[key]["T"] for L in levels)
        def op(key, name):
            return sum(L[key]["ops"].get(name, 0) for L in levels)
        div = price("F")+price("I")
        old_basis = 200774-17*(288+289)-2*49674
        diff = sum(t["fused_saving_vs_standalone_F"] for t in levels)
        known = old_basis+div+price("bridge")+price("bridge_inverse")-diff
        standalone = 200774+div-(17*(288+289-318) if mode == "ab" else 0)
        h = op("F", "HMR")+op("I", "HMR")
        joint_h = h+op("bridge", "HMR")+op("bridge_inverse", "HMR")-12*(diff//42)
        totals[mode] = dict(F=price("F"), I=price("I"), F_I=div, F_I_HMR=h,
            F_I_weighted_signs=h*102400, standalone_known=standalone,
            bridge=price("bridge"), bridge_inverse=price("bridge_inverse"),
            old_without_converter_and_evaluations=old_basis, fused_p_credit=diff,
            fused_known=known, saving_from_bridge=standalone-known, fused_HMR=joint_h,
            fused_weighted_signs=joint_h*102400, max_Q=max(t[k]["Q"] for t in levels
                for k in ("F", "I", "bridge", "bridge_inverse")),
            remaining_exclusive=317236.4320781094-known)
    print("QUICK" if QUICK else "VERIFIED", totals, flush=True)
    if QUICK:
        return
    assert totals["sp"]["fused_known"] == 206738 and totals["ab"]["fused_known"] == 204435
    receipt = dict(VERIFIED=dict(
        scope="F subsequent to the selector and inverse preceding cleanup, plus both remainder bridges. XORs simulated by fixtures. No H, no full decoder.",
        common_weighted=102400, common_directed=40, further_directed=n-102440,
        prior_pair_sha256=PRIOR["pair_sha256"], all_pair_sha256=stream_sha(x), matching_prior_cut_hashes=34,
        selector_invocations_per_interface=34, selector_gates_included=False, value_errors=0,
        restoration_errors=0, unpaid_HMR_coefficients=0, per_stage=records,
        max_RSS_bytes_before_receipt=psutil.Process().memory_info().peak_wset,
        runtime_s=round(time.monotonic()-start, 3)),
        PROJECTED=dict(conditional_sums=totals, known_previous=200774, Q_assumption=876,
        exclusive_zero_error_ceiling=317236.4320781094, missing="H, its inverse and 34 clean selector calls",
        global_T=None, global_Q=None, build=False, score=None))
    assert psutil.Process().memory_info().peak_wset < CAP
    (HERE/"receipt.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    (HERE/"partial.json").unlink(missing_ok=True)




# Fused prefix. Split D=q^2 E+qR; transport the two high moments without forming C.
from boolean import SQ


@lru_cache(None)
def four_plan(n):
    rows, G = interpolation(n)
    # e_j are the three leading coefficients of the polynomial part of X^3 A/G.
    e0 = [0]*(n-1)+[1]
    e1 = [0]*(n-2)+[1, G[-2]]
    e2 = [0]*(n-3)+[1, G[-2], G[-3] ^ mul(G[-2], G[-2])]
    # Row w in interpolation() is the coefficients of the Lagrange polynomial.
    # Check all tensor entries defining (P0,...,P3), omitting the implicit leading one.
    tab = np.zeros((4,n,n+3), dtype=np.uint16)
    log = np.zeros(4096, np.uint16)
    log[exp[1:]] = np.arange(4095,dtype=np.uint16)
    pw = np.tile(exp[1:],2)
    def outer(a, b, slot):
        left = np.asarray(a,np.uint16)[:,None]
        right = np.asarray(b,np.uint16)[None,:]
        t = pw[log[left]+log[right]]
        t[(left == 0) | (right == 0)] = 0
        tab[slot,:,:len(b)] ^= t
    for x, v, w in rows:
        for h in range(4):
            outer([mul(power(x,h), u) for u in v], w, h)
    for h in range(1,4):
        for t in range(h):
            outer([e0,e1,e2][t], [0]*(h-1-t)+G, h)
    for h in range(4):
        assert np.array_equal(tab[h], np.eye(n,n+3,h,dtype=np.uint16))
    return rows, G, e0, e1, e2


@lru_cache(None)
def p_squared_sign():
    tab = [[] for _ in range(12)]
    for i in range(12):
        pi = mul(1 << i, 1 << i)
        for j in range(12):
            for t in bits(mul(pi, 1 << j)):
                tab[t].append((i,j))
    return tab


class Fused(Machine):
    def cxmul(self, a, dest, k):
        if not k:
            return
        assert set(a).isdisjoint(dest) and not self.spare.intersection(a+dest)
        code = xtable(k)
        self.o["CX"] += len(code)
        v = self.v
        for i, j in code:
            v[dest[j]] ^= v[a[i]]

    def odd_even(self, d, s, p, rev, B):
        # qR has the low slots pR0, sR0+pR1, R0+sR1, R1.
        # d[0:2] stays untouched on the way out and is allocated clean on the way back.
        if rev:
            x, y = d[2:4]
            self.distribute(p, x, d[:2], [1,1])
            self.add(s,p)
            self.add(y,x)
            self.product(p,0,x,0,target=d[1])
            self.add(y,x)
            self.add(s,p)
            self.distribute(s, y, d[1:3], [1,1])
        self.linear(s,SQ)
        self.linear(p,SQ)
        for parity in (0,1):
            t = d[parity::2]
            N = len(t)-2
            if rev:
                j = 0
                for size in blocks(N,B):
                    self.tile(t,s,p,j,size)
                    j += size
                if parity:
                    self.add(s,t[N+1])
                    self.add(p,t[N])
                d[parity::2] = t
            else:
                if parity:
                    self.add(s,t[N+1])
                    self.add(p,t[N])
                for j in range(N-2,-1,-2):
                    x,y = t[j+2:j+4]
                    self.distribute(s,y,t[j+1:j+3],[1,1])
                    self.add(s,p)
                    self.add(y,x)
                    self.product(p,0,x,0,target=t[j+1])
                    self.add(y,x)
                    self.add(s,p)
                    if j:
                        self.distribute(p,x,t[j:j+2],[1,1])
                    else:
                        self.product(p,0,x,0,target=t[1])
                if N % 2:
                    self.product(s,0,t[2],0,target=t[1])
        self.linear(s,SQ,True)
        self.linear(p,SQ,True)
        if not rev:
            self.product(s,0,d[3],0,target=d[2])
            for i in (0,1):
                for k, z in enumerate(d[i]):
                    self.measure(z)
                    for a,b in charges(1)[k]:
                        self.pay(p[a], d[2+i][b])
                        if i:
                            self.pay(s[a], d[2][b])
                    for a,b in p_squared_sign()[k]:
                        self.pay(p[a], d[4+i][b])
                    self.finish_measure()

    def outer_sum(self, U, left, V, right, dest, weights):
        # Pivot coefficient on the first input is one. On the second use a nonzero pivot.
        assert left[0] == 1 and len(left) == len(U) and len(right) == len(V)
        q = next(j for j,k in enumerate(right) if k)
        inv = power(right[q],4094)
        l = [(t,k) for t,k in zip(U[1:],left[1:]) if k]
        h = [(v,mul(k,inv)) for j,(v,k) in enumerate(zip(V,right)) if j!=q and k]
        for t,k in l:
            self.cxmul(t,U[0],k)
        for t,k in h:
            self.cxmul(t,V[q],k)
        self.distribute(U[0],V[q],dest,[mul(k,right[q]) for k in weights])
        for t,k in h:
            self.cxmul(t,V[q],k)
        for t,k in l:
            self.cxmul(t,U[0],k)

    def bilinear_pair(self, x, y, lo, mid, hi, dest, rev):
        # [x*lo+y*mid, x*mid+y*hi]. hi can alias dest[0]. In that case read it first.
        def first():
            self.add(mid,hi)
            self.product(y,0,hi,0,target=dest[1])
            self.add(mid,hi)
        def both():
            self.add(x,y)
            self.distribute(y,mid,dest,[1,1])
            self.add(x,y)
        def last():
            self.add(mid,lo)
            self.product(x,0,lo,0,target=dest[0])
            self.add(mid,lo)
        for action in ((last,both,first) if rev else (first,both,last)):
            action()

    def contractions(self, S, s, p, R, E, rev):
        n = len(E)
        rows,G,e0,e1,e2 = four_plan(n)
        assert len(S)==n+4
        low = [self.alloc(12),self.alloc(12)]
        for i in (0,1):
            self.add(S[n+i],low[i])
        hi = S[n+2:n+4]
        Z = low+hi
        def residual():
            self.bilinear_pair(*R,*S[:3],hi,rev)
        def quadratic():
            self.bilinear_pair(p,s,*low,hi[0],hi,rev)
        def lead():
            self.outer_sum(E[-1:],[1],S[2:n+3],G,hi[1:],[1])
        def memory():
            # The only dependence on S[n+2] is in lead(). Interpose the shear
            # while the P0,P1 registers are born (or measured), keeping the correction exact.
            self.product(s,0,hi[0],0,target=hi[1])
        if rev:
            residual()
            memory()
        else:
            lead()
        def mix(a,b):
            return [x^y for x,y in zip(a,b)]
        def tail(e,t,w):
            k = next(i for i,v in enumerate(e) if v)
            self.outer_sum(E[k:],e[k:], S[:len(t)],t, Z,w)
        t0,t1 = G+[0],[0]+G
        # Added to P1,P2,P3 respectively: e0*t0, e0*t1+e1*t0, e1*t1+e2*t0.
        tail(e0,t0,[0,1,1,0])
        tail(e1,t1,[0,0,1,1])
        tail(mix(e0,e1),mix(t0,t1),[0,0,1,0])
        tail(e2,t0,[0,0,0,1])
        for x,v,w in rows:
            self.outer_sum(E,v,S[:n],w,Z,[1,x,mul(x,x),power(x,3)])
        if rev:
            memory()
            quadratic()
            lead()
        else:
            quadratic()
            residual()
        for i in (0,1):
            self.erase(low[i],[S[n+i]],[(E[j],S[j+i],1) for j in range(n)])


def q2_call(S,D,mid,ab,n,r,rev):
    m = r-2
    ell = m-2
    h = (ell-1)//2
    B = max_block(r,36)
    w = Fused(mid if rev else S+D,n,r,12 if rev else 0)
    w.boundary = live(r)
    small = w.words[:r]
    if rev:
        a,b,p = w.words[r:r+3]
        d = [None,None]+w.words[r+3:]
        w.add(a,b)
        w.contractions(small,b,p,d[2:4],d[4:],True)
        d[:2] = [w.alloc(12),w.alloc(12)]
        w.odd_even(d,b,p,True,B)
        w.add(a,b)
        w.erase_p(p,a,b)
        w.factor_xor(d,[a,b],D,ab,True)
        answer,bill = w.finish(small+d)
        assert answer == S+D
        div = 3+ell+len(blocks(h,B))+len(blocks(h+1,B))
        ct = ell+13
    else:
        d = w.words[r:]
        a,b = w.alloc(12),w.alloc(12)
        w.factor_xor(d,[a,b],D,ab,False)
        p = w.product(a,0,b,0)
        w.add(a,b)
        w.odd_even(d,b,p,False,B)
        w.contractions(small,b,p,d[2:4],d[4:],False)
        w.add(a,b)
        answer,bill = w.finish(small+[a,b,p]+d[2:],12)
        assert answer == mid
        div = 3*h+2+1  # Includes creating p from a,b.
        ct = ell+11
    assert bill["T"] == (div+ct)*42, (bill["T"],div,ct)
    return answer,bill

def q2_check():
    start = time.monotonic()
    vm = reference_setup()
    x = fixtures()
    n = len(x)
    prior = json.loads((HERE/"receipt.json").read_text(encoding="utf-8"))
    pf = prior["PROJECTED"]["conditional_sums"]
    if not QUICK:
        assert stream_sha(x) == prior["VERIFIED"]["all_pair_sha256"]
    print("q^2 cohort",n,flush=True)
    records = []
    S = np.zeros((n,35),np.uint16,order="F")
    poly = np.empty((n,35),np.uint16,order="F")
    ywork = np.empty((n,35),np.uint16,order="F")
    poly[:,0] = x[:,34]
    def take(j):
        a,u = x[:,j],x[:,j+35]
        for k in range(35):
            S[:,k] ^= u
            if k != 34:
                u = vm(a,u)
    def extend(k,a):
        poly[:,k] = poly[:,k-1] ^ a
        for j in range(k-1,0,-1):
            poly[:,j] = poly[:,j-1] ^ vm(poly[:,j],a)
        poly[:,0] = vm(poly[:,0],a)
    def planes(*cols):
        return pack(np.column_stack(cols))
    take(34)
    c = poly[:,:1]
    for r in range(3,36,2):
        i=35-r
        take(i+1)
        take(i)
        a,b,u,v = (x[:,k] for k in (i,i+1,i+35,i+36))
        s,p = a^b,vm(a,b)
        if not QUICK:
            assert stream_sha(c[:102440],(s,p)) == PRIOR["cut_hashes"][str(r)][1]
        y = ywork[:,:r-2]
        y[:] = c
        extend(r-2,b)
        extend(r-1,a)
        d = poly[:,:r]
        if r < 11:
            c=d
            continue
        if not QUICK:
            assert stream_sha(d[:102440]) == PRIOR["cut_hashes"][str(r)][0]
        m=r-2
        ell=m-2
        y[:,-1] ^= s
        y[:,-2] ^= p
        for j in range(ell-1,-1,-1):
            y[:,j+1] ^= vm(y[:,j+2],s)
            y[:,j] ^= vm(y[:,j+2],p)
        U = vm(y[:,0]^vm(y[:,1],a),u)
        V = vm(y[:,0]^vm(y[:,1],b),v)
        high = planes(U^V,vm(a,U)^vm(b,V))
        S0,D,ab = pack(S[:,:r]),pack(d),planes(a,b)
        cut = S0[:m]+high+ab+planes(p)+pack(y)
        mid,f = q2_call(S0,D,cut,ab,n,r,False)
        restored,g = q2_call(S0,D,mid,ab,n,r,True)
        assert restored == S0+D
        costs={}
        for mode,held in (("sp",0),("ab",12)):
            prev = next(t for t in prior["VERIFIED"]["per_stage"][mode] if t["r"]==r)
            # Replace F,I and both contractions, and omit the first and last C<->(R,E).
            old = prev["F"]["T"]+prev["I"]["T"]-prev["fused_saving_vs_standalone_F"]
            old += 42*(2*(m+1)+3*((ell-1)//2)+2+ell+len(blocks(ell,max_block(r,held))))
            # SP may use the same narrow B, omitting the AB product and its final HMR.
            new = f["T"]+g["T"]-42*int(mode=="sp")
            costs[mode] = dict(replaced=old, replacement=new, delta=old-new)
            assert old > new
        records.append(dict(r=r,live=live(r),selector_scratch=QMAX-live(r)-24,
                            forward_ab=f,inverse_ab=g,prices=costs))
        print("q^2",r,"private",psutil.Process().memory_info().private,"delta", *(costs[z]["delta"] for z in ("sp","ab")),
              "elapsed",round(time.monotonic()-start,1),flush=True)
        del S0,D,mid,cut,restored
        c=d
    proj={}
    for mode in ("sp","ab"):
        saving=sum(t["prices"][mode]["delta"] for t in records)
        known=pf[mode]["fused_known"]-saving
        proj[mode] = dict(previous_conditional_subtotal=pf[mode]["fused_known"],
                          additional_saving=saving,known=known,
                          remaining_exclusive=317236.4320781094-known)
    hmr = sum(t["forward_ab"]["ops"]["HMR"]+t["inverse_ab"]["ops"]["HMR"] for t in records)
    print("q^2 totals",proj,"HMR",hmr,flush=True)
    if QUICK:
        return
    rec = dict(VERIFIED=dict(
        scope="AB gates up to (M0,M1,a,b,p,R,E) and back; simulated selector XORs. SP prices reuse this schedule.",
        common_weighted=102400,common_directed=40, further_directed=n-102440,
        prior_pair_sha256=PRIOR["pair_sha256"],all_pair_sha256=stream_sha(x),matched_prior_cut_hashes=2*len(records),
        levels=records, HMR_per_shot=hmr,weighted_HMR=102400*hmr,
        max_Q=max(t[k]["Q"] for t in records for k in ("forward_ab","inverse_ab")),
        max_RSS_bytes_before_receipt=psutil.Process().memory_info().peak_wset,
        runtime_s=round(time.monotonic()-start,3),unpaid_HMR_coefficients=0,value_reset_errors=0),
        PROJECTED=dict(conditional_sums=proj,assumed_Q=876,global_Q=None,global_T=None,score=None,
                       missing="H in both directions and all clean selector XORs",build=False))
    (HERE/"quadratic.json").write_text(json.dumps(rec,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
    q2_check()

