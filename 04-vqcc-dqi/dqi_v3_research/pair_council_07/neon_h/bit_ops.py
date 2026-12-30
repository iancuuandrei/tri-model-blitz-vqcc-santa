# SPDX-License-Identifier: Apache-2.0
"""Exact bit-level reversible gate circuits at Q <= 876 for neon_h:
1. BitSim: X, CX, CCX, SWAP, CSWAP, HMR, CZ_IF, Z_IF bit-parallel simulator
   matching pair_council_02/chair/boolean.py and pair_council_06/chair/tail.py.
2. low_bit: (N, D) <-> (S_0..34, D) in EXACTLY 6,174 T, Q = 840, 0 ancillas, 0 HMR.
3. horner_merge_bit: O(n^2) reversible Horner merge CF <-> (N, D) (both forward & inverse!)
   at Q <= 876 with exact HMR sign checks on every measurement!
4. dc_series_inv_bit: Unconditional O(n log n) Frobenius D&C series inversion (involution)
   on [1..min_P] + HMR-gated [min_P+1..max_P] at Q <= 876!
"""
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
import hashlib, json, struct, sys
from pathlib import Path
import numpy as np
from gf import mul, inv, power, FROB_NP

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
R2_CHAIR = R / "pair_council_02" / "chair"
if str(R2_CHAIR) not in sys.path:
    sys.path.insert(0, str(R2_CHAIR))
import retain as ret_mod
from check import terms as GF_TERMS

# Precompile GF(4096) multiplication terms (42 bilinear terms) for fast BitSim execution
def _bits(mask):
    return [i for i in range(mask.bit_length()) if (mask >> i) & 1]

@lru_cache(None)
def compiled_mul_plan(frob_a=0, frob_b=0):
    """Precompile 42-term GF(4096) multiply a^(2^frob_a) * b^(2^frob_b) -> dest."""
    def twist(form, p):
        if p == 0:
            return form
        return sum(1 << i for i in range(12) if (form & int(FROB_NP[p][1 << i])).bit_count() & 1)
    ops = []
    for form, d in GF_TERMS:
        l = twist(form, frob_a)
        r = twist(form, frob_b)
        p = (l & -l).bit_length() - 1
        q = (r & -r).bit_length() - 1
        w = _bits(d)
        prep_a = [h for h in _bits(l) if h != p]
        prep_b = [h for h in _bits(r) if h != q]
        fan_d = w[1:]
        ops.append((p, q, w[0], tuple(prep_a), tuple(prep_b), tuple(fan_d)))
    return tuple(ops)

@lru_cache(None)
def compiled_mul_pay_plan(frob_a=0, frob_b=0):
    """Precompile per-bit HMR payment plan for erasing dest = a^(2^frob_a) * b^(2^frob_b)."""
    def twist(form, p):
        if p == 0:
            return form
        return sum(1 << i for i in range(12) if (form & int(FROB_NP[p][1 << i])).bit_count() & 1)
    by_bit = [[] for _ in range(12)]
    for form, d in GF_TERMS:
        l = twist(form, frob_a)
        r = twist(form, frob_b)
        p = (l & -l).bit_length() - 1
        q = (r & -r).bit_length() - 1
        prep_a = tuple(h for h in _bits(l) if h != p)
        prep_b = tuple(h for h in _bits(r) if h != q)
        for bit in _bits(d):
            by_bit[bit].append((p, q, prep_a, prep_b))
    return tuple(tuple(x) for x in by_bit)

@lru_cache(None)
def inv3_inplace_ops():
    """Synthesize exact minimum-CCX in-place 3-bit involution for ret_mod.Z (0 ancillas!)."""
    target = tuple(ret_mod.eval_form(ret_mod.Z, x) for x in range(8))
    assert sorted(target) == list(range(8)) and all(target[target[x]] == x for x in range(8))
    # BFS (0-1 Dijkstra) over 3-bit gates: X(i) cost 0, CX(i,j) cost 0, CCX(i,j,k) cost 1
    from collections import deque
    gates = []
    for i in range(3):
        gates.append((0, ("X", i), tuple(x ^ (1 << i) for x in range(8))))
        for j in range(3):
            if i != j:
                gates.append((0, ("CX", i, j), tuple(x ^ (((x >> i) & 1) << j) for x in range(8))))
    for i in range(3):
        for j in range(i + 1, 3):
            k = 3 - i - j
            gates.append((1, ("CCX", i, j, k), tuple(x ^ ((((x >> i) & (x >> j)) & 1) << k) for x in range(8))))
    start = tuple(range(8))
    dist = {start: 0}
    parent = {start: None}
    dq = deque([start])
    while dq:
        cur = dq.popleft()
        if cur == target:
            ops = []
            while parent[cur] is not None:
                prev, g = parent[cur]
                ops.append(g)
                cur = prev
            ops.reverse()
            # Verify!
            st = list(range(8))
            for g in ops:
                if g[0] == "X":
                    st = [v ^ (1 << g[1]) for v in st]
                elif g[0] == "CX":
                    st = [v ^ (((v >> g[1]) & 1) << g[2]) for v in st]
                else:
                    st = [v ^ ((((v >> g[1]) & (v >> g[2])) & 1) << g[3]) for v in st]
            assert tuple(st) == target
            return tuple(ops)
        d = dist[cur]
        for w, g, perm in gates:
            nxt = tuple(perm[v] for v in cur)
            nd = d + w
            if nd < dist.get(nxt, 99):
                dist[nxt] = nd
                parent[nxt] = (cur, g)
                if w == 0:
                    dq.appendleft(nxt)
                else:
                    dq.append(nxt)
    raise RuntimeError("No 3-bit synthesis found")

@lru_cache(None)
def compiled_form_plan(prog_id):
    """Precompile quadratic form N/T/Z/W/H from retain.py."""
    prog = (ret_mod.N, ret_mod.T, ret_mod.Z, ret_mod.W, ret_mod.H)[prog_id]
    fwd = []
    pay = {}
    for a, b, c in prog:
        l, r, prep = ret_mod.pivots(a, b)
        w = _bits(c)
        fwd.append((l, r, w[0], tuple(w[1:]), tuple(prep)))
        for bit in w:
            pay.setdefault(bit, []).append((l, r, tuple(prep)))
    return tuple(fwd), {k: tuple(v) for k, v in pay.items()}

@lru_cache(None)
def const_mul_cx_pairs(c):
    """Return list of (src_bit, dst_bit) for XORing c*src into disjoint dst (12x12 GF(2) matrix)."""
    pairs = []
    for i in range(12):
        v = mul(c, 1 << i)
        for j in range(12):
            if (v >> j) & 1:
                pairs.append((i, j))
    return tuple(pairs)

@lru_cache(None)
def const_mul_inplace_ops(c):
    """Synthesize invertible in-place 12x12 GF(2) matrix x -> c*x as CX(src, dst) ops."""
    assert c != 0
    cols = [mul(c, 1 << i) for i in range(12)]
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(12)) for i in range(12)]
    seq = []
    def add(i, j):
        seq.append((i, j))
        rows[j] ^= rows[i]
    for i in range(12):
        if not ((rows[i] >> i) & 1):
            piv = next(j for j in range(i + 1, 12) if (rows[j] >> i) & 1)
            add(piv, i)
        for j in range(12):
            if i != j and ((rows[j] >> i) & 1):
                add(i, j)
    assert rows == [1 << i for i in range(12)]
    return tuple(reversed(seq))

def pack_words(arr_2d):
    """Pack shape (n, W) uint16 array into list of W lists of 12 Python-int bitplanes."""
    n, W = arr_2d.shape
    out = []
    for col in range(W):
        v = arr_2d[:, col]
        planes = []
        for b in range(12):
            bits_b = ((v >> b) & 1).astype(np.uint8)
            planes.append(int.from_bytes(np.packbits(bits_b, bitorder="little").tobytes(), "little"))
        out.append(planes)
    return out

def unpack_words(blocks, n):
    """Unpack list of W lists of 12 bitplanes into shape (n, W) uint16 array."""
    nbytes = (n + 7) // 8
    out = np.zeros((n, len(blocks)), dtype=np.uint16)
    for col, planes in enumerate(blocks):
        z = out[:, col]
        for b in range(12):
            raw = np.frombuffer(planes[b].to_bytes(nbytes, "little"), dtype=np.uint8)
            z |= np.unpackbits(raw, bitorder="little")[:n].astype(np.uint16) << b
    return out


class BitSim:
    """Fast exact bit-plane simulator: X, CX, CCX, SWAP, CSWAP, HMR, CZ_IF, Z_IF.
    Counts CCX, CCZ, CSWAP = 1 T each; verifies every HMR measurement sign across all n lanes.
    """
    kinds = {op: i for i, op in enumerate(("X", "CX", "CCX", "SWAP", "CSWAP", "HMR", "CZ_IF", "Z_IF"))}

    def __init__(self, word_planes, n, n_clean=36, hash_events=True):
        self.n = n
        self.one = (1 << n) - 1
        self.base_live = len(word_planes) * 12
        flat = [b for w in word_planes for b in w]
        self.n_init = len(flat)
        self.v = flat + [0] * n_clean
        self.free = list(reversed(range(self.n_init, self.n_init + n_clean)))
        self.spare = set(self.free)
        self.peak = self.base_live
        self.o = Counter()
        self.hash_events = hash_events
        self.hash = hashlib.sha256()
        self._ev_buf = bytearray()
        self.pending = None
        self.hmr_lanes_checked = 0
        self.words = [list(range(12 * i, 12 * i + 12)) for i in range(len(word_planes))]

    def _ev(self, op, i=65535, j=65535, k=65535):
        self.o[op] += 1
        if self.hash_events:
            self._ev_buf.extend(struct.pack("<BHHH", self.kinds[op], i, j, k))
            if len(self._ev_buf) >= 65536:
                self.hash.update(self._ev_buf)
                self._ev_buf.clear()

    def alloc(self, k=1):
        ids = [self.free.pop() for _ in range(k)]
        for i in ids:
            self.spare.remove(i)
            assert self.v[i] == 0
        used = (len(self.v) - self.n_init) - len(self.free)
        if self.base_live + used > self.peak:
            self.peak = self.base_live + used
        return ids if k > 1 else ids[0]

    def release(self, x):
        if isinstance(x, (list, tuple)):
            for i in reversed(x):
                self.release(i)
            return
        assert self.v[x] == 0 and x >= self.n_init and x not in self.spare
        self.free.append(x)
        self.spare.add(x)

    def x(self, i):
        assert i not in self.spare
        self.v[i] ^= self.one
        self._ev("X", i)

    def cx(self, i, j):
        assert i != j and i not in self.spare and j not in self.spare
        self.v[j] ^= self.v[i]
        self._ev("CX", i, j)

    def ccx(self, i, j, k):
        assert i != j and i != k and j != k
        assert i not in self.spare and j not in self.spare and k not in self.spare
        self.v[k] ^= self.v[i] & self.v[j]
        self._ev("CCX", i, j, k)

    def cswap_bit(self, ctrl, i, j):
        assert ctrl != i and ctrl != j and i != j
        assert ctrl not in self.spare and i not in self.spare and j not in self.spare
        v = self.v
        d = v[ctrl] & (v[i] ^ v[j])
        v[i] ^= d
        v[j] ^= d
        self._ev("CSWAP", ctrl, i, j)

    def swap_word(self, a, b, ctrl=None):
        if ctrl is None:
            for i, j in zip(a, b, strict=True):
                self.v[i], self.v[j] = self.v[j], self.v[i]
                self._ev("SWAP", i, j)
        else:
            for i, j in zip(a, b, strict=True):
                self.cswap_bit(ctrl, i, j)

    def measure(self, i):
        assert self.pending is None and i not in self.spare
        self.pending = self.v[i]
        self.v[i] = 0
        self._ev("HMR", i)
        self.release(i)

    def pay(self, a, b=None):
        assert self.pending is not None and a not in self.spare
        if b is None:
            self.pending ^= self.v[a]
            self._ev("Z_IF", a)
        else:
            assert b not in self.spare and a != b
            self.pending ^= self.v[a] & self.v[b]
            self._ev("CZ_IF", a, b)

    def finish_measure(self):
        assert self.pending == 0, "HMR sign check failed on at least one lane!"
        self.pending = None
        self.hmr_lanes_checked += self.n

    def remove_and(self, p, a, b):
        self.measure(p)
        self.pay(a, b)
        self.finish_measure()

    @contextmanager
    def and_bit(self, a, b):
        t = self.alloc()
        self.ccx(a, b, t)
        yield t
        self.remove_and(t, a, b)

    def add_word(self, src, dst, ctrl=None):
        if ctrl is None:
            for i, j in zip(src, dst, strict=True):
                self.cx(i, j)
        else:
            for i, j in zip(src, dst, strict=True):
                self.ccx(ctrl, i, j)

    def multi_and_xor(self, bits_in, target):
        """XOR AND(bits_in) into target using len(bits_in)-1 CCX and len(bits_in)-2 HMR-erased ancillas."""
        k = len(bits_in)
        assert k >= 1
        if k == 1:
            self.cx(bits_in[0], target)
            return
        if k == 2:
            self.ccx(bits_in[0], bits_in[1], target)
            return
        path = [bits_in[0]]
        for b in bits_in[1:-1]:
            z = self.alloc()
            self.ccx(path[-1], b, z)
            path.append(z)
        self.ccx(path[-1], bits_in[-1], target)
        for i in range(len(path) - 1, 0, -1):
            self.remove_and(path[i], path[i - 1], bits_in[i])

    def multi_and_erase(self, bits_in, target):
        """Erase target == AND(bits_in) via HMR (costs len(bits_in)-2 CCX instead of len(bits_in)-1!)."""
        k = len(bits_in)
        assert k >= 1
        if k == 1:
            self.cx(bits_in[0], target)
            self.release(target)
            return
        if k == 2:
            self.remove_and(target, bits_in[0], bits_in[1])
            return
        path = [bits_in[0]]
        for b in bits_in[1:-1]:
            z = self.alloc()
            self.ccx(path[-1], b, z)
            path.append(z)
        self.remove_and(target, path[-1], bits_in[-1])
        for i in range(len(path) - 1, 0, -1):
            self.remove_and(path[i], path[i - 1], bits_in[i])

    def is_zero_xor(self, w, target):
        """XOR [w == 0] into target (11 CCX for 12-bit word, 10 HMR)."""
        for i in w:
            self.x(i)
        self.multi_and_xor(w, target)
        for i in w:
            self.x(i)

    def is_zero_erase(self, w, target):
        """Erase target == [w == 0] via HMR (10 CCX for 12-bit word, 11 HMR)."""
        for i in w:
            self.x(i)
        self.multi_and_erase(w, target)
        for i in w:
            self.x(i)

    def is_nz_alloc(self, w):
        """Allocate 1 bit equal to [w != 0] (11 CCX)."""
        t = self.alloc()
        self.is_zero_xor(w, t)
        self.x(t)
        return t

    def is_nz_erase(self, w, t):
        """Erase t == [w != 0] via HMR (10 CCX)."""
        self.x(t)
        self.is_zero_erase(w, t)

    # ---------- GF(4096) Multiplication & Retain Inversion ----------
    def mul_xor(self, a, b, dest, frob_a=0, frob_b=0):
        """XOR a^(2^frob_a) * b^(2^frob_b) into disjoint dest (42 CCX, 0 ancillas)."""
        assert set(a).isdisjoint(b) and set(a).isdisjoint(dest) and set(b).isdisjoint(dest)
        if not self.hash_events:
            v = self.v
            cx_cnt = 0
            for p, q, d0, pa, pb, fd in compiled_mul_plan(frob_a, frob_b):
                ap = a[p]
                bq = b[q]
                dd0 = dest[d0]
                for h in pa:
                    v[ap] ^= v[a[h]]
                for h in pb:
                    v[bq] ^= v[b[h]]
                for h in fd:
                    v[dest[h]] ^= v[dd0]
                v[dd0] ^= v[ap] & v[bq]
                for h in fd:
                    v[dest[h]] ^= v[dd0]
                for h in pb:
                    v[bq] ^= v[b[h]]
                for h in pa:
                    v[ap] ^= v[a[h]]
                cx_cnt += 2 * (len(pa) + len(pb) + len(fd))
            self.o["CCX"] += 42
            self.o["CX"] += cx_cnt
            return
        for p, q, d0, pa, pb, fd in compiled_mul_plan(frob_a, frob_b):
            for h in pa:
                self.cx(a[h], a[p])
            for h in pb:
                self.cx(b[h], b[q])
            for h in fd:
                self.cx(dest[d0], dest[h])
            self.ccx(a[p], b[q], dest[d0])
            for h in fd:
                self.cx(dest[d0], dest[h])
            for h in reversed(pb):
                self.cx(b[h], b[q])
            for h in reversed(pa):
                self.cx(a[h], a[p])

    def mul_erase(self, a, b, dest, frob_a=0, frob_b=0):
        """Erase dest == a^(2^frob_a) * b^(2^frob_b) via HMR (0 CCX, 12 HMR!)."""
        assert set(a).isdisjoint(b) and set(a).isdisjoint(dest) and set(b).isdisjoint(dest)
        by_bit = compiled_mul_pay_plan(frob_a, frob_b)
        if not self.hash_events:
            v = self.v
            cx_cnt = 0
            cz_cnt = 0
            for bit in range(12):
                wbit = dest[bit]
                assert self.pending is None and wbit not in self.spare
                pend = v[wbit]
                v[wbit] = 0
                self.release(wbit)
                for p, q, pa, pb in by_bit[bit]:
                    ap = a[p]
                    bq = b[q]
                    for h in pa:
                        v[ap] ^= v[a[h]]
                    for h in pb:
                        v[bq] ^= v[b[h]]
                    pend ^= v[ap] & v[bq]
                    for h in pb:
                        v[bq] ^= v[b[h]]
                    for h in pa:
                        v[ap] ^= v[a[h]]
                    cx_cnt += 2 * (len(pa) + len(pb))
                    cz_cnt += 1
                assert pend == 0, "HMR sign check failed on mul_erase!"
                self.hmr_lanes_checked += self.n
            self.o["HMR"] += 12
            self.o["CX"] += cx_cnt
            self.o["CZ_IF"] += cz_cnt
            return
        for bit in range(12):
            self.measure(dest[bit])
            for p, q, pa, pb in by_bit[bit]:
                for h in pa:
                    self.cx(a[h], a[p])
                for h in pb:
                    self.cx(b[h], b[q])
                self.pay(a[p], b[q])
                for h in reversed(pb):
                    self.cx(b[h], b[q])
                for h in reversed(pa):
                    self.cx(a[h], a[p])
            self.finish_measure()

    def _form(self, prog_id, w, k, erase=None):
        fwd, pay = compiled_form_plan(prog_id)
        if not self.hash_events:
            v = self.v
            cx_cnt = 0
            if erase is None:
                out = self.alloc(k)
                ccx_cnt = 0
                for l, r, d0, fd, prep in fwd:
                    for x, y in prep:
                        v[w[y]] ^= v[w[x]]
                    od0 = out[d0]
                    for h in fd:
                        v[out[h]] ^= v[od0]
                    if r is None:
                        v[od0] ^= v[w[l]]
                        cx_cnt += 1
                    else:
                        v[od0] ^= v[w[l]] & v[w[r]]
                        ccx_cnt += 1
                    for h in fd:
                        v[out[h]] ^= v[od0]
                    for x, y in reversed(prep):
                        v[w[y]] ^= v[w[x]]
                    cx_cnt += 2 * (len(prep) + len(fd))
                self.o["CX"] += cx_cnt
                self.o["CCX"] += ccx_cnt
                return out
            else:
                cz_cnt = 0
                z_cnt = 0
                for bit in range(k):
                    wb = erase[bit]
                    assert self.pending is None and wb not in self.spare
                    pend = v[wb]
                    v[wb] = 0
                    self.release(wb)
                    for l, r, prep in pay.get(bit, ()):
                        for x, y in prep:
                            v[w[y]] ^= v[w[x]]
                        if r is None:
                            pend ^= v[w[l]]
                            z_cnt += 1
                        else:
                            pend ^= v[w[l]] & v[w[r]]
                            cz_cnt += 1
                        for x, y in reversed(prep):
                            v[w[y]] ^= v[w[x]]
                        cx_cnt += 2 * len(prep)
                    assert pend == 0, "HMR sign check failed on _form erase!"
                    self.hmr_lanes_checked += self.n
                self.o["HMR"] += k
                self.o["CX"] += cx_cnt
                self.o["CZ_IF"] += cz_cnt
                self.o["Z_IF"] += z_cnt
                return
        if erase is None:
            out = self.alloc(k)
            for l, r, d0, fd, prep in fwd:
                for x, y in prep:
                    self.cx(w[x], w[y])
                for h in fd:
                    self.cx(out[d0], out[h])
                if r is None:
                    self.cx(w[l], out[d0])
                else:
                    self.ccx(w[l], w[r], out[d0])
                for h in fd:
                    self.cx(out[d0], out[h])
                for x, y in reversed(prep):
                    self.cx(w[x], w[y])
            return out
        else:
            for bit in range(k):
                self.measure(erase[bit])
                for l, r, prep in pay.get(bit, ()):
                    for x, y in prep:
                        self.cx(w[x], w[y])
                    self.pay(w[l], None if r is None else w[r])
                    for x, y in reversed(prep):
                        self.cx(w[x], w[y])
                self.finish_measure()

    def _inv3_inplace(self, t):
        for g in inv3_inplace_ops():
            if g[0] == "X":
                self.x(t[g[1]])
            elif g[0] == "CX":
                self.cx(t[g[1]], t[g[2]])
            else:
                self.ccx(t[g[1]], t[g[2]], t[g[3]])

    def inv_alloc(self, d):
        """Allocate 12-bit register h = d^(4094) using retain.py tower + 0-ancilla in-place GF(8) inverse!
        Peak extra bits during call: 27 (12 h + 6 n + 6 w + 3 t), leaving ONLY 12 bits (h) live!
        """
        n = self._form(0, d, 6)
        t = self._form(1, n, 3)
        self._inv3_inplace(t)
        w = self._form(3, n + t, 6)
        self._inv3_inplace(t)
        self._form(1, n, 3, t)
        h = self._form(4, d + w, 12)
        # Immediately free w and n so only 12 bits (h) remain live during scaling loop!
        t = self._form(1, n, 3)
        self._inv3_inplace(t)
        self._form(3, n + t, 6, w)
        self._inv3_inplace(t)
        self._form(1, n, 3, t)
        self._form(0, d, 6, n)
        return h

    def inv_erase(self, d, h):
        """Erase 12-bit register h == d^(4094) via HMR! Peak extra bits: 27."""
        n = self._form(0, d, 6)
        t = self._form(1, n, 3)
        self._inv3_inplace(t)
        w = self._form(3, n + t, 6)
        self._inv3_inplace(t)
        self._form(1, n, 3, t)
        self._form(4, d + w, 12, h)
        t = self._form(1, n, 3)
        self._inv3_inplace(t)
        self._form(3, n + t, 6, w)
        self._inv3_inplace(t)
        self._form(1, n, 3, t)
        self._form(0, d, 6, n)

    def scale_words(self, d, targets, divide, ctrl=None):
        """Scale each word v in targets by d (divide=False) or d^{-1} (divide=True), optionally controlled by ctrl.
        Precondition: whenever active (ctrl==1 or ctrl is None) and d==0, all targets must be 0.
        Uses retain.py HMR transfer: 78 T/word controlled (42 T uncontrolled) + 120 T total for inv_alloc/inv_erase.
        Peak ancillas: 24 bits (during inv_alloc/inv_erase and during targets loop: 12 h + 12 temp)!
        """
        if not targets:
            return
        h = self.inv_alloc(d)
        first = h if divide else d
        for v in targets:
            temp = self.alloc(12)
            self.mul_xor(first, v, temp)
            self.swap_word(v, temp, ctrl)
            if ctrl is not None:
                self.swap_word(d, h, ctrl)
            payer = first if ctrl is not None else (d if divide else h)
            self.mul_erase(payer, v, temp)
            if ctrl is not None:
                self.swap_word(d, h, ctrl)
        self.inv_erase(d, h)

    def stats(self):
        assert len(self.free) == len(self.v) - self.n_init and self.pending is None
        assert all(self.v[i] == 0 for i in self.free)
        if self.hash_events and self._ev_buf:
            self.hash.update(self._ev_buf)
            self._ev_buf.clear()
        T = self.o["CCX"] + self.o["CSWAP"]
        return dict(
            T=T,
            Q=self.peak,
            aux_peak=self.peak - self.base_live,
            HMR=self.o["HMR"],
            HMR_lanes_checked=self.hmr_lanes_checked,
            ops=dict(self.o),
            ledger_sha256=self.hash.hexdigest() if self.hash_events else None,
        )


# =============================================================================
# BIT-LEVEL CIRCUIT 1: low_bit ((N, D) <-> (S_0..34, D)) — 6,174 T, Q=840, 0 HMR
# =============================================================================
@lru_cache(None)
def transpose_plan(n):
    assert 2 <= n <= 35
    m = n // 2
    out = []
    for a in range(n - 1):
        poly = [1]
        den = 1
        for b in range(n - 1):
            if a != b:
                poly = [mul(b, x) ^ y for x, y in zip(poly + [0], [0] + poly)]
                den = mul(den, a ^ b)
        iden = inv(den)
        d = [mul(x, iden) for x in poly]
        l = [power(a, i) for i in reversed(range(m))]
        r = [power(a, i) for i in range(n - m)]
        assert l[-1] == 1 and r[0] == 1 and any(d)
        out.append((tuple(l), tuple(d), tuple(r)))
    return tuple(out)

def apply_low_bit(sim, s_words, d_words, rev=False):
    """Exact zero-ancilla, zero-HMR bit-level triangular conversion:
    Forward (rev=False): s_words = [N_{n-1}, ..., N_0] -> [S_0, ..., S_{n-1}]
    Inverse (rev=True):  s_words = [S_0, ..., S_{n-1}] -> [N_{n-1}, ..., N_0]
    where d_words = [D_{n-1}, ..., D_0] (descending non-monic coeffs d_1..d_n of D).
    Exact T = f_low(n) * 42 (6,174 T for n=35), 0 ancillas, 0 HMR!
    """
    n = len(s_words)
    if n <= 1:
        return
    m = n // 2
    left, right = s_words[:m], s_words[m:]
    if not rev:
        apply_low_bit(sim, left, d_words[:m], False)
    else:
        apply_low_bit(sim, right, d_words[:n - m], True)

    d_slice = d_words[:n - 1]  # d_1 .. d_{n-1}
    for l, d, r in transpose_plan(n):
        # 1. Prepare linear(left, l) in place on left[-1] (since l[-1] == 1!)
        lpiv = left[-1]
        for idx in range(m - 1):
            c = l[idx]
            if c:
                w = left[idx]
                for sb, db in const_mul_cx_pairs(c):
                    sim.cx(w[sb], lpiv[db])
        # 2. Prepare linear(d_slice, d) in place on d_slice[dpiv_i]
        dpiv_i = next(i for i, c in enumerate(d) if c)
        dpiv = d_slice[dpiv_i]
        dpiv_ops = const_mul_inplace_ops(d[dpiv_i])
        for sb, db in dpiv_ops:
            sim.cx(dpiv[sb], dpiv[db])
        for idx, c in enumerate(d):
            if idx != dpiv_i and c:
                w = d_slice[idx]
                for sb, db in const_mul_cx_pairs(c):
                    sim.cx(w[sb], dpiv[db])
        # 3. Conjugate fan-out on right[1..] from right[0] (since r[0] == 1!)
        rpiv = right[0]
        for idx in range(1, len(right)):
            c = r[idx]
            if c:
                w = right[idx]
                for sb, db in const_mul_cx_pairs(c):
                    sim.cx(rpiv[sb], w[db])
        # 4. Multiply lpiv * dpiv directly into rpiv (42 CCX, 0 ancillas!)
        sim.mul_xor(lpiv, dpiv, rpiv)
        # 5. Undo fan-out conjugation -> right[idx] now has += r[idx] * (lpiv * dpiv)!
        for idx in range(len(right) - 1, 0, -1):
            c = r[idx]
            if c:
                w = right[idx]
                for sb, db in const_mul_cx_pairs(c):
                    sim.cx(rpiv[sb], w[db])
        # 6. Undo linear(d_slice, d)
        for idx in range(len(d) - 1, -1, -1):
            c = d[idx]
            if idx != dpiv_i and c:
                w = d_slice[idx]
                for sb, db in const_mul_cx_pairs(c):
                    sim.cx(w[sb], dpiv[db])
        for sb, db in reversed(dpiv_ops):
            sim.cx(dpiv[sb], dpiv[db])
        # 7. Undo linear(left, l)
        for idx in range(m - 2, -1, -1):
            c = l[idx]
            if c:
                w = left[idx]
                for sb, db in const_mul_cx_pairs(c):
                    sim.cx(w[sb], lpiv[db])

    if not rev:
        apply_low_bit(sim, right, d_words[:n - m], False)
    else:
        apply_low_bit(sim, left, d_words[:m], True)


# =============================================================================
# BIT-LEVEL CIRCUIT 2: O(n^2) Reversible Horner Merge (Monic, Q <= 876, Fwd & Inv!)
# =============================================================================
def _ctrl_inc(sim, reg, ctrl, dec=False):
    """Controlled increment (dec=False) or decrement (dec=True) of a k-bit little-endian register reg by 1.
    Uses k-1 CCX and k-2 HMR-erased ancillas (or ripple-carry).
    """
    k = len(reg)
    if k == 1:
        sim.cx(ctrl, reg[0])
        return
    # Compute carry chain: c[0] = ctrl, c[i] = c[i-1] & (reg[i-1] if not dec else ~reg[i-1])
    if dec:
        for b in reg[:-1]:
            sim.x(b)
    carries = [ctrl]
    for i in range(k - 1):
        z = sim.alloc()
        sim.ccx(carries[-1], reg[i], z)
        carries.append(z)
    # Toggle top bit reg[k-1] by carries[k-1]
    sim.cx(carries[-1], reg[k - 1])
    # Uncompute carries in reverse and toggle reg[i] AFTER uncomputing carries[i+1] (which used old reg[i]!)
    for i in range(k - 2, -1, -1):
        sim.remove_and(carries.pop(), carries[-1], reg[i])
        sim.cx(carries[-1], reg[i])
    if dec:
        for b in reg[:-1]:
            sim.x(b)

def _shift_u_right_by_cnt(sim, words_slice, cnt_bits, ctrl, rev=False):
    """Exact non-cyclic right shift by cnt (fwd) / left shift by cnt (rev) using ONLY (k - 2^b) word-CSWAPs!
    Proven exact whenever the trailing `cnt` words are 0 (fwd) or leading `cnt` words are 0 (rev),
    and strictly bijective (exact inverse) on all inputs. Saves ~6,924 T vs cyclic rotation at n=35!
    """
    k = len(words_slice)
    if k <= 1:
        return
    nb = (k - 1).bit_length()
    bits_order = range(nb - 1, -1, -1) if rev else range(nb)
    for b in bits_order:
        s = 1 << b
        if s >= k:
            continue
        with sim.and_bit(ctrl, cnt_bits[b]) as c:
            if not rev:
                for i in range(k - 1 - s, -1, -1):
                    sim.swap_word(words_slice[i], words_slice[i + s], c)
            else:
                for i in range(0, k - s):
                    sim.swap_word(words_slice[i], words_slice[i + s], c)

def _lz_finish_close_stay(sim, words_slice, cnt_bits, boundary, close_jump, stay_jump, rev=False):
    """Combined single-pass leading-zero scan + close_jump/stay_jump uncompute (fwd) or compute (rev)!
    Forward (rev=False):
      - Scans words_slice (length k) using 13-input multi_and_xor (12 T) / multi_and_erase (11 T)
        with block size B=12 (<=3 checkpoints, peak <= 35 ancillas -> Q <= 875!).
      - XORs (close_jump * lz) into cnt_bits (zeroing cnt_bits when close_jump==1).
      - While B_k == [all words zero] is STILL LIVE (NO second scan!):
          * uncomputes stay_jump == [cnt_bits != 0]
          * uncomputes close_jump == boundary & [cnt_bits == 0] & (~B_k)
      - Uncomputes checkpoints cleanly back to 0.
    Inverse (rev=True):
      - Exact reverse: computes B_k, allocates close_jump & stay_jump from (boundary, cnt_bits, ~B_k),
        XORs (close_jump * lz) into cnt_bits (restoring cnt_bits!), and uncomputes checkpoints!
    """
    k = len(words_slice)
    nb = len(cnt_bits)
    B = 12

    def _step_and_xor(cur_p, w, target):
        for i in w:
            sim.x(i)
        if cur_p is None:
            sim.multi_and_xor(w, target)
        else:
            sim.multi_and_xor([cur_p] + w, target)
        for i in w:
            sim.x(i)

    def _step_and_erase(cur_p, w, target):
        for i in w:
            sim.x(i)
        if cur_p is None:
            sim.multi_and_erase(w, target)
        else:
            sim.multi_and_erase([cur_p] + w, target)
        for i in w:
            sim.x(i)

    def _xor_cnt_if_trans(cur_p, nxt, idx, c_wire):
        if idx == 0:
            return
        tr = sim.alloc()
        sim.cx(cur_p, tr)
        sim.cx(nxt, tr)
        with sim.and_bit(c_wire, tr) as tc:
            for b in range(nb):
                if (idx >> b) & 1:
                    sim.cx(tc, cnt_bits[b])
        sim.cx(nxt, tr)
        sim.cx(cur_p, tr)
        sim.release(tr)

    # Forward sweep building checkpoints = [B_B, B_{2B}, ..., B_k]
    checkpoints = []
    prev_blk = None
    for start in range(0, k, B):
        end = min(start + B, k)
        loc = []
        cur_p = prev_blk
        for idx in range(start, end):
            nxt = sim.alloc()
            _step_and_xor(cur_p, words_slice[idx], nxt)
            if not rev:
                _xor_cnt_if_trans(cur_p, nxt, idx, close_jump)
            loc.append(nxt)
            cur_p = nxt
        checkpoints.append(loc[-1])
        # Keep loc[-1] as checkpoint; if this is the LAST block, we can keep loc live across the midpoint!
        if end < k:
            for r in range(len(loc) - 2, -1, -1):
                p_before = prev_blk if r == 0 else loc[r - 1]
                _step_and_erase(p_before, words_slice[start + r], loc[r])
            prev_blk = checkpoints[-1]
        else:
            last_loc = loc
            last_prev = prev_blk
            last_start = start

    # Midpoint: B_k == checkpoints[-1] == last_loc[-1] == [all words zero]!
    Bk = checkpoints[-1]
    cnt_z = sim.alloc()
    for b in cnt_bits:
        sim.x(b)
    sim.multi_and_xor(cnt_bits, cnt_z)
    for b in cnt_bits:
        sim.x(b)

    if not rev:
        # Uncompute stay_jump == ~cnt_z
        sim.cx(cnt_z, stay_jump)
        sim.x(stay_jump)
        sim.release(stay_jump)
        # Uncompute close_jump == boundary & cnt_z & (~Bk)
        sim.x(Bk)
        sim.multi_and_erase([boundary, cnt_z, Bk], close_jump)
        sim.x(Bk)
        res = (None, None)
    else:
        # Allocate close_jump == boundary & cnt_z & (~Bk) and stay_jump == ~cnt_z
        cj = sim.alloc()
        sim.x(Bk)
        sim.multi_and_xor([boundary, cnt_z, Bk], cj)
        sim.x(Bk)
        sj = sim.alloc()
        sim.cx(cnt_z, sj)
        sim.x(sj)
        close_jump, stay_jump = cj, sj
        res = (cj, sj)

    for b in cnt_bits:
        sim.x(b)
    sim.multi_and_erase(cnt_bits, cnt_z)
    for b in cnt_bits:
        sim.x(b)

    # Now unwind last_loc (in rev mode, also XOR close_jump * lz for the last block right here!)
    checkpoints.pop()
    for r in range(len(last_loc) - 1, -1, -1):
        idx = last_start + r
        p_before = last_prev if r == 0 else last_loc[r - 1]
        if rev:
            _xor_cnt_if_trans(p_before, last_loc[r], idx, close_jump)
        _step_and_erase(p_before, words_slice[idx], last_loc[r])

    # Unwind all earlier blocks in reverse!
    for start in reversed(range(0, last_start, B)):
        end = start + B
        target_chk = checkpoints.pop()
        p_blk = checkpoints[-1] if checkpoints else None
        loc = []
        cur_p = p_blk
        for idx in range(start, end - 1):
            nxt = sim.alloc()
            _step_and_xor(cur_p, words_slice[idx], nxt)
            loc.append(nxt)
            cur_p = nxt
        if rev:
            _xor_cnt_if_trans(cur_p, target_chk, end - 1, close_jump)
        _step_and_erase(cur_p, words_slice[end - 1], target_chk)
        for r in range(len(loc) - 1, -1, -1):
            idx = start + r
            p_before = p_blk if r == 0 else loc[r - 1]
            if rev:
                _xor_cnt_if_trans(p_before, loc[r], idx, close_jump)
            _step_and_erase(p_before, words_slice[idx], loc[r])

    return res

def apply_horner_merge_monic_bit(sim, U, V, rev=False):
    """Complete bit-level O(n^2) reversible Horner merge at Q <= 876!
    Forward (rev=False): CF (U[0..n-1], V[0..n-1]) -> (N_desc, D_desc).
    Inverse (rev=True):  (N_desc, D_desc) -> CF (U[0..n-1], V[0..n-1]).
    Exact gate-level reversal with HMR in BOTH directions, ZERO history, Q <= 876!
    """
    n = len(U)
    nb = max(1, (n - 1).bit_length())
    cnt = [sim.alloc()] if nb == 1 else sim.alloc(nb)

    if not rev:
        for j in range(n - 1, -1, -1):
            if j < n - 1:
                cnt_z = sim.alloc()
                for b in cnt:
                    sim.x(b)
                sim.multi_and_xor(cnt, cnt_z)
                for b in cnt:
                    sim.x(b)

                uj_nz = sim.is_nz_alloc(U[j])
                with sim.and_bit(cnt_z, uj_nz) as start_jump:
                    for k in range(j + 1, n):
                        sim.swap_word(U[k], V[k], start_jump)
                sim.is_nz_erase(U[j], uj_nz)

                sim.x(cnt_z)
                for k in range(j, n - 1):
                    sim.swap_word(U[k], U[k + 1], cnt_z)
                sim.x(cnt_z)

                for b in cnt:
                    sim.x(b)
                sim.multi_and_erase(cnt, cnt_z)
                for b in cnt:
                    sim.x(b)

                for i in range(1, n - j):
                    sim.mul_xor(V[j], U[j + i], V[j + i])

            active = sim.is_nz_alloc(U[j])
            if j == 0:
                boundary = sim.alloc()
                sim.x(boundary)
            else:
                boundary = sim.is_nz_alloc(U[j - 1])

            close_jump = sim.alloc()
            sim.ccx(active, boundary, close_jump)
            stay_jump = sim.alloc()
            sim.x(boundary)
            sim.ccx(active, boundary, stay_jump)
            sim.x(boundary)
            sim.cx(close_jump, active)
            sim.cx(stay_jump, active)
            sim.release(active)

            if j < n - 1:
                for k in range(j + 1, n):
                    sim.add_word(U[k], V[k - 1], close_jump)
                sim.scale_words(U[j], U[j + 1:], divide=False, ctrl=close_jump)

            _ctrl_inc(sim, cnt, stay_jump, dec=False)
            if j < n - 1:
                _shift_u_right_by_cnt(sim, U[j:], cnt, close_jump, rev=False)

            _lz_finish_close_stay(sim, U[j:], cnt, boundary, close_jump, stay_jump, rev=False)

            if j == 0:
                sim.x(boundary)
                sim.release(boundary)
            else:
                sim.is_nz_erase(U[j - 1], boundary)
    else:
        for j in range(n):
            if j == 0:
                boundary = sim.alloc()
                sim.x(boundary)
            else:
                boundary = sim.is_nz_alloc(U[j - 1])

            close_jump, stay_jump = _lz_finish_close_stay(sim, U[j:], cnt, boundary, None, None, rev=True)

            if j < n - 1:
                _shift_u_right_by_cnt(sim, U[j:], cnt, close_jump, rev=True)
            _ctrl_inc(sim, cnt, stay_jump, dec=True)

            if j < n - 1:
                sim.scale_words(U[j], U[j + 1:], divide=True, ctrl=close_jump)
                for k in range(j + 1, n):
                    sim.add_word(U[k], V[k - 1], close_jump)

            active = sim.alloc()
            sim.cx(close_jump, active)
            sim.cx(stay_jump, active)
            sim.x(boundary)
            sim.remove_and(stay_jump, active, boundary)
            sim.x(boundary)
            sim.remove_and(close_jump, active, boundary)
            if j == 0:
                sim.x(boundary)
                sim.release(boundary)
            else:
                sim.is_nz_erase(U[j - 1], boundary)
            sim.is_nz_erase(U[j], active)

            if j < n - 1:
                for i in range(n - j - 1, 0, -1):
                    sim.mul_xor(V[j], U[j + i], V[j + i])

                cnt_z = sim.alloc()
                for b in cnt:
                    sim.x(b)
                sim.multi_and_xor(cnt, cnt_z)
                for b in cnt:
                    sim.x(b)

                sim.x(cnt_z)
                for k in range(n - 2, j - 1, -1):
                    sim.swap_word(U[k], U[k + 1], cnt_z)
                sim.x(cnt_z)

                uj_nz = sim.is_nz_alloc(U[j])
                with sim.and_bit(cnt_z, uj_nz) as start_jump:
                    for k in range(n - 1, j, -1):
                        sim.swap_word(U[k], V[k], start_jump)
                sim.is_nz_erase(U[j], uj_nz)

                for b in cnt:
                    sim.x(b)
                sim.multi_and_erase(cnt, cnt_z)
                for b in cnt:
                    sim.x(b)

    sim.release(cnt)


# =============================================================================
# BIT-LEVEL CIRCUIT 3: O(n log n) D&C + HMR-Gated Series Inversion (Q <= 876)
# =============================================================================
@lru_cache(None)
def frob_inplace_ops(p):
    """Synthesize invertible in-place 12x12 GF(2) Frobenius x -> x^(2^p) as CX ops."""
    cols = [int(FROB_NP[p][1 << i]) for i in range(12)]
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(12)) for i in range(12)]
    seq = []
    def add(i, j):
        seq.append((i, j))
        rows[j] ^= rows[i]
    for i in range(12):
        if not ((rows[i] >> i) & 1):
            piv = next(j for j in range(i + 1, 12) if (rows[j] >> i) & 1)
            add(piv, i)
        for j in range(12):
            if i != j and ((rows[j] >> i) & 1):
                add(i, j)
    assert rows == [1 << i for i in range(12)]
    return tuple(reversed(seq))

@lru_cache(None)
def frob_cx_pairs(p):
    """Return (src_bit, dst_bit) pairs to XOR src^(2^p) into disjoint dst (0 T)."""
    pairs = []
    for i in range(12):
        v = int(FROB_NP[p][1 << i])
        for j in range(12):
            if (v >> j) & 1:
                pairs.append((i, j))
    return tuple(pairs)

@lru_cache(None)
def compiled_self_frob_plan(p):
    """Precompile 42-term a^(2^p) * a -> dest (same register, using boolean.py pivot reduction)."""
    def twist(form, k):
        if k == 0:
            return form
        return sum(1 << i for i in range(12) if (form & int(FROB_NP[k][1 << i])).bit_count() & 1)
    ops = []
    by_bit = [[] for _ in range(12)]
    for form, d in GF_TERMS:
        l = twist(form, p)
        r = form
        p0 = (l & -l).bit_length() - 1
        prep = [(h, p0) for h in _bits(l) if h != p0]
        if (r >> p0) & 1:
            r ^= l ^ (1 << p0)
        repeat = (r == (1 << p0))
        q0 = None
        if not repeat:
            q0 = next(h for h in _bits(r) if h != p0)
            prep.extend((h, q0) for h in _bits(r) if h != q0)
        w = _bits(d)
        ops.append((p0, q0, repeat, w[0], tuple(w[1:]), tuple(prep)))
        for bit in w:
            by_bit[bit].append((p0, q0, repeat, tuple(prep)))
    return tuple(ops), tuple(tuple(x) for x in by_bit)

def _mul_self_frob_xor(sim, a, dest, p):
    assert set(a).isdisjoint(dest)
    ops, _ = compiled_self_frob_plan(p)
    for p0, q0, repeat, d0, fd, prep in ops:
        for x, y in prep:
            sim.cx(a[x], a[y])
        for h in fd:
            sim.cx(dest[d0], dest[h])
        if repeat:
            sim.cx(a[p0], dest[d0])
        else:
            sim.ccx(a[p0], a[q0], dest[d0])
        for h in fd:
            sim.cx(dest[d0], dest[h])
        for x, y in reversed(prep):
            sim.cx(a[x], a[y])

@lru_cache(None)
def middle_product_plan(a_len, b_len, f_len):
    """Vandermonde eval-interp plan for middle product:
      H[t] ^= sum_{q=0}^{a_len-1} L[q] * F[a_len + t - q - 1]   (0 <= t < b_len, 0 <= idx < f_len)
    Uses P = a_len + b_len - 1 evaluation points (zero extra T vs schoolbook if P < active pairs).
    """
    P = a_len + b_len - 1
    out = []
    for a in range(P):
        poly = [1]
        den = 1
        for b in range(P):
            if a != b:
                poly = [mul(b, x) ^ y for x, y in zip(poly + [0], [0] + poly)]
                den = mul(den, a ^ b)
        iden = inv(den)
        d = [mul(x, iden) for x in poly]
        # Polynomial index k = (a_len - 1 - q) + t corresponds to F_idx = a_len + t - q - 1 = k!
        # So d[k] weights F[k] for 0 <= k < min(P, f_len)!
        f_w = tuple(d[k] for k in range(min(P, f_len)))
        if not any(f_w):
            continue
        l_w = tuple(power(a, a_len - 1 - q) for q in range(a_len))
        r_w = tuple(power(a, t) for t in range(b_len))
        assert r_w[0] == 1
        out.append((l_w, f_w, r_w))
    return tuple(out)

def _dc_self_conv_bit(sim, C, p):
    """Unconditional in-place c <- c * c^(2^p) on C[0..L-1] (representing c_1..c_L, c_0=1 implicit).
    Uses O(L log L) products via Vandermonde eval-interp + apply_low_bit, <= 24 ancillas, 0 HMR!
    """
    L = len(C)
    step = 1 << p
    if L < step:
        return
    sb_prods = sum((i - 1) // step for i in range(step, L + 1))
    if L <= 2 * step or sb_prods <= 4:
        for i in range(L, step - 1, -1):
            for j in range(1, i // step + 1):
                l = i - step * j
                if l == 0:
                    for sb, db in frob_cx_pairs(p):
                        sim.cx(C[j - 1][sb], C[i - 1][db])
                elif l == j:
                    _mul_self_frob_xor(sim, C[j - 1], C[i - 1], p)
                else:
                    sim.mul_xor(C[j - 1], C[l - 1], C[i - 1], frob_a=p, frob_b=0)
        return

    M = L // 2
    f_len = L // step
    F_words = [C[j - 1] for j in range(1, f_len + 1)]
    fops = frob_inplace_ops(p)
    # Apply Frobenius 2^p in place to F_words (all strictly in C[0..M-1], disjoint from H_r in C[M..L-1]!)
    # Wait: L_r overlaps with F_words! So do NOT mutate F_words in place before L_r reads it;
    # instead apply Frobenius 2^p inside tmp2 during cross-product, and in-place during high-triangular!

    for r in range(step):
        H_r = [C[i - 1] for i in range(M + 1, L + 1) if i % step == r]
        if not H_r:
            continue
        b_len = len(H_r)
        # 1) High self-triangular: H_r[t] ^= sum_{j=1}^t F[j-1]^(2^p) * H_r[t - j]
        if b_len >= 2:
            f_sub = F_words[:b_len - 1]
            for fw in f_sub:
                for sb, db in fops:
                    sim.cx(fw[sb], fw[db])
            apply_low_bit(sim, H_r, f_sub, rev=True)
            for fw in f_sub:
                for sb, db in reversed(fops):
                    sim.cx(fw[sb], fw[db])

        # 2) Constant term l == 0 (only when r == 0): H_r[t] ^= C[(i//step) - 1]^(2^p)
        if r == 0:
            for i in range(M + 1, L + 1):
                if i % step == 0:
                    j = i // step
                    for sb, db in frob_cx_pairs(p):
                        sim.cx(C[j - 1][sb], C[i - 1][db])

        # 3) Low x F^(2^p) -> High cross-product (disjoint targets H_r, inputs L_r & F_words inside C[0..M-1]!)
        L_r = [C[u - 1] for u in range(1, M + 1) if u % step == r]
        a_len = len(L_r)
        if a_len == 0:
            continue
        # Count active schoolbook pairs vs eval-interp points
        active_sb = sum(1 for t in range(b_len) for q in range(a_len) if 0 <= a_len + t - q - 1 < f_len)
        plan = middle_product_plan(a_len, b_len, f_len)
        if active_sb <= len(plan):
            for t in range(b_len):
                for q in range(a_len):
                    fj = a_len + t - q - 1
                    if 0 <= fj < f_len:
                        if F_words[fj] == L_r[q]:
                            _mul_self_frob_xor(sim, F_words[fj], H_r[t], p)
                        else:
                            sim.mul_xor(F_words[fj], L_r[q], H_r[t], frob_a=p, frob_b=0)
        else:
            tmp1 = sim.alloc(12)
            tmp2 = sim.alloc(12)
            rpiv = H_r[0]
            for l_w, f_w, r_w in plan:
                # tmp1 = sum_q l_w[q] * L_r[q] (0 T)
                for q, c in enumerate(l_w):
                    if c:
                        w = L_r[q]
                        for sb, db in const_mul_cx_pairs(c):
                            sim.cx(w[sb], tmp1[db])
                # tmp2 = sum_k f_w[k] * F_words[k]^(2^p) (0 T)
                for k, c in enumerate(f_w):
                    if c:
                        w = F_words[k]
                        # c * x^(2^p) is a single 12x12 GF(2) linear map!
                        for sb in range(12):
                            v = mul(c, int(FROB_NP[p][1 << sb]))
                            for db in range(12):
                                if (v >> db) & 1:
                                    sim.cx(w[sb], tmp2[db])
                # Fan-out conjugate H_r[1..] from rpiv = H_r[0]
                for t in range(1, b_len):
                    c = r_w[t]
                    if c:
                        w = H_r[t]
                        for sb, db in const_mul_cx_pairs(c):
                            sim.cx(rpiv[sb], w[db])
                # Single 42-CCX multiply!
                sim.mul_xor(tmp1, tmp2, rpiv)
                # Undo fan-out, tmp2, tmp1
                for t in range(b_len - 1, 0, -1):
                    c = r_w[t]
                    if c:
                        w = H_r[t]
                        for sb, db in const_mul_cx_pairs(c):
                            sim.cx(rpiv[sb], w[db])
                for k in range(len(f_w) - 1, -1, -1):
                    c = f_w[k]
                    if c:
                        w = F_words[k]
                        for sb in range(12):
                            v = mul(c, int(FROB_NP[p][1 << sb]))
                            for db in range(12):
                                if (v >> db) & 1:
                                    sim.cx(w[sb], tmp2[db])
                for q in range(len(l_w) - 1, -1, -1):
                    c = l_w[q]
                    if c:
                        w = L_r[q]
                        for sb, db in const_mul_cx_pairs(c):
                            sim.cx(w[sb], tmp1[db])
            sim.release(tmp2)
            sim.release(tmp1)

    # 4) Recurse on low half C[:M]
    _dc_self_conv_bit(sim, C[:M], p)

def _ge_const_xor(sim, reg, j, target):
    """XOR [reg >= j] into target (reg is little-endian k-bit integer, 1 <= j < 2^k)."""
    k = len(reg)
    lim = 1 << k
    cur = j
    while cur < lim:
        tz = (cur & -cur).bit_length() - 1
        # Match top (k - tz) bits of reg equal to (cur >> tz)
        top = reg[tz:]
        val = cur >> tz
        for idx, b in enumerate(top):
            if not ((val >> idx) & 1):
                sim.x(b)
        sim.multi_and_xor(top, target)
        for idx, b in enumerate(top):
            if not ((val >> idx) & 1):
                sim.x(b)
        cur += 1 << tz

def apply_dc_series_inv_bit(sim, C, min_P, reg_L):
    """Bit-level verified O(n log n) + HMR-gated series inversion involution:
      1 + sum_{i=1}^L c_i z^i  <->  (1 + sum_{i=1}^L c_i z^i)^(-1) mod z^(L+1),
    leaving C[L..max_P-1] identically 0!
    Requires min_P <= L <= len(C) (or C all 0 when L=0). Peak ancillas <= 24 (Q <= 876)!
    Self-inverse (involution) in characteristic 2!
    """
    max_P = len(C)
    for p in (1, 2, 4):
        step = 1 << p
        if step > max_P:
            break
        _, self_pay = compiled_self_frob_plan(p)
        # 1) High region [max_P .. min_P + 1]: gated by [reg_L >= i], HMR-erased z (0 T uncompute!)
        for i in range(max_P, max(min_P, step - 1), -1):
            z = sim.alloc(12)
            for j in range(1, i // step + 1):
                l = i - step * j
                if l == 0:
                    for sb, db in frob_cx_pairs(p):
                        sim.cx(C[j - 1][sb], z[db])
                elif l == j:
                    _mul_self_frob_xor(sim, C[j - 1], z, p)
                else:
                    sim.mul_xor(C[j - 1], C[l - 1], z, frob_a=p, frob_b=0)
            act = sim.alloc()
            _ge_const_xor(sim, reg_L, i, act)
            sim.add_word(z, C[i - 1], ctrl=act)
            _ge_const_xor(sim, reg_L, i, act)
            sim.release(act)
            # HMR-erase z at 0 CCX! Every term is degree <= 2 in unmodified C[0..i-2]!
            by_bit_ind = compiled_mul_pay_plan(p, 0)
            frob_pairs = frob_cx_pairs(p)
            frob_by_db = [[] for _ in range(12)]
            for sb, db in frob_pairs:
                frob_by_db[db].append(sb)
            for bit in range(12):
                sim.measure(z[bit])
                for j in range(1, i // step + 1):
                    l = i - step * j
                    a = C[j - 1]
                    if l == 0:
                        for sb in frob_by_db[bit]:
                            sim.pay(a[sb])
                    elif l == j:
                        for p0, q0, repeat, prep in self_pay[bit]:
                            for x, y in prep:
                                sim.cx(a[x], a[y])
                            sim.pay(a[p0], None if repeat else a[q0])
                            for x, y in reversed(prep):
                                sim.cx(a[x], a[y])
                    else:
                        b = C[l - 1]
                        for p0, q0, pa, pb in by_bit_ind[bit]:
                            for h in pa:
                                sim.cx(a[h], a[p0])
                            for h in pb:
                                sim.cx(b[h], b[q0])
                            sim.pay(a[p0], b[q0])
                            for h in reversed(pb):
                                sim.cx(b[h], b[q0])
                            for h in reversed(pa):
                                sim.cx(a[h], a[p0])
                sim.finish_measure()
        # 2) Low region [1 .. min_P]: UNCONDITIONAL O(n log n) D&C (0 gating, 0 HMR!)
        if min_P >= step:
            _dc_self_conv_bit(sim, C[:min_P], p)


# =============================================================================
# BIT-LEVEL CIRCUIT 4: Projective Unit-Off-Diagonal Horner Merge (0 E-scaling!)
# =============================================================================
def apply_horner_merge_proj_bit(sim, U, V, lead_D, rev=False):
    """Bit-level verified Projective Unit-Off-Diagonal Horner Merge!
    Data wires: U[0..n-1] (420b), V[0..n-1] (420b), lead_D (12b, starts at |1>, ends at beta_s).
    Forward (rev=False):
      Input:  CF_proj where jump j has U = (0..0, c_j), V = (q_tilde_1..q_tilde_h), lead_D = 1.
      Output: (beta_s * N_desc, beta_s * D_desc_nonlead, beta_s) — ZERO E-scaling!
    Inverse (rev=True): exact bit-level inverse restoring CF_proj and lead_D = 1!
    Peak Q = 885 (852 data + 33 clean aux), 0 HMR errors!
    """
    n = len(U)
    nb = max(1, (n - 1).bit_length())
    cnt = [sim.alloc()] if nb == 1 else sim.alloc(nb)

    if not rev:
        for j in range(n - 1, -1, -1):
            if j < n - 1:
                cnt_z = sim.alloc()
                for b in cnt:
                    sim.x(b)
                sim.multi_and_xor(cnt, cnt_z)
                for b in cnt:
                    sim.x(b)

                uj_nz = sim.is_nz_alloc(U[j])
                with sim.and_bit(cnt_z, uj_nz) as start_jump:
                    for k in range(j + 1, n):
                        sim.swap_word(U[k], V[k], start_jump)
                sim.is_nz_erase(U[j], uj_nz)

                sim.x(cnt_z)
                for k in range(j, n - 1):
                    sim.swap_word(U[k], U[k + 1], cnt_z)
                sim.x(cnt_z)

                for b in cnt:
                    sim.x(b)
                sim.multi_and_erase(cnt, cnt_z)
                for b in cnt:
                    sim.x(b)

                # O(n) Horner multiply: V[j+i] ^= V[j] * U[j+i]
                for i in range(1, n - j):
                    sim.mul_xor(V[j], U[j + i], V[j + i])

            # Scale ONLY the single word V[j] by lead_D (unconditional: lead_D is ALWAYS nonzero, starts at 1!)
            sim.scale_words(lead_D, [V[j]], divide=False, ctrl=None)

            active = sim.is_nz_alloc(U[j])
            if j == 0:
                boundary = sim.alloc()
                sim.x(boundary)
            else:
                boundary = sim.is_nz_alloc(U[j - 1])

            close_jump = sim.alloc()
            sim.ccx(active, boundary, close_jump)
            stay_jump = sim.alloc()
            sim.x(boundary)
            sim.ccx(active, boundary, stay_jump)
            sim.x(boundary)
            sim.cx(close_jump, active)
            sim.cx(stay_jump, active)
            sim.release(active)

            # At close_jump:
            # 1) Add c_j * X^h * E_tilde_nonlead into V[j..n-2]: V[k-1] ^= (close_jump * U[j]) * U[k]
            if j < n - 1:
                cj_masked = sim.alloc(12)
                sim.add_word(U[j], cj_masked, close_jump)
                for k in range(j + 1, n):
                    sim.mul_xor(cj_masked, U[k], V[k - 1])
                sim.add_word(U[j], cj_masked, close_jump)
                sim.release(cj_masked)

            # 2) Update (U[j]=c_j, lead_D=lam) -> (U[j]=lam, lead_D=c_j * lam) controlled on close_jump!
            #    Reversible in 1 single controlled word-scale + 1 word-CSWAP!
            #    Step a: swap U[j] <-> lead_D controlled on close_jump  => U[j]=lam, lead_D=c_j
            #    Step b: scale lead_D by U[j] controlled on close_jump  => lead_D = c_j * lam, U[j] = lam!
            sim.swap_word(U[j], lead_D, close_jump)
            sim.scale_words(U[j], [lead_D], divide=False, ctrl=close_jump)

            # 3) Increment cnt if stay_jump, rotate U[j..n-1] right by cnt if close_jump, finish!
            _ctrl_inc(sim, cnt, stay_jump, dec=False)
            if j < n - 1:
                _shift_u_right_by_cnt(sim, U[j:], cnt, close_jump, rev=False)
            _lz_finish_close_stay(sim, U[j:], cnt, boundary, close_jump, stay_jump, rev=False)

            if j == 0:
                sim.x(boundary)
                sim.release(boundary)
            else:
                sim.is_nz_erase(U[j - 1], boundary)
    else:
        for j in range(n):
            if j == 0:
                boundary = sim.alloc()
                sim.x(boundary)
            else:
                boundary = sim.is_nz_alloc(U[j - 1])

            close_jump, stay_jump = _lz_finish_close_stay(sim, U[j:], cnt, boundary, None, None, rev=True)
            if j < n - 1:
                _shift_u_right_by_cnt(sim, U[j:], cnt, close_jump, rev=True)
            _ctrl_inc(sim, cnt, stay_jump, dec=True)

            # Undo (U[j]=lam, lead_D=c_j*lam) -> (U[j]=c_j, lead_D=lam)
            sim.scale_words(U[j], [lead_D], divide=True, ctrl=close_jump)
            sim.swap_word(U[j], lead_D, close_jump)

            if j < n - 1:
                cj_masked = sim.alloc(12)
                sim.add_word(U[j], cj_masked, close_jump)
                for k in range(n - 1, j, -1):
                    sim.mul_xor(cj_masked, U[k], V[k - 1])
                sim.add_word(U[j], cj_masked, close_jump)
                sim.release(cj_masked)

            active = sim.alloc()
            sim.cx(close_jump, active)
            sim.cx(stay_jump, active)
            sim.x(boundary)
            sim.remove_and(stay_jump, active, boundary)
            sim.x(boundary)
            sim.remove_and(close_jump, active, boundary)
            if j == 0:
                sim.x(boundary)
                sim.release(boundary)
            else:
                sim.is_nz_erase(U[j - 1], boundary)
            sim.is_nz_erase(U[j], active)

            sim.scale_words(lead_D, [V[j]], divide=True, ctrl=None)

            if j < n - 1:
                for i in range(n - j - 1, 0, -1):
                    sim.mul_xor(V[j], U[j + i], V[j + i])

                cnt_z = sim.alloc()
                for b in cnt:
                    sim.x(b)
                sim.multi_and_xor(cnt, cnt_z)
                for b in cnt:
                    sim.x(b)

                sim.x(cnt_z)
                for k in range(n - 2, j - 1, -1):
                    sim.swap_word(U[k], U[k + 1], cnt_z)
                sim.x(cnt_z)

                uj_nz = sim.is_nz_alloc(U[j])
                with sim.and_bit(cnt_z, uj_nz) as start_jump:
                    for k in range(n - 1, j, -1):
                        sim.swap_word(U[k], V[k], start_jump)
                sim.is_nz_erase(U[j], uj_nz)

                for b in cnt:
                    sim.x(b)
                sim.multi_and_erase(cnt, cnt_z)
                for b in cnt:
                    sim.x(b)

    sim.release(cnt)
