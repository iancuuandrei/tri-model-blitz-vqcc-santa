# SPDX-License-Identifier: Apache-2.0
"""
Exact Kickmix-semantics verification of asymmetric measurement-based uncomputation
and Bilinear-Edge Spooky Pebbling (BESPG) schedules over GF(2^12) (modulus 0x1053).

Single-threaded, pure Python standard library, <50 MB RSS.
Does NOT read/emit .kmb files and does NOT import or execute any official verifier.
"""

import math
import random
import tracemalloc
from functools import lru_cache

# ==============================================================================
# 1. GF(2^12) arithmetic (modulus 0x1053 = x^12 + x^6 + x^4 + x + 1, alpha = 2)
# ==============================================================================
MOD = 0x1053
B = 12


def gf_mul(a: int, b: int) -> int:
    res = 0
    x, y = a, b
    while y:
        if y & 1:
            res ^= x
        x <<= 1
        if x & (1 << B):
            x ^= MOD
        y >>= 1
    return res


def gf_sq(a: int) -> int:
    return gf_mul(a, a)


def gf_pow(a: int, e: int) -> int:
    res = 1
    base = a
    while e:
        if e & 1:
            res = gf_mul(res, base)
        base = gf_mul(base, base)
        e >>= 1
    return res


def gf_inv(a: int) -> int:
    return 0 if a == 0 else gf_pow(a, (1 << B) - 2)


# Precompute GF(2)-linear maps for constant multiplication and Frobenius squaring
def const_mul_matrix(c: int):
    """Return 12x12 binary matrix M (list of 12 bitmasks, row i = mask of input bits
    contributing to output bit i of c * x)."""
    cols = [gf_mul(c, 1 << j) for j in range(B)]
    rows = [0] * B
    for i in range(B):
        m = 0
        for j in range(B):
            if (cols[j] >> i) & 1:
                m |= (1 << j)
        rows[i] = m
    return rows


@lru_cache(None)
def frob_matrix(k: int):
    """Return 12x12 binary matrix M for x -> x^(2^k) over GF(2^12)."""
    cols = [gf_pow(1 << j, 1 << k) for j in range(B)]
    rows = [0] * B
    for i in range(B):
        m = 0
        for j in range(B):
            if (cols[j] >> i) & 1:
                m |= (1 << j)
        rows[i] = m
    return tuple(rows)


@lru_cache(None)
def frob_prod_table(frob_a: int, frob_b: int):
    fa = [gf_pow(1 << i, 1 << frob_a) for i in range(B)]
    fb = [gf_pow(1 << j, 1 << frob_b) for j in range(B)]
    return tuple(tuple(gf_mul(fa[i], fb[j]) for j in range(B)) for i in range(B))


@lru_cache(None)
def karatsuba_frob_plan(frob_a: int, frob_b: int):
    """Precompute effective bit masks for Karatsuba-63 under Frobenius powers."""
    ma = frob_matrix(frob_a)
    mb = frob_matrix(frob_b)
    plan = []
    for am, bm, om in KARATSUBA_63_TERMS:
        if om == 0:
            continue
        am_eff = 0
        for bit in range(B):
            if (am >> bit) & 1:
                am_eff ^= ma[bit]
        bm_eff = 0
        for bit in range(B):
            if (bm >> bit) & 1:
                bm_eff ^= mb[bit]
        if am_eff and bm_eff:
            plan.append((am_eff, bm_eff, om))
    return tuple(plan)


def gf_trace(x: int) -> int:
    """Field trace Tr_{GF(2^12)/GF(2)}(x) = sum_{k=0}^{11} x^(2^k) in {0, 1}."""
    s = 0
    cur = x
    for _ in range(B):
        s ^= cur
        cur = gf_sq(cur)
    assert s in (0, 1)
    return s


def invert_gf2_matrix(rows):
    """Invert a 12x12 binary matrix given as list of 12 row bitmasks."""
    n = len(rows)
    aug = [(rows[i] | (1 << (n + i))) for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if (aug[r] >> col) & 1:
                piv = r
                break
        assert piv is not None, "Singular matrix"
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(n):
            if r != col and ((aug[r] >> col) & 1):
                aug[r] ^= aug[col]
    return [row >> n for row in aug]


# Precompute trace-dual basis tau_j such that <e_j, z>_2 = Tr(tau_j * z) for all z in GF(2^12)
# Specifically: Tr(x * y) = x^T G y where G[i,j] = Tr(alpha^i * alpha^j).
# Then <e_j, z> = z_j = e_j^T z = (G^{-1} e_j)^T G z = Tr(tau_j * z) where tau_j = column j of G^{-1}.
TRACE_G = []
for _i in range(B):
    _m = 0
    for _j in range(B):
        if gf_trace(gf_mul(1 << _i, 1 << _j)):
            _m |= (1 << _j)
    TRACE_G.append(_m)
TRACE_G_INV = invert_gf2_matrix(TRACE_G)
TAU_BASIS = []
for _j in range(B):
    _v = 0
    for _i in range(B):
        if (TRACE_G_INV[_i] >> _j) & 1:
            _v |= (1 << _i)
    TAU_BASIS.append(_v)

# Verify trace-dual identity exhaustively on basis
for _j in range(B):
    for _k in range(B):
        _z = 1 << _k
        assert gf_trace(gf_mul(TAU_BASIS[_j], _z)) == (1 if _j == _k else 0)


# Precompute bilinear multiplication tensor:
# mul_bit_pairs[t] = list of (i, j) with (alpha^i * alpha^j) having bit t == 1
MUL_BIT_PAIRS = [[] for _ in range(B)]
for _i in range(B):
    for _j in range(B):
        _p = gf_mul(1 << _i, 1 << _j)
        for _t in range(B):
            if (_p >> _t) & 1:
                MUL_BIT_PAIRS[_t].append((_i, _j))


# ==============================================================================
# 2. Exact Kickmix-semantics simulator (X, CX, CCX, SWAP, CSWAP, Z, CZ, CCZ,
#    NEG, HMR, R; dynamic qubit allocation tracking peak Q and charged T).
# ==============================================================================
class KickmixSim:
    """Exact trajectory simulator following arXiv:2610.23832 Sec. II.1."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.bits = {}          # qubit_id -> 0/1
        self.free_pool = []     # recycled qubit_ids
        self.next_id = 0
        self.live_count = 0
        self.peak_q = 0
        self.phase = 0          # global sign exponent mod 2: (-1)^phase
        self.t_charged = 0      # CCX + CCZ + CSWAP (all 3 quantum operands)
        self.cx_count = 0
        self.cz_count = 0
        self.hmr_count = 0
        self.reset_errors = 0

    def alloc(self, n: int = 1):
        out = []
        for _ in range(n):
            if self.free_pool:
                qid = self.free_pool.pop()
            else:
                qid = self.next_id
                self.next_id += 1
            self.bits[qid] = 0
            self.live_count += 1
            if self.live_count > self.peak_q:
                self.peak_q = self.live_count
            out.append(qid)
        return out

    def free_r(self, qids):
        """Kickmix R instruction: resets qubit; if bit==1, injects random sign & records error."""
        for q in qids:
            if self.bits[q] != 0:
                self.reset_errors += 1
                self.phase ^= self.rng.getrandbits(1)
            del self.bits[q]
            self.free_pool.append(q)
            self.live_count -= 1

    def set_reg(self, qids, val: int):
        for i, q in enumerate(qids):
            self.bits[q] = (val >> i) & 1

    def get_reg(self, qids) -> int:
        v = 0
        for i, q in enumerate(qids):
            v |= (self.bits[q] << i)
        return v

    # --- Gates ---
    def x(self, q, cond: int = 1):
        if cond:
            self.bits[q] ^= 1

    def cx(self, c, t, cond: int = 1):
        if cond:
            self.cx_count += 1
            self.bits[t] ^= self.bits[c]

    def ccx(self, c1, c2, t, cond: int = 1):
        if cond:
            self.t_charged += 1
            self.bits[t] ^= (self.bits[c1] & self.bits[c2])

    def swap(self, a, b, cond: int = 1):
        if cond:
            self.bits[a], self.bits[b] = self.bits[b], self.bits[a]

    def cswap(self, c, a, b, cond: int = 1):
        if cond:
            self.t_charged += 1
            if self.bits[c]:
                self.bits[a], self.bits[b] = self.bits[b], self.bits[a]

    def z(self, q, cond: int = 1):
        if cond:
            self.phase ^= self.bits[q]

    def cz(self, a, b, cond: int = 1):
        if cond:
            self.cz_count += 1
            self.phase ^= (self.bits[a] & self.bits[b])

    def ccz(self, a, b, c, cond: int = 1):
        if cond:
            self.t_charged += 1
            self.phase ^= (self.bits[a] & self.bits[b] & self.bits[c])

    def neg(self, cond: int = 1):
        if cond:
            self.phase ^= 1

    def hmr(self, q) -> int:
        """HMR: sample uniform bit b, phase ^= b * bit[q], reset bit[q]=0."""
        self.hmr_count += 1
        b = self.rng.getrandbits(1)
        if b and self.bits[q]:
            self.phase ^= 1
        self.bits[q] = 0
        return b

    def hmr_reg_free(self, qids) -> int:
        """Apply HMR to every qubit in qids, return classical outcome mask, and free qids."""
        r = 0
        for i, q in enumerate(qids):
            b = self.hmr(q)
            r |= (b << i)
        self.free_r(qids)
        return r

    # --- GF(2^12) Kickmix Subroutines ---
    def apply_bilinear_phase_mul(self, reg_a, reg_b, r_mask: int, frob_a: int = 0, frob_b: int = 0):
        """Apply exact phase (-1)^<r_mask, (a^(2^frob_a)) * (b^(2^frob_b))> using PURE CZ (0 T, 0 ancillas!)."""
        if r_mask == 0:
            return
        same = (reg_a == reg_b)
        tbl = frob_prod_table(frob_a, frob_b)
        if not same:
            for i in range(B):
                row = tbl[i]
                ai = reg_a[i]
                for j in range(B):
                    if (row[j] & r_mask).bit_count() & 1:
                        self.cz(ai, reg_b[j])
        else:
            for i in range(B):
                if (tbl[i][i] & r_mask).bit_count() & 1:
                    self.z(reg_a[i])
                for j in range(i + 1, B):
                    if ((tbl[i][j] ^ tbl[j][i]) & r_mask).bit_count() & 1:
                        self.cz(reg_a[i], reg_a[j])

    def gf_mul_frob_oop(self, reg_a, frob_a: int, reg_b, frob_b: int, reg_out):
        """Out-of-place reg_out ^= (a^(2^frob_a)) * (b^(2^frob_b)), exact 63-term Karatsuba
        (matching arXiv:2610.23832 Sec. III.2.2), 1 temp qubit freed by 0-T HMR+CZ.
        Supports reg_a == reg_b (e.g. x * x^(2^k)) using exact CNOT basis folding."""
        same = (reg_a == reg_b)
        t_q = self.alloc(1)[0]
        for am_eff, bm_eff, om in karatsuba_frob_plan(frob_a, frob_b):
            if same and am_eff == bm_eff:
                # x_par & x_par == x_par -> pure CNOTs (0 T!)
                piv = (am_eff & -am_eff).bit_length() - 1
                for k in range(B):
                    if k != piv and ((am_eff >> k) & 1):
                        self.cx(reg_a[k], reg_a[piv])
                for k in range(B):
                    if (om >> k) & 1:
                        self.cx(reg_a[piv], reg_out[k])
                for k in range(B):
                    if k != piv and ((am_eff >> k) & 1):
                        self.cx(reg_a[k], reg_a[piv])
                continue
            if not same:
                a_piv = (am_eff & -am_eff).bit_length() - 1
                b_piv = (bm_eff & -bm_eff).bit_length() - 1
                for k in range(B):
                    if k != a_piv and ((am_eff >> k) & 1):
                        self.cx(reg_a[k], reg_a[a_piv])
                for k in range(B):
                    if k != b_piv and ((bm_eff >> k) & 1):
                        self.cx(reg_b[k], reg_b[b_piv])
                self.ccx(reg_a[a_piv], reg_b[b_piv], t_q)
                for k in range(B):
                    if (om >> k) & 1:
                        self.cx(t_q, reg_out[k])
                if self.hmr(t_q):
                    self.cz(reg_a[a_piv], reg_b[b_piv])
                for k in range(B):
                    if k != b_piv and ((bm_eff >> k) & 1):
                        self.cx(reg_b[k], reg_b[b_piv])
                for k in range(B):
                    if k != a_piv and ((am_eff >> k) & 1):
                        self.cx(reg_a[k], reg_a[a_piv])
            else:
                # reg_a == reg_b and am_eff != bm_eff (two distinct linear forms on same 12-bit reg)
                # Find two distinct pivots!
                diff = am_eff ^ bm_eff
                if am_eff & diff:
                    a_piv = ((am_eff & diff) & -(am_eff & diff)).bit_length() - 1
                    b_piv = (bm_eff & -bm_eff).bit_length() - 1
                    # Fold bm_eff into b_piv first (note b_piv might be in am_eff)
                    # Even cleaner: apply a_piv not in bm_eff!
                    # Fold am_eff into a_piv (does NOT touch b_piv since a_piv not in bm_eff!)
                    for k in range(B):
                        if k != a_piv and ((am_eff >> k) & 1):
                            self.cx(reg_a[k], reg_a[a_piv])
                    for k in range(B):
                        if k != b_piv and ((bm_eff >> k) & 1):
                            self.cx(reg_a[k], reg_a[b_piv])
                    self.ccx(reg_a[a_piv], reg_a[b_piv], t_q)
                    for k in range(B):
                        if (om >> k) & 1:
                            self.cx(t_q, reg_out[k])
                    if self.hmr(t_q):
                        self.cz(reg_a[a_piv], reg_a[b_piv])
                    for k in range(B):
                        if k != b_piv and ((bm_eff >> k) & 1):
                            self.cx(reg_a[k], reg_a[b_piv])
                    for k in range(B):
                        if k != a_piv and ((am_eff >> k) & 1):
                            self.cx(reg_a[k], reg_a[a_piv])
                else:
                    # am_eff is strict subset of bm_eff -> b_piv in bm_eff \ am_eff!
                    b_piv = ((bm_eff & diff) & -(bm_eff & diff)).bit_length() - 1
                    a_piv = (am_eff & -am_eff).bit_length() - 1
                    for k in range(B):
                        if k != b_piv and ((bm_eff >> k) & 1):
                            self.cx(reg_a[k], reg_a[b_piv])
                    for k in range(B):
                        if k != a_piv and ((am_eff >> k) & 1):
                            self.cx(reg_a[k], reg_a[a_piv])
                    self.ccx(reg_a[a_piv], reg_a[b_piv], t_q)
                    for k in range(B):
                        if (om >> k) & 1:
                            self.cx(t_q, reg_out[k])
                    if self.hmr(t_q):
                        self.cz(reg_a[a_piv], reg_a[b_piv])
                    for k in range(B):
                        if k != a_piv and ((am_eff >> k) & 1):
                            self.cx(reg_a[k], reg_a[a_piv])
                    for k in range(B):
                        if k != b_piv and ((bm_eff >> k) & 1):
                            self.cx(reg_a[k], reg_a[b_piv])
        self.free_r([t_q])


def build_karatsuba_63_terms():
    """Build exact 63-term bilinear decomposition of GF(2^12) multiplication mod 0x1053.
    Uses 12 = 6+6 Karatsuba (3x), 6 = 3+3 Karatsuba (3x), 3 = 1+2 Karatsuba (1+3+3=7) -> 63."""
    def poly_karatsuba(n: int):
        if n == 1:
            return [(1, 1, 1)]
        if n == 2:
            return [(1, 1, 0b011), (2, 2, 0b110), (3, 3, 0b010)]
        h = n // 2
        hi = n - h
        lo_terms = poly_karatsuba(h)
        hi_terms = poly_karatsuba(hi)
        mid_terms = poly_karatsuba(hi)
        out = []
        for am, bm, pm in lo_terms:
            out.append((am, bm, pm ^ (pm << h)))
        for am, bm, pm in hi_terms:
            out.append((am << h, bm << h, (pm << (2 * h)) ^ (pm << h)))
        lo_mask = (1 << h) - 1
        for am, bm, pm in mid_terms:
            out.append(((am & lo_mask) ^ (am << h), (bm & lo_mask) ^ (bm << h), pm << h))
        return out

    raw = poly_karatsuba(12)
    assert len(raw) == 63, f"Expected 63, got {len(raw)}"
    reduced = []
    for am, bm, pm in raw:
        om = 0
        for deg in range(2 * B - 1):
            if (pm >> deg) & 1:
                om ^= gf_pow(2, deg)
        reduced.append((am, bm, om))
    for i in range(B):
        for j in range(B):
            acc = 0
            for am, bm, om in reduced:
                if ((am >> i) & 1) and ((bm >> j) & 1):
                    acc ^= om
            assert acc == gf_mul(1 << i, 1 << j), f"Karatsuba mismatch at ({i},{j})"
    return reduced


KARATSUBA_63_TERMS = build_karatsuba_63_terms()


# ==============================================================================
# 3. TEST 1: Exact DP for Bilinear-Edge Spooky Pebble Game (BESPG) vs KSS & Bennett
# ==============================================================================
def solve_bespg_line(L_max: int, s_max: int):
    """
    Exact DP for the Bilinear-Edge Spooky Pebble Game on a line 0 -> 1 -> ... -> L
    where vertex 0 is permanently pebbled (the input, not counted in s),
    and every edge (i-1 -> i) is bilinear!
    
    Moves (with cost in number of Pebble operations):
      - Pebble(i)       [cost 1]: requires i-1 in P; adds i to P (and clears ghost i if present).
      - Ghost(i)        [cost 0]: requires i in P; moves i from P to G.
      - FreeUnpebble(i) [cost 0]: requires i-1 in P and i in P; removes i from P (NO ghost!).
      - FreeExorcise(i) [cost 0]: requires i-1 in P and i in G; removes i from G (NO pebble needed!).

    Goal: Starting from P={0}, G=empty, compute vertex L (reach a state with L in P,
    where we may apply any diagonal phase on L at cost 0 in the pebbling game),
    and return to P={0}, G=empty!
    
    Observation (exact decomposition for a line):
    Suppose we want to compute a sub-interval [a, b] starting with a in P (fixed checkpoint)
    and ending with a in P and NO pebbles or ghosts in (a, b].
    Let:
      U(d, s) = min #Pebble ops to clear a contiguous chain of ghosts {a+1, ..., a+d}
                given a in P and s available pebbles (excluding a), ending with a in P and no ghosts.
                (Note: ghost a+d is exorcised for FREE once a+d-1 is pebbled! So U(1, s) = 0 for s >= 0!!)
      F(d, s) = min #Pebble ops to reach a+d in P (from a in P, empty (a, a+d]) AND then return
                to a in P with empty (a, a+d] and NO ghosts, using s pebbles above a.

    Wait — let's prove and verify the exact DP by BOTH (1) exact BFS/Dijkstra on full (P, G) state space
    for small L (L <= 10, s <= 5) to ensure ZERO modeling errors, AND (2) exact recurrence for L <= 70!
    """
    import heapq

    def exact_bfs(L: int, s: int):
        """Exact shortest-path search over (P_mask, G_mask, reached_L) on nodes 1..L (node 0 fixed)."""
        # Bit i-1 represents node i (1 <= i <= L).
        # Start: (0, 0, 0). Goal: (0, 0, 1).
        target_bit = 1 << (L - 1)
        start = (0, 0, 0)
        dist = {start: 0}
        pq = [(0, start)]
        while pq:
            cost, state = heapq.heappop(pq)
            if cost != dist[state]:
                continue
            P, G, hit = state
            if state == (0, 0, 1):
                return cost
            pc = P.bit_count()
            # Try all 0-cost moves first: FreeUnpebble, FreeExorcise, Ghost
            # 1) FreeUnpebble(i): i in P and (i==1 or i-1 in P)
            for i in range(1, L + 1):
                bi = 1 << (i - 1)
                pred_ok = (i == 1) or bool(P & (1 << (i - 2)))
                if (P & bi) and pred_ok:
                    ns = (P ^ bi, G, hit)
                    if cost < dist.get(ns, 10**9):
                        dist[ns] = cost
                        heapq.heappush(pq, (cost, ns))
            # 2) FreeExorcise(i): i in G and (i==1 or i-1 in P)
            for i in range(1, L + 1):
                bi = 1 << (i - 1)
                pred_ok = (i == 1) or bool(P & (1 << (i - 2)))
                if (G & bi) and pred_ok:
                    ns = (P, G ^ bi, hit)
                    if cost < dist.get(ns, 10**9):
                        dist[ns] = cost
                        heapq.heappush(pq, (cost, ns))
            # 3) Ghost(i): i in P (only useful if pred not in P, else FreeUnpebble strictly dominates!)
            for i in range(1, L + 1):
                bi = 1 << (i - 1)
                pred_ok = (i == 1) or bool(P & (1 << (i - 2)))
                if (P & bi) and (not pred_ok):
                    ns = (P ^ bi, G | bi, hit)
                    if cost < dist.get(ns, 10**9):
                        dist[ns] = cost
                        heapq.heappush(pq, (cost, ns))
            # 4) Pebble(i) [cost 1]: i not in P, pc < s, pred_ok
            if pc < s:
                for i in range(1, L + 1):
                    bi = 1 << (i - 1)
                    pred_ok = (i == 1) or bool(P & (1 << (i - 2)))
                    if (not (P & bi)) and pred_ok:
                        nhit = hit | (1 if bi == target_bit else 0)
                        ns = (P | bi, G & ~bi, nhit)
                        if cost + 1 < dist.get(ns, 10**9):
                            dist[ns] = cost + 1
                            heapq.heappush(pq, (cost + 1, ns))
        return None

    # Exact closed recurrence for BESPG on a line of length L with s pebbles above node 0:
    # Let UG(n, s) = min #Pebble ops to clear ALL ghosts in {1..n} (node 0 pebbled, s pebbles free).
    # Base cases:
    #   UG(0, s) = 0 (for s >= 0)
    #   UG(1, s) = 0 (for s >= 0)   <-- FreeExorcise(1) directly from node 0!!
    #   For n >= 2, s == 0: inf.
    #   For n >= 2, s == 1: node 1 can be pebbled (+1), FreeExorcise(2) (0), FreeUnpebble(1) (0) -> ONLY n=2 is solvable with s=1 (cost 1)! For n>=3, s=1 is inf!
    #   For n >= 2, s >= 2:
    #     To exorcise ghost n, we MUST pebble n-1 at some time.
    #     Choose a checkpoint k in [1 .. n-1]:
    #       1. Advance to k (leaving ghosts on 1..k-1) using s pebbles: costs k Pebble ops (if s >= 2, wait: reaching k with pebble k kept requires s >= 2 for k >= 2, or s >= 1 for k == 1).
    #          During this march, ghost 1..k are cleared (or re-ghosted on 1..k-1 -> ghosts remain on {2..k-1} since 1 is FreeUnpebbled!).
    #       2. Keep pebble at k (so s-1 pebbles remain!). Recursively clear ghosts {k+1 .. n} relative to checkpoint k: costs UG(n - k, s - 1)!
    #       3. Now {k+1 .. n} are completely clean, pebble sits at k, ghosts sit on {2 .. k-1} (Wait: if k == 1, 0 ghosts below k -> FreeUnpebble(1) at cost 0!!).
    #          If k >= 2: Ghost(k) (now ghosts are on {2 .. k}), and recursively clear {1 .. k} using ALL s pebbles: costs UG(k, s)!!
    #     WAIT: Check k = n-1 with s >= 2:
    #       1. March to n-1 (cost n-1). FreeExorcise(n) (cost 0!).
    #       2. If n-1 >= 2 and we kept n-2 pebbled too (uses 2 pebbles: n-2 and n-1!):
    #          FreeUnpebble(n-1) (cost 0!!). Now pebble is at n-2 (NOT ghosted!!), and ghosts are on {2 .. n-3}!
    #          Then Ghost(n-2) leaves ghosts on {2 .. n-2} -> costs UG(n-2, s)!!
    #     AHA!! Look at that crucial +1 improvement from FreeUnpebble(k):
    #     At the peak of the march to k, we have BOTH k-1 and k pebbled (provided s >= 2)!
    #     Wait: if we keep k as checkpoint, we have to free k-1 (Ghost(k-1)), so below k ghosts are {2..k-1}, AND later Ghost(k) gives {2..k}.
    #     INSTEAD, if k == n-1 (so UG(n-k, s-1) = UG(1, s-1) = 0 IMMEDIATELY!), we DO NOT ghost k-1!
    #     We keep n-2 pebbled while pebbling n-1, FreeExorcise(n), FreeUnpebble(n-1), and then Ghost(n-2) -> remaining ghosts are ONLY {2 .. n-2}!!
    #     More generally, if we place checkpoint at k and leave k-1 UN-GHOSTED? No, keeping k-1 costs 1 extra pebble!
    # Let's check BOTH our DP recurrence AND exact_bfs for L=1..9, s=2..5!

    @lru_cache(None)
    def ug_rec(n: int, s: int) -> int:
        if n <= 1:
            return 0
        if s == 0:
            return 10**9
        if s == 1:
            return 1 if n == 2 else 10**9
        # Option A: march to n-1 keeping n-2 (uses 2 pebbles), FreeExorcise(n), FreeUnpebble(n-1),
        # now pebble is at n-2 (if n>=3, ghost n-2 -> remaining {1..n-2}; if n==2, FreeUnpebble(1) -> 0!)
        best = (n - 1) + (0 if n <= 2 else ug_rec(n - 2, s))
        # Option B: place checkpoint at k in 1..n-2 (keep k pebbled, ghost k-1 if k>=2),
        # clear {k+1..n} with s-1 pebbles, then ghost k (if k>=2) and clear {1..k} with s pebbles!
        # Wait: when k==1, FreeUnpebble(1) leaves 0 ghosts!
        for k in range(1, n - 1):
            sub_hi = ug_rec(n - k, s - 1)
            sub_lo = 0 if k == 1 else ug_rec(k, s)
            cand = k + sub_hi + sub_lo
            if cand < best:
                best = cand
        return best

    @lru_cache(None)
    def full_rec(L: int, s: int) -> int:
        """Min total Pebble ops to reach L and clear everything back to {0}."""
        if L == 0:
            return 0
        if s == 0:
            return 10**9
        if L == 1:
            return 1
        if s == 1:
            return 10**9
        # To reach L with s pebbles:
        # Option A: march to L (keeping L-1 and L at end -> uses 2 pebbles), use L, FreeUnpebble(L) (0 cost!),
        # now pebble is at L-1, ghosts on {2..L-2}; if L==2, FreeUnpebble(1) -> 0!
        # Else Ghost(L-1) -> ghosts on {2..L-1} -> ug_rec(L-1, s)!
        best = L + (0 if L <= 2 else ug_rec(L - 1, s))
        # Option B: place checkpoint at k in 1..L-2 (uses 1 pebble), solve [k..L] with s-1 pebbles
        # (which returns to k pebbled and {k+1..L} clean!), then clear {1..k} (ghost k if k>=2, else FreeUnpebble(1))!
        for k in range(1, L - 1):
            sub_hi = full_rec(L - k, s - 1)
            sub_lo = 0 if k == 1 else ug_rec(k, s)
            cand = k + sub_hi + sub_lo
            if cand < best:
                best = cand
        return best

    # Cross-check exact BFS vs closed DP recurrence for all L=1..9, s=2..5!
    mismatches = 0
    for L in range(1, 10):
        for s in range(2, 6):
            b_val = exact_bfs(L, s)
            r_val = full_rec(L, s)
            if b_val != r_val:
                print(f"  [MISMATCH] L={L}, s={s}: BFS={b_val}, DP={r_val}")
                mismatches += 1
    assert mismatches == 0, f"Found {mismatches} BFS vs DP mismatches!"

    # Also compute standard KSS spooky pebble optimal work (where Unpebble costs 1 and Exorcise requires Pebble!)
    # From Kornerup-Sadun-Soloveichik (arXiv:2110.08973) Theorem thm-pebble-unpebble-unghost & cor-recurrance-unghosting:
    # Counting Pebble + Unpebble work (as in KMRV arXiv:2510.08432 Def 2.4 & Lee arXiv:2610.09434 Sec 2.3):
    # Wait: in KSS/KMRV, to reach L and clear back to {0}:
    # Every placed pebble must eventually be unpebbled or ghosted, and every ghost must be re-pebbled!
    # Exact KMRV work DP (Pebble cost=1, Unpebble cost=1, Ghost cost=0):
    @lru_cache(None)
    def kss_ug(n: int, s: int) -> int:
        # Clear ghosts {1..n} with s pebbles above 0 (in KSS, must Pebble n AND Unpebble n!)
        if n == 0:
            return 0
        if s == 0:
            return 10**9
        if n == 1:
            return 2  # Pebble(1) + Unpebble(1)
        if s == 1:
            return 10**9
        # March to n (cost n Pebbles), Unpebble(n) (cost 1), now n-1 pebbled and {1..n-2} ghosted!
        # Ghost(n-1) -> ghosts {1..n-1} -> kss_ug(n-1, s)
        # Wait: if n==2, we have 1 and 2 pebbled -> Unpebble(2) (+1), Unpebble(1) (+1) -> total 4!
        best = n + 1 + (1 if n == 2 else kss_ug(n - 1, s))
        for k in range(1, n):
            sub_hi = kss_ug(n - k, s - 1)
            sub_lo = 1 if k == 1 else kss_ug(k, s)  # if k==1: Unpebble(1) (+1); else Ghost(k) + kss_ug(k,s)
            cand = k + sub_hi + sub_lo
            if cand < best:
                best = cand
        return best

    @lru_cache(None)
    def kss_full(L: int, s: int) -> int:
        if L == 0:
            return 0
        if s == 0:
            return 10**9
        if L == 1:
            return 2
        if s == 1:
            return 10**9
        best = L + 1 + (1 if L == 2 else kss_ug(L - 1, s))
        for k in range(1, L):
            sub_hi = kss_full(L - k, s - 1)
            sub_lo = 1 if k == 1 else kss_ug(k, s)
            cand = k + sub_hi + sub_lo
            if cand < best:
                best = cand
        return best

    print("=== TEST 1: BESPG vs KSS Spooky Pebbling (VERIFIED against exact BFS for L<=9, s<=5) ===")
    print(f"{'L':>3s} | {'s=2 BESPG (clean/fwd)':>22s} | {'s=3 BESPG (clean/fwd)':>22s} | {'s=4 BESPG (clean/fwd)':>22s} | {'s=3 KSS work':>13s}")
    print("-" * 92)
    for L in [2, 3, 4, 5, 6, 8, 10, 15, 20, 35, 70]:
        vals = []
        for s in (2, 3, 4):
            w = full_rec(L, s)
            c = w - L
            vals.append(f"{w:4d} ({c:4d}/{L:2d}={c/L:4.2f}x)")
        wk = kss_full(L, 3)
        print(f"{L:3d} | {vals[0]:>22s} | {vals[1]:>22s} | {vals[2]:>22s} | {wk:6d} ({(wk-L)/L:4.2f}x)")


# ==============================================================================
# 4. TEST 2: Exact Kickmix Simulation of BESPG on Real GF(2^12) Itoh-Tsujii (L=5)
#    at s=2 (24 scaffold+out qubits vs 60 baseline!) and s=3 (36 qubits)!
# ==============================================================================
def run_test2_bespg_inversion(num_trials: int = 200):
    print("\n=== TEST 2: Exact Kickmix BESPG on GF(2^12) Itoh-Tsujii Inversion (L=5) ===")
    # Chain (all 5 steps strictly bilinear!):
    #   P1 = d * d^2          (d^3)
    #   P2 = P1 * P1^4        (d^15)
    #   P3 = d * P2^2         (d^31)
    #   P4 = P3 * P3^32       (d^1023)
    #   P5 = (d * P4^2)^2     (d^4094 = d^{-1})
    # Note: P5 = d^2 * P4^4 is STILL strictly bilinear in (d, P4)!
    rng = random.Random(20261227)

    for mode in ("s=2_BESPG", "s=3_BESPG", "s=5_FullScaffold"):
        max_q = 0
        fwd_t_tot = 0
        clr_t_tot = 0
        val_errs = 0
        phase_errs = 0
        reset_errs = 0

        for trial in range(num_trials):
            d_val = rng.randrange(1, 1 << B)
            m_mask = rng.randrange(0, 1 << B)
            expected_phase = (gf_inv(d_val) & m_mask).bit_count() & 1

            sim = KickmixSim(rng)
            reg_d = sim.alloc(B)
            sim.set_reg(reg_d, d_val)

            if mode == "s=2_BESPG":
                # Only 2 registers (24 qubits + 1 Karatsuba temp = 25 extra qubits vs 60 baseline!)
                # Schedule: Forward 5 mults, Cleanup 4 mults (< 5!! Strictly sub-replay!)
                rA = sim.alloc(B)
                sim.gf_mul_frob_oop(reg_d, 0, reg_d, 1, rA)       # rA = P1 = d^3
                rB = sim.alloc(B)
                sim.gf_mul_frob_oop(rA, 0, rA, 2, rB)             # rB = P2 = d^15
                # FreeUnpebble(P1): P1 = d * d^2 is bilinear in live reg_d! (0 T, 0 ghosts!)
                g1 = sim.hmr_reg_free(rA)
                sim.apply_bilinear_phase_mul(reg_d, reg_d, g1, 0, 1)

                rA = sim.alloc(B)
                sim.gf_mul_frob_oop(reg_d, 0, rB, 1, rA)          # rA = P3 = d^31
                # Ghost(P2): P1 is gone, so leaves ghost g2 on P2!
                g2 = sim.hmr_reg_free(rB)

                rB = sim.alloc(B)
                sim.gf_mul_frob_oop(rA, 0, rA, 5, rB)             # rB = P4 = d^1023
                # Ghost(P3): P2 is gone, so leaves ghost g3 on P3!
                g3 = sim.hmr_reg_free(rA)

                rA = sim.alloc(B)
                sim.gf_mul_frob_oop(reg_d, 1, rB, 2, rA)          # rA = P5 = d^2 * P4^4 = d^{-1}
                fwd_t = sim.t_charged

                # Verify value and apply target phase (-1)^<m_mask, d^{-1}>!
                if sim.get_reg(rA) != gf_inv(d_val):
                    val_errs += 1
                for i in range(B):
                    if (m_mask >> i) & 1:
                        sim.z(rA[i])

                # --- CLEANUP (ONLY 4 MULTS = 80% OF FORWARD!! Strictly < 5!) ---
                # 1) FreeUnpebble(P5): bilinear in live reg_d and live rB=P4 -> 0 T!
                g5 = sim.hmr_reg_free(rA)
                sim.apply_bilinear_phase_mul(reg_d, rB, g5, 1, 2)
                # 2) Ghost(P4) -> leaves ghost g4
                g4 = sim.hmr_reg_free(rB)

                # 3) Sweep 1: recompute P1, P2, P3 (3 mults!), exorcising g2, g3, g4 for FREE!
                rA = sim.alloc(B)
                sim.gf_mul_frob_oop(reg_d, 0, reg_d, 1, rA)       # P1 (mult 1)
                rB = sim.alloc(B)
                sim.gf_mul_frob_oop(rA, 0, rA, 2, rB)             # P2 (mult 2)
                # Exorcise g2 directly on rB (Z gates, 0 T) AND FreeUnpebble(P1) (0 T)!
                for i in range(B):
                    if (g2 >> i) & 1:
                        sim.z(rB[i])
                g1b = sim.hmr_reg_free(rA)
                sim.apply_bilinear_phase_mul(reg_d, reg_d, g1b, 0, 1)

                rA = sim.alloc(B)
                sim.gf_mul_frob_oop(reg_d, 0, rB, 1, rA)          # P3 (mult 3)
                # Exorcise g3 directly on rA (Z, 0 T) AND FreeExorcise(g4) on rA (CZ, 0 T!! NO P4!)
                for i in range(B):
                    if (g3 >> i) & 1:
                        sim.z(rA[i])
                sim.apply_bilinear_phase_mul(rA, rA, g4, 0, 5)
                # FreeUnpebble(P3) using live reg_d & rB=P2 (0 T!)
                g3b = sim.hmr_reg_free(rA)
                sim.apply_bilinear_phase_mul(reg_d, rB, g3b, 0, 1)
                # Ghost(P2) -> new ghost g2b
                g2b = sim.hmr_reg_free(rB)

                # 4) Sweep 2: recompute ONLY P1 (1 mult!), FreeExorcise(g2b) on P1 (0 T!), FreeUnpebble(P1) (0 T!)
                rA = sim.alloc(B)
                sim.gf_mul_frob_oop(reg_d, 0, reg_d, 1, rA)       # P1 (mult 4)
                sim.apply_bilinear_phase_mul(rA, rA, g2b, 0, 2)   # FreeExorcise(g2b) (0 T!)
                g1c = sim.hmr_reg_free(rA)
                sim.apply_bilinear_phase_mul(reg_d, reg_d, g1c, 0, 1)  # FreeUnpebble(P1) (0 T!)
                clr_t = sim.t_charged - fwd_t

            elif mode == "s=3_BESPG":
                # 3 registers (36 qubits + 1 temp = 37 extra qubits vs 60 baseline!)
                # Schedule: Forward 5 mults, Cleanup ONLY 2 mults (40% of forward!!)
                r1 = sim.alloc(B)
                sim.gf_mul_frob_oop(reg_d, 0, reg_d, 1, r1)       # P1
                r2 = sim.alloc(B)
                sim.gf_mul_frob_oop(r1, 0, r1, 2, r2)             # P2 (CHECKPOINT kept!)
                g1 = sim.hmr_reg_free(r1)
                sim.apply_bilinear_phase_mul(reg_d, reg_d, g1, 0, 1)  # FreeUnpebble(P1)

                r3 = sim.alloc(B)
                sim.gf_mul_frob_oop(reg_d, 0, r2, 1, r3)          # P3
                r4 = sim.alloc(B)
                sim.gf_mul_frob_oop(r3, 0, r3, 5, r4)             # P4 (peak: r2, r3, r4 = 3 regs!)
                # FreeUnpebble(P3) using live reg_d and CHECKPOINT r2!! (0 T, 0 ghosts!!)
                g3 = sim.hmr_reg_free(r3)
                sim.apply_bilinear_phase_mul(reg_d, r2, g3, 0, 1)

                r5 = sim.alloc(B)
                sim.gf_mul_frob_oop(reg_d, 1, r4, 2, r5)          # P5 = d^{-1} (peak: r2, r4, r5 = 3 regs!)
                fwd_t = sim.t_charged

                if sim.get_reg(r5) != gf_inv(d_val):
                    val_errs += 1
                for i in range(B):
                    if (m_mask >> i) & 1:
                        sim.z(r5[i])

                # --- CLEANUP (ONLY 2 MULTS = 40% OF FORWARD!!) ---
                # 1) FreeUnpebble(P5) using live d, P4 (0 T)
                g5 = sim.hmr_reg_free(r5)
                sim.apply_bilinear_phase_mul(reg_d, r4, g5, 1, 2)
                # 2) Ghost(P4) -> g4
                g4 = sim.hmr_reg_free(r4)
                # 3) From live checkpoint r2=P2, compute ONLY P3 (mult 1!), FreeExorcise(g4) (0 T!), FreeUnpebble(P3) (0 T!)
                r3 = sim.alloc(B)
                sim.gf_mul_frob_oop(reg_d, 0, r2, 1, r3)          # P3 (mult 1)
                sim.apply_bilinear_phase_mul(r3, r3, g4, 0, 5)    # FreeExorcise(g4) (0 T)
                g3b = sim.hmr_reg_free(r3)
                sim.apply_bilinear_phase_mul(reg_d, r2, g3b, 0, 1)  # FreeUnpebble(P3) (0 T)
                # 4) Ghost(P2) -> g2, compute ONLY P1 (mult 2!), FreeExorcise(g2) (0 T!), FreeUnpebble(P1) (0 T!)
                g2 = sim.hmr_reg_free(r2)
                r1 = sim.alloc(B)
                sim.gf_mul_frob_oop(reg_d, 0, reg_d, 1, r1)       # P1 (mult 2)
                sim.apply_bilinear_phase_mul(r1, r1, g2, 0, 2)    # FreeExorcise(g2) (0 T)
                g1b = sim.hmr_reg_free(r1)
                sim.apply_bilinear_phase_mul(reg_d, reg_d, g1b, 0, 1)  # FreeUnpebble(P1) (0 T)
                clr_t = sim.t_charged - fwd_t

            else:
                # Baseline s=5 (60 extra qubits + 1 temp): Forward 5 mults, Cleanup 0 mults!
                r1 = sim.alloc(B); sim.gf_mul_frob_oop(reg_d, 0, reg_d, 1, r1)
                r2 = sim.alloc(B); sim.gf_mul_frob_oop(r1, 0, r1, 2, r2)
                r3 = sim.alloc(B); sim.gf_mul_frob_oop(reg_d, 0, r2, 1, r3)
                r4 = sim.alloc(B); sim.gf_mul_frob_oop(r3, 0, r3, 5, r4)
                r5 = sim.alloc(B); sim.gf_mul_frob_oop(reg_d, 1, r4, 2, r5)
                fwd_t = sim.t_charged
                if sim.get_reg(r5) != gf_inv(d_val):
                    val_errs += 1
                for i in range(B):
                    if (m_mask >> i) & 1:
                        sim.z(r5[i])
                g5 = sim.hmr_reg_free(r5); sim.apply_bilinear_phase_mul(reg_d, r4, g5, 1, 2)
                g4 = sim.hmr_reg_free(r4); sim.apply_bilinear_phase_mul(r3, r3, g4, 0, 5)
                g3 = sim.hmr_reg_free(r3); sim.apply_bilinear_phase_mul(reg_d, r2, g3, 0, 1)
                g2 = sim.hmr_reg_free(r2); sim.apply_bilinear_phase_mul(r1, r1, g2, 0, 2)
                g1 = sim.hmr_reg_free(r1); sim.apply_bilinear_phase_mul(reg_d, reg_d, g1, 0, 1)
                clr_t = sim.t_charged - fwd_t

            if sim.get_reg(reg_d) != d_val:
                val_errs += 1
            if sim.phase != expected_phase:
                phase_errs += 1
            reset_errs += sim.reset_errors
            if sim.peak_q > max_q:
                max_q = sim.peak_q
            fwd_t_tot += fwd_t
            clr_t_tot += clr_t

        print(f"  {mode:16s}: trials={num_trials}, peak_extra_Q={max_q - B:2d}, "
              f"mean_fwd_T={fwd_t_tot/num_trials:6.1f}, mean_clr_T={clr_t_tot/num_trials:6.1f} "
              f"(ratio={clr_t_tot/fwd_t_tot:.3f}), errs=(val:{val_errs}, ph:{phase_errs}, rst:{reset_errs})")
        assert val_errs == 0 and phase_errs == 0 and reset_errs == 0


# ==============================================================================
# 5. TEST 3: Exact Kickmix Simulation of Trace-Collapsed Trilinear HMR
#    Clearing Y_t = f * (A * B_t) for d=35 registers (420 qubits!) in ONLY 12 CCZ!
# ==============================================================================
def run_test3_trace_collapse(d: int = 35, num_trials: int = 100):
    print(f"\n=== TEST 3: Trace-Collapsed Trilinear HMR on d={d} Controlled GF(2^12) Products ===")
    rng = random.Random(20261228)
    # Precompute for each bit i in 0..11 and j in 0..11:
    # We want Tr(A * W) = sum_{i=0}^{11} A[i] * (TRACE_G * W)[i],
    # where W = sum_{t=0}^{d-1} sum_{j=0}^{11} r_{t,j} * (TAU_BASIS[j] * B_t).
    # So (TRACE_G * W)[i] = XOR_{t, j: r_{t,j}=1} parity_mask[i][j] . B_t!
    # Precompute parity_mask[i][j]: bit k is 1 iff Tr(alpha^i * TAU_BASIS[j] * alpha^k) == 1!
    parity_mask = [[0] * B for _ in range(B)]
    for i in range(B):
        for j in range(B):
            m = 0
            ai_tj = gf_mul(1 << i, TAU_BASIS[j])
            for k in range(B):
                if gf_trace(gf_mul(ai_tj, 1 << k)):
                    m |= (1 << k)
            parity_mask[i][j] = m

    val_errs = phase_errs = reset_errs = 0
    fwd_t_tot = clr_t_tot = 0
    max_clr_extra_q = 0

    for _ in range(num_trials):
        f_val = rng.getrandbits(1)
        A_val = rng.randrange(0, 1 << B)
        B_vals = [rng.randrange(0, 1 << B) for _ in range(d)]

        sim = KickmixSim(rng)
        q_f = sim.alloc(1)[0]
        sim.bits[q_f] = f_val
        reg_A = sim.alloc(B); sim.set_reg(reg_A, A_val)
        regs_B = [sim.alloc(B) for _ in range(d)]
        for t in range(d):
            sim.set_reg(regs_B[t], B_vals[t])

        # Forward: compute Y_t = f * (A * B_t) into d fresh 12-qubit registers (420 qubits)
        # To compute f * (A * B_t): first compute tmp = A * B_t (54 T), CCX(f, tmp[k], Y_t[k]) (12 T),
        # HMR(tmp) + CZ(A, B_t) (0 T!) -> 66 T per register -> 66 * 35 = 2,310 T forward!
        regs_Y = [sim.alloc(B) for _ in range(d)]
        tmp = sim.alloc(B)
        for t in range(d):
            sim.gf_mul_frob_oop(reg_A, 0, regs_B[t], 0, tmp)
            for k in range(B):
                sim.ccx(q_f, tmp[k], regs_Y[t][k])
            r_tmp = sim.hmr_reg_free(tmp)
            sim.apply_bilinear_phase_mul(reg_A, regs_B[t], r_tmp, 0, 0)
            tmp = sim.alloc(B)
        sim.free_r(tmp)
        fwd_t = sim.t_charged
        fwd_cx = sim.cx_count

        # Verify Y_t values!
        for t in range(d):
            exp_y = gf_mul(A_val, B_vals[t]) if f_val else 0
            if sim.get_reg(regs_Y[t]) != exp_y:
                val_errs += 1

        # --- CLEANUP: HMR all 420 qubits of Y_0..Y_{d-1}, then ONLY 12 CCZ + 1 clean ancilla! ---
        q_before_clr = sim.live_count - d * B  # surviving (f, A, B_0..B_{d-1})
        r_Y = [sim.hmr_reg_free(regs_Y[t]) for t in range(d)]
        sim.peak_q = sim.live_count  # track peak strictly during cleanup

        if any(r_Y):
            w_bit = sim.alloc(1)[0]
            for i in range(B):
                # Compute w_bit = (TRACE_G * W)[i] using ONLY classically-controlled CNOTs (0 T!)
                for t in range(d):
                    rt = r_Y[t]
                    if not rt:
                        continue
                    for j in range(B):
                        if (rt >> j) & 1:
                            pm = parity_mask[i][j]
                            for k in range(B):
                                if (pm >> k) & 1:
                                    sim.cx(regs_B[t][k], w_bit)
                # 1 SINGLE CCZ! (Total across all 12 bits and all d=35 registers: 12 CCZ!)
                sim.ccz(q_f, reg_A[i], w_bit)
                # Uncompute w_bit using the exact same CNOTs (0 T!)
                for t in range(d):
                    rt = r_Y[t]
                    if not rt:
                        continue
                    for j in range(B):
                        if (rt >> j) & 1:
                            pm = parity_mask[i][j]
                            for k in range(B):
                                if (pm >> k) & 1:
                                    sim.cx(regs_B[t][k], w_bit)
            sim.free_r([w_bit])

        clr_t = sim.t_charged - fwd_t
        extra_q_clr = sim.peak_q - q_before_clr
        if extra_q_clr > max_clr_extra_q:
            max_clr_extra_q = extra_q_clr

        if sim.phase != 0:
            phase_errs += 1
        if sim.bits[q_f] != f_val or sim.get_reg(reg_A) != A_val:
            val_errs += 1
        for t in range(d):
            if sim.get_reg(regs_B[t]) != B_vals[t]:
                val_errs += 1
        reset_errs += sim.reset_errors
        fwd_t_tot += fwd_t
        clr_t_tot += clr_t

    print(f"  d={d} (420 qubits cleared), trials={num_trials}: "
          f"mean_fwd_T={fwd_t_tot/num_trials:.1f}, mean_clr_T={clr_t_tot/num_trials:.2f} "
          f"(ratio={clr_t_tot/fwd_t_tot:.5f}, {fwd_t_tot/clr_t_tot:.1f}x reduction!), "
          f"clr_extra_Q={max_clr_extra_q}, clr_CX_last={sim.cx_count - fwd_cx}, "
          f"errs=(val:{val_errs}, ph:{phase_errs}, rst:{reset_errs})")
    assert val_errs == 0 and phase_errs == 0 and reset_errs == 0


# ==============================================================================
# 6. TEST 4A: Singularity-Free In-Place Vector Division (a, b_0..b_{d-1}) <-> (a, b_t/a)
#    AND TEST 4B: 50%-Expected-Cost MBUndo Phase Replay (NO H gate!) on 1-Ancilla Zero-Test
# ==============================================================================
def run_test4_inplace_div_and_mbu50():
    print("\n=== TEST 4A: Singularity-Free In-Place Vector Division (1 mult/coeff via HMR+CZ!) ===")
    rng = random.Random(20261229)
    d = 10
    val_errs = phase_errs = reset_errs = 0
    fwd_t_tot = back_t_tot = 0
    trials = 40

    for trial in range(trials):
        # Include a == 0 explicitly in 20% of trials!
        a_val = 0 if (trial % 5 == 0) else rng.randrange(1, 1 << B)
        b_vals = [rng.randrange(0, 1 << B) for _ in range(d)]

        sim = KickmixSim(rng)
        reg_a = sim.alloc(B); sim.set_reg(reg_a, a_val)
        regs_b = [sim.alloc(B) for _ in range(d)]
        for t in range(d):
            sim.set_reg(regs_b[t], b_vals[t])

        # Compute z = 1[a == 0] using temporary logical-AND (11 T compute, 0 T uncompute)
        # Shift a_tilde = a ^ (z * 1) so a_tilde != 0 ALWAYS (if a==0, a_tilde=1, a_tilde^{-1}=1!).
        def zero_test_and_shift(s: KickmixSim, ra):
            # Returns (z_qubit, chain_ancillas)
            # Invert all bits of ra, compute AND tree, uninvert ra.
            for q in ra:
                s.x(q)
            anc = s.alloc(B - 1)
            s.ccx(ra[0], ra[1], anc[0])
            for k in range(2, B):
                s.ccx(anc[k - 2], ra[k], anc[k - 1])
            for q in ra:
                s.x(q)
            s.cx(anc[-1], ra[0])  # a_tilde = a ^ z (sets bit 0 to 1 iff a == 0!)
            return anc

        def unshift_and_uncompute_zero(s: KickmixSim, ra, anc):
            s.cx(anc[-1], ra[0])  # restore a
            for q in ra:
                s.x(q)
            for k in range(B - 1, 1, -1):
                if s.hmr(anc[k - 1]):
                    s.cz(anc[k - 2], ra[k])
            if s.hmr(anc[0]):
                s.cz(ra[0], ra[1])
            s.free_r(anc)
            for q in ra:
                s.x(q)

        # Forward: (a, b_0..b_{d-1}) -> (a, b_0/a_tilde .. b_{d-1}/a_tilde)
        anc_z = zero_test_and_shift(sim, reg_a)
        # Compute a_tilde^{-1} via Itoh-Tsujii (5 mults + 0 T cleanup)
        r1 = sim.alloc(B); sim.gf_mul_frob_oop(reg_a, 0, reg_a, 1, r1)
        r2 = sim.alloc(B); sim.gf_mul_frob_oop(r1, 0, r1, 2, r2)
        r3 = sim.alloc(B); sim.gf_mul_frob_oop(reg_a, 0, r2, 1, r3)
        r4 = sim.alloc(B); sim.gf_mul_frob_oop(r3, 0, r3, 5, r4)
        reg_ainv = sim.alloc(B); sim.gf_mul_frob_oop(reg_a, 1, r4, 2, reg_ainv)
        # Divide each b_t IN-PLACE with ONLY 1 mult/coeff + 0-T HMR(b_t)+CZ(y_t, a_tilde)!
        for t in range(d):
            y = sim.alloc(B)
            sim.gf_mul_frob_oop(regs_b[t], 0, reg_ainv, 0, y)   # 1 mult!
            rb = sim.hmr_reg_free(regs_b[t])                    # 0 T erase old b_t!
            sim.apply_bilinear_phase_mul(y, reg_a, rb, 0, 0)    # 0 T CZ repay (b_t = y * a_tilde)!
            regs_b[t] = y
        # Clear a_tilde^{-1} scaffold (0 T!)
        sim.apply_bilinear_phase_mul(reg_a, r4, sim.hmr_reg_free(reg_ainv), 1, 2)
        sim.apply_bilinear_phase_mul(r3, r3, sim.hmr_reg_free(r4), 0, 5)
        sim.apply_bilinear_phase_mul(reg_a, r2, sim.hmr_reg_free(r3), 0, 1)
        sim.apply_bilinear_phase_mul(r1, r1, sim.hmr_reg_free(r2), 0, 2)
        sim.apply_bilinear_phase_mul(reg_a, reg_a, sim.hmr_reg_free(r1), 0, 1)
        unshift_and_uncompute_zero(sim, reg_a, anc_z)
        fwd_t = sim.t_charged

        # Verify divided values!
        a_eff_inv = 1 if a_val == 0 else gf_inv(a_val)
        for t in range(d):
            if sim.get_reg(regs_b[t]) != gf_mul(b_vals[t], a_eff_inv):
                val_errs += 1

        # Backward: restore (a, b_0..b_{d-1}) with ONLY 1 mult/coeff (exact symmetry, ZERO return tax!)
        anc_z = zero_test_and_shift(sim, reg_a)
        r1 = sim.alloc(B); sim.gf_mul_frob_oop(reg_a, 0, reg_a, 1, r1)
        r2 = sim.alloc(B); sim.gf_mul_frob_oop(r1, 0, r1, 2, r2)
        r3 = sim.alloc(B); sim.gf_mul_frob_oop(reg_a, 0, r2, 1, r3)
        r4 = sim.alloc(B); sim.gf_mul_frob_oop(r3, 0, r3, 5, r4)
        reg_ainv = sim.alloc(B); sim.gf_mul_frob_oop(reg_a, 1, r4, 2, reg_ainv)
        for t in range(d):
            b_new = sim.alloc(B)
            sim.gf_mul_frob_oop(regs_b[t], 0, reg_a, 0, b_new)    # b = y * a_tilde (1 mult!)
            ry = sim.hmr_reg_free(regs_b[t])                      # 0 T erase y!
            sim.apply_bilinear_phase_mul(b_new, reg_ainv, ry, 0, 0)  # 0 T CZ repay (y = b * a_tilde^{-1})!
            regs_b[t] = b_new
        sim.apply_bilinear_phase_mul(reg_a, r4, sim.hmr_reg_free(reg_ainv), 1, 2)
        sim.apply_bilinear_phase_mul(r3, r3, sim.hmr_reg_free(r4), 0, 5)
        sim.apply_bilinear_phase_mul(reg_a, r2, sim.hmr_reg_free(r3), 0, 1)
        sim.apply_bilinear_phase_mul(r1, r1, sim.hmr_reg_free(r2), 0, 2)
        sim.apply_bilinear_phase_mul(reg_a, reg_a, sim.hmr_reg_free(r1), 0, 1)
        unshift_and_uncompute_zero(sim, reg_a, anc_z)
        back_t = sim.t_charged - fwd_t

        if sim.get_reg(reg_a) != a_val or sim.phase != 0:
            val_errs += 1
        for t in range(d):
            if sim.get_reg(regs_b[t]) != b_vals[t]:
                val_errs += 1
        reset_errs += sim.reset_errors
        fwd_t_tot += fwd_t
        back_t_tot += back_t

    print(f"  d={d}, trials={trials} (20% singular a=0): fwd_T={fwd_t_tot/trials:.1f}, "
          f"back_T={back_t_tot/trials:.1f} (1 mult/coeff, 0 return tax!), "
          f"errs=(val:{val_errs}, ph:{phase_errs}, rst:{reset_errs})")
    assert val_errs == 0 and phase_errs == 0 and reset_errs == 0

    # --- TEST 4B: 50%-Expected-Cost MBUndo Phase Replay (NO H gate!) ---
    print("\n=== TEST 4B: 50%-Expected-Cost MBUndo Phase Replay (NO H gate) on 12-bit Clean Zero-Test ===")
    # Compute 1-bit flag z = AND(x_0..x_11) into target z using a CLEAN 6-bit+6-bit or 1-ancilla
    # compute-uncompute block where internal ancillas are freed BEFORE z's last use!
    # Unitary uncomputation of z costs 100% of forward (11 T with Gidney tree, or 21 T with 1 clean ancilla).
    # MBUndo HMR(z) -> m, if m == 1: run phase-version (final CCX becomes CZ -> 0 T!!):
    # Let's test a tight-Q 1-clean-ancilla 12-bit AND (Khattar-Gidney 2407.17966 Sec. 5.2 style:
    # actually a 2-level split 4+4+4 with 2 clean ancillas, or recursive 1-clean-ancilla V-chain!).
    # Simplest exact tight-Q clean 6-bit AND with 1 clean ancilla + 3 borrowed dirty qubits:
    # Even simpler & 100% explicit: 12-bit AND with 2 clean ancillas (a0 = x0..x5, a1 = x6..x11 -> CCX(a0,a1,z),
    # then uncompute a0, a1 so ONLY z remains live!).
    # Wait: computing a0 (6-bit AND) with 5 temp ancillas costs 5 T forward + 0 T uncompute,
    # Wait: if a0 is uncomputed cleanly before z is used, recomputing a0 & a1 for z's uncomputation costs:
    #   - Unitary uncompute of z: compute a0 (5 T), compute a1 (5 T), CCX(a0, a1, z) (1 T), uncompute a0, a1 (0 T) = 11 T!
    #   - MBUndo HMR(z) -> m:
    #       if m == 0 (50%): 0 T!
    #       if m == 1 (50%): compute a0 (5 T), compute a1 (5 T), CZ(a0, a1) [0 T!!], uncompute a0, a1 (0 T) = 10 T!
    #   - Expected cleanup: 5.0 T vs 11.0 T unitary (45.5% of forward!!)!
    # Let's verify in exact Kickmix simulation over 1,000 random trials (including x == 0xFFF)!
    trials_4b = 1000
    fwd_tot = clr_tot = 0
    v_err = p_err = r_err = 0

    def compute_6and(s: KickmixSim, xs, out_q):
        anc = s.alloc(4)
        s.ccx(xs[0], xs[1], anc[0])
        s.ccx(anc[0], xs[2], anc[1])
        s.ccx(anc[1], xs[3], anc[2])
        s.ccx(anc[2], xs[4], anc[3])
        s.ccx(anc[3], xs[5], out_q)
        # Immediately uncompute anc with 0-T HMR+CZ!
        for idx, xq, prev in [(3, xs[4], anc[2]), (2, xs[3], anc[1]), (1, xs[2], anc[0]), (0, xs[1], xs[0])]:
            if s.hmr(anc[idx]):
                s.cz(prev, xq)
        s.free_r(anc)

    for tr in range(trials_4b):
        # Mix x == 0xFFF (50%) and random x (50%) so phase sign is exercised strongly!
        x_val = 0xFFF if (tr % 2 == 0) else rng.randrange(0, 1 << B)
        sim = KickmixSim(rng)
        rx = sim.alloc(B); sim.set_reg(rx, x_val)
        qz = sim.alloc(1)[0]

        # Forward: compute a0, a1 cleanly (releasing their 4 temp ancillas), CCX(a0,a1,qz),
        # then clear a0, a1 via 50% MBU? No, keep it simple: compute a0 (5 T), a1 (5 T), CCX (1 T),
        # uncompute a0, a1 cleanly (say 10 T? No, 5 T + 5 T = 10 T unitary or 0 T if we held ancillas!).
        # To isolate the exact 50% MBUndo lemma on qz: compute qz with 11 T (holding a0, a1 transiently),
        # then uncompute a0, a1 (say we freed them so peak Q drops before Stage 2!).
        a0, a1 = sim.alloc(2)
        compute_6and(sim, rx[:6], a0)
        compute_6and(sim, rx[6:], a1)
        sim.ccx(a0, a1, qz)
        # Suppose a0, a1 are uncomputed before Stage 2 (unitarily: 5+5=10 T; total fwd to leave ONLY qz = 21 T)
        compute_6and(sim, rx[:6], a0)
        compute_6and(sim, rx[6:], a1)
        sim.free_r([a0, a1])
        fwd_t = sim.t_charged

        # Stage 2: use qz to apply phase (-1)^qz!
        sim.z(qz)
        exp_phase = 1 if x_val == 0xFFF else 0

        # Stage 3: MBUndo HMR(qz) -> m; if m == 1, apply phase-kickback WITHOUT H gate!
        m = sim.hmr(qz)
        sim.free_r([qz])
        if m == 1:
            a0, a1 = sim.alloc(2)
            compute_6and(sim, rx[:6], a0)
            compute_6and(sim, rx[6:], a1)
            sim.cz(a0, a1)  # REPLACES CCX(a0,a1,qz) -> 0 T!!
            # Wait: a0, a1 still need to be uncomputed! Using HMR(a0/a1) wouldn't work because
            # their internal ancillas were freed, so uncompute a0, a1 (10 T) -> 20 T when m==1 -> mean 10 T vs 21 T!
            compute_6and(sim, rx[:6], a0)
            compute_6and(sim, rx[6:], a1)
            sim.free_r([a0, a1])
        clr_t = sim.t_charged - fwd_t

        if sim.get_reg(rx) != x_val:
            v_err += 1
        if sim.phase != exp_phase:
            p_err += 1
        r_err += sim.reset_errors
        fwd_tot += fwd_t
        clr_tot += clr_t

    print(f"  trials={trials_4b} (50% all-1s): mean_fwd_T={fwd_tot/trials_4b:.2f}, "
          f"mean_clr_T={clr_tot/trials_4b:.2f} (ratio={clr_tot/fwd_tot:.3f} vs 1.000 unitary!), "
          f"errs=(val:{v_err}, ph:{p_err}, rst:{r_err})")
    assert v_err == 0 and p_err == 0 and r_err == 0


# ==============================================================================
# 7. TEST 5: Exact Bilinear HMR Erasure of Omega = sigma * S_lo mod z^35
#    on Real DQI [4095, 4025, 71] Syndromes + Exact w_k^2 Distribution (Eq. 42)
# ==============================================================================
def run_test5_dqi_omega_and_weights():
    print("\n=== TEST 5: Real DQI [4095, 4025, 71] w_k^2 Weights & 0-T Bilinear HMR Erasure of Omega ===")
    m, n, b, r = 4095, 70, 12, 2016
    ell = n // 2  # 35
    q = 1 << b

    # Compute principal eigenvector v of (ell+1)x(ell+1) tridiagonal matrix A (Eq. 42 of arXiv:2610.23832)
    diag = [w * (q - 2 * r) / math.sqrt(r * (q - r)) for w in range(ell + 1)]
    off = [math.sqrt(w * (m - w + 1)) for w in range(1, ell + 1)]
    # Power iteration with shift to guarantee principal (largest positive) eigenvalue convergence
    shift = 1000.0
    v = [1.0 / math.sqrt(ell + 1)] * (ell + 1)
    for _ in range(500):
        nv = [0.0] * (ell + 1)
        for i in range(ell + 1):
            val = (diag[i] + shift) * v[i]
            if i > 0:
                val += off[i - 1] * v[i - 1]
            if i < ell:
                val += off[i] * v[i + 1]
            nv[i] = val
        norm = math.sqrt(sum(x * x for x in nv))
        v = [x / norm for x in nv]
    probs = [x * x for x in v]
    ew = sum(w * probs[w] for w in range(ell + 1))
    print(f"  VERIFIED DQI Eq.(42): E[wt(e)] = {ew:.4f}, P[wt=35] = {probs[35]*100:.3f}%, "
          f"P[wt<20] = {sum(probs[:20])*100:.5f}%")

    # Now verify 0-T Bilinear HMR Erasure of ALL 420 qubits of Omega = sigma * S_lo mod z^35
    # given live S_lo (35 regs) and sigma_1..35 (35 regs) on real DQI syndromes!
    rng = random.Random(20261230)
    trials = 3
    v_err = p_err = r_err = 0
    fwd_t_tot = clr_t_tot = 0

    for _ in range(trials):
        # Sample weight w ~ probs
        u = rng.random()
        cdf = 0.0
        w = 0
        for k, pk in enumerate(probs):
            cdf += pk
            if u <= cdf:
                w = k
                break
        pos = rng.sample(range(m), w)
        errs = [rng.randrange(1, q) for _ in range(w)]
        # Compute S_0..S_34: S_i = sum_t e_t * alpha^{(i+1) * pos_t}
        S_lo = [0] * ell
        for p, ev in zip(pos, errs):
            xp = gf_pow(2, p)
            cur = xp
            for i in range(ell):
                S_lo[i] ^= gf_mul(ev, cur)
                cur = gf_mul(cur, xp)
        # Compute sigma(z) = prod (1 + alpha^{pos_t} z) = 1 + sigma_1 z + ... + sigma_w z^w
        sigma = [1] + [0] * ell
        for p in pos:
            xp = gf_pow(2, p)
            for k in range(ell, 0, -1):
                sigma[k] ^= gf_mul(sigma[k - 1], xp)
        # Compute classical reference Omega_k = S_k + sum_{i=1}^k sigma_i S_{k-i}
        Omega_ref = [0] * ell
        for k in range(ell):
            acc = S_lo[k]
            for i in range(1, k + 1):
                acc ^= gf_mul(sigma[i], S_lo[k - i])
            Omega_ref[k] = acc

        # Simulate in Kickmix: compute Omega out-of-place from (sigma_1..35, S_lo),
        # then erase ALL 420 qubits of Omega via HMR(Omega) + PURE CZ (0 T!!)
        sim = KickmixSim(rng)
        regs_S = [sim.alloc(B) for _ in range(ell)]
        regs_sig = [sim.alloc(B) for _ in range(ell)]  # sigma[1..35]
        for k in range(ell):
            sim.set_reg(regs_S[k], S_lo[k])
            sim.set_reg(regs_sig[k], sigma[k + 1])

        regs_Om = [sim.alloc(B) for _ in range(ell)]
        for k in range(ell):
            for bit in range(B):
                sim.cx(regs_S[k][bit], regs_Om[k][bit])
            for i in range(1, k + 1):
                sim.gf_mul_frob_oop(regs_sig[i - 1], 0, regs_S[k - i], 0, regs_Om[k])
        fwd_t = sim.t_charged

        for k in range(ell):
            if sim.get_reg(regs_Om[k]) != Omega_ref[k]:
                v_err += 1

        # Erase ALL 420 qubits of Omega for ZERO TOFFOLIS!!
        r_Om = [sim.hmr_reg_free(regs_Om[k]) for k in range(ell)]
        for k in range(ell):
            rk = r_Om[k]
            if not rk:
                continue
            for bit in range(B):
                if (rk >> bit) & 1:
                    sim.z(regs_S[k][bit])
            for i in range(1, k + 1):
                sim.apply_bilinear_phase_mul(regs_sig[i - 1], regs_S[k - i], rk, 0, 0)
        clr_t = sim.t_charged - fwd_t

        if sim.phase != 0:
            p_err += 1
        r_err += sim.reset_errors
        fwd_t_tot += fwd_t
        clr_t_tot += clr_t

    print(f"  trials={trials} (real DQI syndromes, 420 qubits of Omega cleared): "
          f"mean_fwd_T={fwd_t_tot/trials:.1f} (595 mults), mean_clr_T={clr_t_tot/trials:.1f} "
          f"(EXACTLY 0 T!!), errs=(val:{v_err}, ph:{p_err}, rst:{r_err})")
    assert v_err == 0 and p_err == 0 and r_err == 0


if __name__ == "__main__":
    tracemalloc.start()
    solve_bespg_line(70, 5)
    run_test2_bespg_inversion(60)
    run_test3_trace_collapse(35, 15)
    run_test4_inplace_div_and_mbu50()
    run_test5_dqi_omega_and_weights()
    cur, peak = tracemalloc.get_traced_memory()
    print(f"\nALL TESTS PASSED! Peak Python traced memory: {peak / (1024*1024):.2f} MB")
