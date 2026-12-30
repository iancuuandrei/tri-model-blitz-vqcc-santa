# SPDX-License-Identifier: Apache-2.0
"""Prototype and verify exact Q35 gate-level LIFT + RECOVER on the 6+2 interface ((U>>1) mod 256).

Interface on entry to LIFT (35 qubits total):
  - L[0..5]:      ((U >> 1) mod 64) = U[1..6]         (6 wires, preserved)
  - carry[0..1]:  (((U >> 1) >> 6) mod 4) = U[7..8]   (2 wires, preserved)
  - T[0..13]:     signed 14-bit T_old = P >> 6        (14 wires; T[0] preserved as U[0], T[1] erased to |0>,
                                                       T[2..13] updated in place to T_new[2..13] = U[9..20])
  - v[0..5]:      divisor bits (6 wires, occupied & untouched)
  - k[0..2]:      saturated scale bits (3 wires, occupied & untouched)
  - free:         4 clean |0> wires on entry -> 5 clean |0> wires on exit (T[1] freed!)

Exit wire order for U (21-bit signed):
  U = [T[0]] + L[0..5] + carry[0..1] + T[2..13]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(COUNCIL / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "neon58_short"))

import core
from core import ONE
from logic import evaluate
from short_audit import formula

# =============================================================================
# LINEAR-MASK & MAJORITY PRIMITIVES ON core.Tape
# =============================================================================
# Represent any affine Boolean function over qubits 0..34 plus constant 1
# as a Python int bitmask: bit q (0..34) = qubit q, bit 35 = constant 1.
CONST = 1 << 35
WIRES_35 = list(range(35))

def wbit(q):
    return 1 << q

def mask_vars(m):
    """Sorted list of qubit indices in affine bitmask m."""
    return [q for q in range(35) if (m >> q) & 1]

def apply_lin(c, target, mask, cond=None):
    """XOR affine function `mask` into `target` (target must not be in mask)."""
    assert not ((mask >> target) & 1)
    if mask & CONST:
        c.x(target, cond)
    for q in mask_vars(mask):
        c.cx(q, target, cond)

def pay_lin(c, mask, cond):
    """Apply phase (-1)^(cond * mask)."""
    if mask & CONST:
        c.neg(cond)
    for q in mask_vars(mask):
        c.z(q, cond)

def _eval_pair(c, mA, mB, fn, cond=None):
    """Evaluate 2-input gate `fn(x, y)` on two affine forms mA, mB (without constant terms handled outside).
    Handles constant bits in mA, mB by wrapping X gates around the carriers.
    Note: mA and mB must be non-constant and linearly independent (or mA==mB handled specially).
    """
    cA = bool(mA & CONST)
    cB = bool(mB & CONST)
    vA = set(mask_vars(mA))
    vB = set(mask_vars(mB))
    assert vA and vB and vA != vB, (vA, vB)
    # Pick distinct carriers i in vA, j in vB!
    if vA - vB:
        i = min(vA - vB)
        j = min(vB)
    else:
        j = min(vB - vA)
        i = min(vA)
    seq = [(q, i) for q in sorted(vA - {i})] + [(q, j) for q in sorted(vB - {j})]
    for u, v in seq:
        c.cx(u, v)
    if cA: c.x(i)
    if cB: c.x(j)
    fn(i, j)
    if cB: c.x(j)
    if cA: c.x(i)
    for u, v in reversed(seq):
        c.cx(u, v)

def compute_prod(c, mA, mB, out=None, cond=None):
    """Compute (mA & mB) into zero wire `out` (allocating if None). Returns out."""
    if out is None:
        out = c.alloc()[0]
    if cond is None:
        _eval_pair(c, mA, mB, lambda x, y: c.and_compute(x, y, out))
    else:
        _eval_pair(c, mA, mB, lambda x, y: c.cand_compute(x, y, out, cond))
    return out

def erase_prod(c, mA, mB, out, free=True, cond=None):
    """Erase zero-initialized product (mA & mB) from wire `out` (0 ANDs)."""
    if cond is None:
        _eval_pair(c, mA, mB, lambda x, y: c.and_erase(x, y, out, free=False))
    else:
        _eval_pair(c, mA, mB, lambda x, y: c.cand_erase(x, y, out, cond))
    if free:
        c.free_([out])

def pay_prod(c, mA, mB, cond):
    """Apply phase (-1)^(cond * mA * mB) (0 ANDs, just 1 CZ!)."""
    _eval_pair(c, mA, mB, lambda x, y: c.cz(x, y, cond))

def compute_maj(c, a, b, d, out=None, cond=None):
    """Compute maj(a, b, d) = d ^ ((a ^ d) & (b ^ d)) into zero wire `out` (1 AND)."""
    if out is None:
        out = c.alloc()[0]
    compute_prod(c, a ^ d, b ^ d, out, cond=cond)
    apply_lin(c, out, d, cond=cond)
    return out

def erase_maj(c, a, b, d, out, free=True, cond=None):
    """Erase maj(a, b, d) from wire `out` (0 ANDs)."""
    apply_lin(c, out, d, cond=cond)
    erase_prod(c, a ^ d, b ^ d, out, free=free, cond=cond)

def pay_maj(c, a, b, d, cond):
    """Apply phase (-1)^(cond * maj(a, b, d)) (0 ANDs!)."""
    pay_lin(c, d, cond)
    pay_prod(c, a ^ d, b ^ d, cond)

def pay_prod3(c, mA, mB, mC, cond):
    """Apply phase (-1)^(cond * mA * mB * mC) using 1 CCZ (0.5 expected ANDs, ZERO clean wires!)."""
    cA, cB, cC = bool(mA & CONST), bool(mB & CONST), bool(mC & CONST)
    vA, vB, vC = set(mask_vars(mA)), set(mask_vars(mB)), set(mask_vars(mC))
    # Find 3 distinct carriers (i in vA, j in vB, k in vC) such that row reduction puts
    # mA on i, mB on j, mC on k without destroying earlier ones!
    # Put matrix rows [mA, mB, mC] into echelon-like carriers: pick pivots via Gaussian elimination!
    # Specifically, find 3 columns (p0, p1, p2) where the 3x3 submatrix is invertible over GF(2),
    # OR even simpler: choose (i, j, k) with i in vA, j in vB\{i}, k in vC\{i,j} where
    # i not in vB|vC? Not always possible; just do general triangular ordering!
    # If we build carrier 1 on q0 (using wires in vA), then carrier 2 on q1 (must not use q0 as source if q0 changed!),
    # Wait: if we apply sequence of CXs to form mA on q0, mB on q1, mC on q2:
    # We just need q0 in vA, q1 in vB, q2 in vC all distinct, AND:
    #   - form mC on q2 FIRST if q2 not in vA|vB? No, general: just pick 3 distinct pivots (q0, q1, q2)
    #     such that the 3x3 matrix M[r, c] = bit q_c of m_r is invertible!
    #     Actually simpler: if we form m_r on q_r using ONLY non-pivot wires first, then apply the
    #     3x3 invertible linear map on (q0, q1, q2) using CXs!
    all_v = sorted(vA | vB | vC)
    # Find 3 pivots in all_v with invertible 3x3 submatrix
    rows = [mA & ~CONST, mB & ~CONST, mC & ~CONST]
    # Gaussian elimination on columns to find 3 linearly independent columns
    pivs = []
    # Build column vectors (3-bit ints)
    basis = {}
    for q in all_v:
        col = (((rows[0] >> q) & 1) | (((rows[1] >> q) & 1) << 1) | (((rows[2] >> q) & 1) << 2))
        x = col
        while x:
            b = x.bit_length() - 1
            if b not in basis:
                basis[b] = x
                pivs.append(q)
                break
            x ^= basis[b]
        if len(pivs) == 3:
            break
    assert len(pivs) == 3, "mA, mB, mC not linearly independent!"
    # Now on qubits pivs = [p0, p1, p2], currently each holds e_0, e_1, e_2.
    # Step 1: transform (p0, p1, p2) -> M_3x3 * (p0, p1, p2) using elementary CX ops!
    # Let cur[r] be current 3-bit value on p_r (starts as 1<<r). Target is tgt[r] = row r restricted to pivs.
    tgt = [(((rows[r] >> pivs[0]) & 1) | (((rows[r] >> pivs[1]) & 1) << 1) | (((rows[r] >> pivs[2]) & 1) << 2)) for r in range(3)]
    # Factor tgt = product of CX/SWAP from identity:
    # Actually invert tgt -> I using row ops, then reverse the ops!
    mat = tgt[:]
    inv_ops = []
    for col in range(3):
        piv_r = next(r for r in range(col, 3) if (mat[r] >> col) & 1)
        if piv_r != col:
            mat[col], mat[piv_r] = mat[piv_r], mat[col]
            inv_ops.append(("SWAP", pivs[col], pivs[piv_r]))
        for r in range(3):
            if r != col and ((mat[r] >> col) & 1):
                mat[r] ^= mat[col]
                inv_ops.append(("CX", pivs[col], pivs[r]))
    # Applying reversed(inv_ops) maps I -> tgt!
    fwd_ops = list(reversed(inv_ops))
    # Step 2: XOR all non-pivot variables of row r into pivs[r]!
    piv_set = set(pivs)
    non_piv_ops = []
    for r in range(3):
        for q in sorted(mask_vars(rows[r])):
            if q not in piv_set:
                non_piv_ops.append(("CX", q, pivs[r]))
    seq = fwd_ops + non_piv_ops
    def run_seq(ops):
        for op in ops:
            if op[0] == "CX": c.cx(op[1], op[2])
            else: c.swap(op[1], op[2])
    run_seq(seq)
    if cA: c.x(pivs[0])
    if cB: c.x(pivs[1])
    if cC: c.x(pivs[2])
    c.ccz(pivs[0], pivs[1], pivs[2], cond)
    if cC: c.x(pivs[2])
    if cB: c.x(pivs[1])
    if cA: c.x(pivs[0])
    run_seq(list(reversed(seq)))

# =============================================================================
# TEST CLEAN ZERO-DEBT 6-BIT / 7-BIT ADDER HELPER
# =============================================================================
def zero_debt_add(c, src, tgt, cin=None):
    """Add `src + cin` into `tgt` with ZERO unpaid HMR debts (exact clean uncompute via NW.game_add)."""
    n = len(tgt)
    src = (list(src) + [None] * n)[:n]
    L = max(0, n - 2 - core.NW.free_prefix(src, n, cin))
    C = len(c.free)
    if L == 0:
        core.NW.fwd(c, src, tgt, cin)
    elif core.NW.plan(L, C)[0] is not None:
        core.NW.game_add(c, src, tgt, cin, {}, C)
    else:
        core.NW.hybrid_add(c, src, tgt, cin, {}, C)

def zero_debt_sub_plus1(c, src, tgt, cin=None):
    """Compute tgt -= (src + cin + 1) mod 2^n with ZERO unpaid HMR debts: flip(tgt), add, flip(tgt)."""
    c.flip(tgt)
    zero_debt_add(c, src, tgt, cin)
    c.flip(tgt)

# =============================================================================
# TEST 1: VERIFY c_into_256_q (S_lo_q >> 8, 3 bits) COMPUTE + CLEAN UNCOMPUTE!
# =============================================================================
def test_s_lo_q():
    """Build a small Tape test for computing c_into_256_q (3 bits) cleanly in 4 clean wires!"""
    # Let's check exact wires:
    # A6 on wires 7..12 (folded with s=13), T[0]=0, T[1]=1 (holds q_lo[1]), carry[0]=20, carry[1]=21
    # Clean wires: 31, 32, 33, 34 (4 wires)
    t_all, sq, c3 = formula(0)
    H = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    db = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p_u = np.unique(db["p"].astype(np.int64))
    T = p_u >> 6; L = p_u & 63
    h = H[T + 8192]; q = (L + h) >> 6; T_new = T + q
    s_v = (T < 0).astype(np.int64); M = np.where(T < 0, ~T, T); A6 = M >> 7
    q_lo = q & 3
    a_v = [(A6 >> i) & 1 for i in range(6)]
    col4 = (1 - (a_v[0]^a_v[4])) + (1 - (a_v[1]^a_v[3])) + (1 - s_v) + 1
    col5 = (1 - (a_v[0]^a_v[5])) + (1 - (a_v[1]^a_v[4])) + (1 - (a_v[2]^a_v[3])) + (1 - s_v)
    col6 = a_v[0] + (1 - (a_v[1]^a_v[5])) + (1 - (a_v[2]^a_v[4])) + (1 - (q_lo & 1))
    col7 = a_v[1] + (1 - (a_v[2]^a_v[5])) + (1 - (a_v[3]^a_v[4])) + (1 - ((q_lo >> 1) & 1)) + 1
    expect_c = (16*col4 + 32*col5 + 64*col6 + 128*col7) >> 8

    # Build Tape!
    c = core.Tape(35)
    c.reclaim(range(22, 31))  # leave 4 clean wires: 31, 32, 33, 34
    assert len(c.free) == 4
    c.tag("S_LO_Q")

    # Wire masks for A6[i] = T[7+i] ^ T[13] (no need to fold T in place — affine masks handle it for 0 ANDs!)
    ms = wbit(13)
    ma = [wbit(7 + i) ^ ms for i in range(6)]
    m_q0 = wbit(0) ^ wbit(20)  # T[0] ^ carry[0]
    m_q1 = wbit(1)             # T[1] holds q_lo[1]

    # Col 4: ~(0^4), ~(1^3), ~s, +1
    b4_0 = CONST ^ ma[0] ^ ma[4]
    b4_1 = CONST ^ ma[1] ^ ma[3]
    b4_2 = CONST ^ ms
    x16 = b4_0 ^ b4_1 ^ b4_2
    m16 = compute_maj(c, b4_0, b4_1, b4_2)  # 1 AND -> 1 wire live

    # Col 5: ~(0^5), ~(1^4), ~(2^3), ~s, x16, m16
    b5_0 = CONST ^ ma[0] ^ ma[5]
    b5_1 = CONST ^ ma[1] ^ ma[4]
    b5_2 = CONST ^ ma[2] ^ ma[3]
    b5_3 = CONST ^ ms
    s5_1 = b5_0 ^ b5_1 ^ b5_2
    s5_2 = s5_1 ^ b5_3 ^ x16
    c1 = compute_maj(c, b5_0, b5_1, b5_2)   # 1 AND -> 2 live
    c2 = compute_maj(c, s5_1, b5_3, x16)    # 1 AND -> 3 live
    c3w = compute_prod(c, s5_2, wbit(m16))  # 1 AND -> 4 live
    erase_maj(c, b4_0, b4_1, b4_2, m16)     # 0 AND -> 3 live (c1, c2, c3w)!

    # Compress (c1, c2, c3w) -> v5_0 = c1^c2^c3w (on c1), v5_1 = maj(c1,c2,c3w) (new wire)
    v5_1 = compute_maj(c, wbit(c1), wbit(c2), wbit(c3w))  # 1 AND -> 4 live
    c.cx(c2, c1); c.cx(c3w, c1)
    v5_0 = c1
    erase_maj(c, s5_1, b5_3, x16, c2)       # 0 AND -> 3 live (v5_0, v5_1, c3w)
    # Erase c3w = s5_2 & m16 = s5_2 & (b4_2 ^ ((b4_0^b4_2)&(b4_1^b4_2))) via HMR + CZ + CCZ (0.5 ANDs!)
    mc3 = c.hmr(c3w); c.free_([c3w])
    pay_prod(c, s5_2, b4_2, mc3)
    pay_prod3(c, s5_2, b4_0 ^ b4_2, b4_1 ^ b4_2, mc3)
    # Now 2 live: v5_0 (wt 64), v5_1 (wt 128)! 2 FREE!

    # Col 6: a0, ~(1^5), ~(2^4), ~q0, v5_0 -> d1, d2 (wt 128)
    b6_0 = ma[0]
    b6_1 = CONST ^ ma[1] ^ ma[5]
    b6_2 = CONST ^ ma[2] ^ ma[4]
    b6_3 = CONST ^ m_q0
    s6_1 = b6_0 ^ b6_1 ^ b6_2
    d1 = compute_maj(c, b6_0, b6_1, b6_2)     # 1 AND -> 3 live (v5_0, v5_1, d1)
    d2 = compute_maj(c, s6_1, b6_3, wbit(v5_0))  # 1 AND -> 4 live (v5_0, v5_1, d1, d2)

    # Erase v5_0 = c1 ^ c2 ^ c3w via HMR + CZ(c1) + CZ(c2) + (CZ + CCZ for c3w)! (0.5 ANDs!)
    mv0 = c.hmr(v5_0); c.free_([v5_0])
    pay_maj(c, b5_0, b5_1, b5_2, mv0)
    pay_maj(c, s5_1, b5_3, x16, mv0)
    pay_prod(c, s5_2, b4_2, mv0)
    pay_prod3(c, s5_2, b4_0 ^ b4_2, b4_1 ^ b4_2, mv0)
    # Now 3 live: v5_1, d1, d2 (all at wt 128!). 1 FREE!

    # Compress (v5_1, d1, d2) -> u0 = v5_1^d1^d2 (wt 128, on v5_1), u1 = maj(v5_1, d1, d2) (wt 256, new wire)!
    u1 = compute_maj(c, wbit(v5_1), wbit(d1), wbit(d2))  # 1 AND -> 4 live!
    c.cx(d1, v5_1); c.cx(d2, v5_1)
    u0 = v5_1
    erase_maj(c, b6_0, b6_1, b6_2, d1)        # 0 AND -> 3 live (u0, u1, d2)!

    # Erase d2 = maj(s6_1, b6_3, v5_0) = b6_3 ^ ((s6_1^b6_3) & (v5_0^b6_3)) via HMR!
    # Wait: (s6_1^b6_3) & (v5_0^b6_3) = (s6_1^b6_3)&b6_3 ^ (s6_1^b6_3)&v5_0.
    # Here v5_0 = c1 ^ c2 ^ (s5_2 & m16):
    #   L = s6_1 ^ b6_3:
    #   L * c1 = L * b5_2 ^ L * (b5_0^b5_2)*(b5_1^b5_2) -> CZ + CCZ (0.5 ANDs!)
    #   L * c2 = L * x16  ^ L * (s5_1^x16)*(b5_3^x16)  -> CZ + CCZ (0.5 ANDs!)
    #   L * s5_2 * m16: compute m16 under cond md2 (0.5 ANDs), then CCZ(L, s5_2, m16, md2) (0.5 ANDs), erase m16 (0)!
    md2 = c.hmr(d2); c.free_([d2])
    pay_lin(c, b6_3, md2)
    L6 = s6_1 ^ b6_3
    pay_prod(c, L6, b6_3, md2)
    # L6 * c1:
    pay_prod(c, L6, b5_2, md2)
    pay_prod3(c, L6, b5_0 ^ b5_2, b5_1 ^ b5_2, md2)
    # L6 * c2:
    pay_prod(c, L6, x16, md2)
    pay_prod3(c, L6, s5_1 ^ x16, b5_3 ^ x16, md2)
    # L6 * s5_2 * m16:
    tmp_m16 = compute_maj(c, b4_0, b4_1, b4_2, cond=md2)
    pay_prod3(c, L6, s5_2, wbit(tmp_m16), md2)
    erase_maj(c, b4_0, b4_1, b4_2, tmp_m16, cond=md2)
    # Now 2 live: u0 (wt 128), u1 (wt 256)! 2 FREE!

    # Col 7: a1, ~(2^5), ~(3^4), ~q1, +1, u0 -> 3 carries at wt 256 + u1 (at wt 256) = 4 bits at wt 256!
    b7_0 = ma[1]
    b7_1 = CONST ^ ma[2] ^ ma[5]
    b7_2 = CONST ^ ma[3] ^ ma[4]
    b7_3 = CONST ^ m_q1
    s7_1 = b7_0 ^ b7_1 ^ b7_2
    s7_2 = s7_1 ^ b7_3 ^ wbit(u0)  # + const 1 at wt 128 => FREE carry s7_2 at wt 256!!
    e1 = compute_maj(c, b7_0, b7_1, b7_2)           # 1 AND -> 3 live (u0, u1, e1)
    e2 = compute_maj(c, s7_1, b7_3, wbit(u0))       # 1 AND -> 4 live (u0, u1, e1, e2)

    # Now c_into_256_q = u1 + e1 + e2 + s7_2 (4 bits: 0..4)!
    # Check it directly on K.Sim over a batch of 65536 legal inputs!
    print(f"Built S_lo_q compressor! peak={c.peak}, exp_ANDs={c.toffolis_exp()}, live_free={len(c.free)}")
    # Test on first 65536 legal P!
    sl = slice(0, 65536)
    sim = core.K.Sim(len(p_u[sl]), 35, seed=123)
    sim.set_word(range(14), T[sl])
    sim.set_word([20, 21], T_new[sl] & 3)
    # Set T[1] to q_lo[1]
    sim.q[1] = ((q_lo[sl] >> 1) & 1).astype(bool)
    sim.run(c.ops)
    # Check sum of (u1, e1, e2, s7_2)!
    def eval_mask(m):
        v = np.full(sim.n, bool(m & CONST), dtype=bool)
        for q_w in mask_vars(m):
            v ^= sim.q[q_w]
        return v.astype(np.int64)
    got = sim.q[u1].astype(np.int64) + sim.q[e1].astype(np.int64) + sim.q[e2].astype(np.int64) + eval_mask(s7_2)
    assert np.array_equal(got, expect_c[sl]), f"mismatch count={np.sum(got != expect_c[sl])}"
    print("EXACT VALUE VERIFIED ON 65536 LEGAL P! (sign checks come when we test full roundtrip!)")

if __name__ == "__main__":
    test_s_lo_q()
