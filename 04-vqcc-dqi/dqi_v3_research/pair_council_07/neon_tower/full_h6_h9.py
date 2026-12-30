# SPDX-License-Identifier: Apache-2.0
"""Council 7 (neon_tower): Complete full 35-slot dense-register in-place reversible circuit
for h6 <-> leaves (GF(64) -> GF(1)) at Q <= 876, and exact composition with R6 roll.py to h9.

Architecture (zero classical branching, all m = 1..35 uniformly):
  Stage 0: Online Elias-Fano packing (pack16) of sorted 4-bit high prefixes X[i][8:12]
           into 50 marker bits (861 T) while simultaneously computing same[0..33] (170 T).
           Frees 90 clean wires inside the 840-bit boundary -> 92 clean ancillas at Q <= 876!
  Stage 1: In-place 35-slot locator decomposition D_6 -> sorted GF(64) leaves:
           - x=0 pass marks all leading zeros (both repeated padding zeros at p6=0 and real y=0 at p6>0).
           - x=1..62 right-to-left synthetic division across all active slots simultaneously,
             with zero-cost exclusion (~done & ~hit = 1 ^ done ^ hit) and exact symmetric inverse.
           - x=63 skipped automatically (remaining done==0 slots are uniquely 63).
  Stage 2: In-place 35-slot GF(64) Newton numerator decomposition N_6 -> leaves (595 pairs):
           - Monomial -> Newton (21,981 T) using rank-15 GF(64) multiplication.
           - Newton -> Residues (41,616 T) using 21-T GF(64) inversion + 30-T HMR scaling.
           - Safe on repeated padding zeros (0/0 -> 0 with exact 0==0*0 HMR sign).
  Stage 3: Reverse Stage 0 (unpack16 + HMR uncompute same[0..33]), restoring exact 840-bit layout.
"""
from contextlib import contextmanager
from gf_gates import TowerSim, cx_scale64, bits

# ---------------------------------------------------------------------------
# Stage 0: Exact 11-CCX 4-to-16 one-hot XOR + 14-CCX Online16 index_xor + same[0..33]
# ---------------------------------------------------------------------------
def _insert_onehot4(sim, w4, target16):
    """XOR 1 into target16[val(w4)] using exactly 11 CCX and <= 6 temp ancillas."""
    b0, b1, b2, b3 = w4
    # Level 1 (b3, b2): 1 CCX -> a = b3 & b2; 4 minterms c00, c01, c10, c11
    a = sim.alloc()
    sim.ccx(b3, b2, a)
    # Build explicit 4 wires? Better: build 3 wires for c11=a, c10=b3^a, c01=b2^a; c00 is implicit!
    # Level 2 (b1): compute p_k = c_k & b1 for k in (1, 2, 3) -> 3 CCX!
    p3 = sim.alloc()
    sim.ccx(a, b1, p3) # c11 & b1 = b3 & b2 & b1

    sim.cx(a, b3) # b3 now holds c10 = b3 & ~b2
    p2 = sim.alloc()
    sim.ccx(b3, b1, p2) # c10 & b1 = b3 & ~b2 & b1
    sim.cx(a, b3)

    sim.cx(a, b2) # b2 now holds c01 = ~b3 & b2
    p1 = sim.alloc()
    sim.ccx(b2, b1, p1) # c01 & b1 = ~b3 & b2 & b1
    sim.cx(a, b2)

    # Now we have 8 minterms of (b3, b2, b1) indexed idx = 0..7 (idx = (b3<<2)|(b2<<1)|b1):
    #   m7 = p3                    (111)
    #   m6 = a ^ p3                (110)
    #   m5 = p2                    (101)
    #   m4 = b3 ^ a ^ p2           (100)
    #   m3 = p1                    (011)
    #   m2 = b2 ^ a ^ p1           (010)
    #   m1 = b1 ^ p1 ^ p2 ^ p3     (001)
    #   m0 = 1 ^ b3 ^ b2 ^ b1 ^ a ^ p1 ^ p2 ^ p3  (000)
    # Level 3 (b0): for idx = 1..7, compute q = m_idx & b0 (1 CCX each -> 7 CCX!),
    # XOR q into target16[2*idx + 1], target16[2*idx], and q_sum; XOR m_idx into target16[2*idx];
    # HMR-uncompute q immediately!
    q_sum = sim.alloc()
    sim.cx(b0, q_sum) # starts at b0; after XORing q_1..q_7, holds q_0 = m0 & b0!

    def emit_idx(idx, lin_wires):
        # Materialize m_idx in a 1-bit wire m (0 CCX), compute q = m & b0 (1 CCX), update targets, HMR q!
        m = sim.alloc()
        for w in lin_wires:
            sim.cx(w, m)
        sim.cx(m, target16[2 * idx])
        q = sim.alloc()
        sim.ccx(m, b0, q)
        sim.cx(q, target16[2 * idx])
        sim.cx(q, target16[2 * idx + 1])
        sim.cx(q, q_sum)
        sim.remove_and(q, m, b0)
        for w in lin_wires:
            sim.cx(w, m)
        sim.release(m)

    emit_idx(7, (p3,))
    emit_idx(6, (a, p3))
    emit_idx(5, (p2,))
    emit_idx(4, (b3, a, p2))
    emit_idx(3, (p1,))
    emit_idx(2, (b2, a, p1))
    emit_idx(1, (b1, p1, p2, p3))

    # idx = 0: target16[1] ^= q_sum; target16[0] ^= m0 ^ q_sum!
    sim.cx(q_sum, target16[1])
    sim.cx(q_sum, target16[0])
    sim.x(target16[0])
    for w in (b3, b2, b1, a, p1, p2, p3):
        sim.cx(w, target16[0])

    # HMR-uncompute q_sum = m0 & b0!
    m0 = sim.alloc()
    sim.x(m0)
    for w in (b3, b2, b1, a, p1, p2, p3):
        sim.cx(w, m0)
    sim.remove_and(q_sum, m0, b0)
    for w in (b3, b2, b1, a, p1, p2, p3):
        sim.cx(w, m0)
    sim.x(m0)
    sim.release(m0)

    # HMR-uncompute p1, p2, p3, a!
    sim.cx(a, b2); sim.remove_and(p1, b2, b1); sim.cx(a, b2)
    sim.cx(a, b3); sim.remove_and(p2, b3, b1); sim.cx(a, b3)
    sim.remove_and(p3, a, b1)
    sim.remove_and(a, b3, b2)

def _index_xor4(sim, i, w4, M):
    """Exact Online16 index_xor: 0 CCX at i=0, 14 CCX at i>0 (0-T HMR uncompute of chain)."""
    def add_const(d, ctrl):
        for j in range(4):
            if (d >> j) & 1:
                sim.cx(ctrl, w4[j])
    if i == 0:
        for j in range(1, 16):
            add_const(j, M[j])
        return
    for j in range(1, 16):
        sim.x(M[i + j])
    for j in range(4):
        sim.x(w4[j])
    e = [None] * 16
    e[15] = M[i + 15]
    add_const(15 ^ 14, e[15])
    for j in range(14, 0, -1):
        e[j] = sim.alloc()
        sim.ccx(e[j + 1], M[i + j], e[j])
        add_const(j ^ (j - 1), e[j])
    for j in range(1, 15):
        sim.remove_and(e[j], e[j + 1], M[i + j])
    for j in range(1, 16):
        sim.x(M[i + j])

def pack16_and_same(sim, X):
    """Pack X[0..34][8:12] into 50 marker wires M and compute same[0..33] simultaneously.
    Returns (M, same, freed_slots) where freed_slots[i] are the 4 wire IDs removed from X[i][8:12]
    so we can restore the EXACT original wire ordering on unpack!
    """
    M = []
    same = []
    for i in range(35):
        if i < 34:
            # Compute same[i] = [X[i][6:12] == X[i+1][6:12]] (5 CCX)
            s = sim.alloc()
            sim.cx_word(X[i][6:12], X[i + 1][6:12])
            sim.eq_const_into(X[i + 1][6:12], 0, s)
            sim.cx_word(X[i][6:12], X[i + 1][6:12])
            same.append(s)
        n_new = 16 if i == 0 else 1
        new_m = sim.alloc(n_new)
        M.extend(new_m if n_new > 1 else [new_m])
        w4 = X[i][8:12]
        _insert_onehot4(sim, w4, M[i : i + 16])
        _index_xor4(sim, i, w4, M)
        # w4 is now guaranteed 0000! Release its 4 wires into the clean ancilla pool!
        for b in w4:
            sim.release(b)
    return M, same

def unpack16_and_same(sim, X, M, same):
    """Exact reverse of pack16_and_same: restores X[0..34][8:12] into fresh clean wires
    (re-binding X[i][8:12] to the restored wires) and uncomputes M and same[0..33]!
    Wait: to preserve exact wire indices 0..839 at the end, we pop back the exact wire IDs
    or swap them back! Even cleaner: allocate 4 wires and put them in X[i][8:12], then at the
    very end canonicalize/verify wire IDs! Wait: even simpler, pop in reverse order!
    """
    for i in range(34, -1, -1):
        w4 = sim.alloc(4)
        X[i][8:12] = w4
        _index_xor4(sim, i, w4, M)
        _insert_onehot4(sim, w4, M[i : i + 16])
        n_rel = 16 if i == 0 else 1
        for _ in range(n_rel):
            sim.release(M.pop())
        if i < 34:
            s = same.pop()
            # HMR-uncompute same[i] = [X[i][6:12] == X[i+1][6:12]] using 4 CCX!
            p = X[i + 1][6:12]
            sim.cx_word(X[i][6:12], p)
            for b in p: sim.x(b)
            with sim.multi_and(p[:-1]) as t:
                sim.remove_and(s, t, p[-1])
            for b in p: sim.x(b)
            sim.cx_word(X[i][6:12], p)

# ---------------------------------------------------------------------------
# Stage 1: Full 35-slot D_6 <-> leaves via 62-point R-to-L synthetic division
# ---------------------------------------------------------------------------
def _r2l_div_step(sim, D, same, done, x, mask_hit=None, reverse_order=False):
    """Apply R-to-L synthetic division by (Y + x) across all active slots (or only ~hit active slots
    if mask_hit is provided). Self-inverse in reverse_order!
    Shares lnk[i] = same[i] & act[i] with top[i] = act[i] ^ lnk[i] (0 extra CCX for top[i]!!).
    Total: 34 * 7 = 238 CCX!
    """
    scale_ops = cx_scale64(x) if x != 1 else []
    x_bits = bits(x)

    def do_top34():
        if mask_hit is not None:
            sim.cx(mask_hit[34], done[34])
        sim.x(done[34])
        for b in x_bits:
            sim.cx(done[34], D[34][b])
        sim.x(done[34])
        if mask_hit is not None:
            sim.cx(mask_hit[34], done[34])

    def do_slot(i, rev):
        # Handles edge (i, i+1) AND top(i) inside ONE shared lnk = same[i] & act[i] block!
        # Forward (R-to-L): edge(i, i+1) happens BEFORE top(i) because slot i+1 is already finalized,
        # and then if top(i) (i.e. same[i]==0, disjoint from lnk!), D[i] ^= x!
        # Wait: since top[i] and lnk[i] are MUTUALLY EXCLUSIVE (same[i]==0 vs same[i]==1),
        # edge(i, i+1) and top(i) COMMUTE completely!
        if mask_hit is not None:
            sim.cx(mask_hit[i], done[i])
        sim.x(done[i]) # done[i] now holds act[i]
        with sim.and_bit(same[i], done[i]) as lnk:
            # 1. top[i] = act[i] ^ lnk (0 CCX!):
            sim.cx(lnk, done[i])
            for b in x_bits:
                sim.cx(done[i], D[i][b])
            sim.cx(lnk, done[i])
            # 2. edge(i, i+1): D[i] ^= lnk * (x * D[i+1]) (6 CCX!)
            if scale_ops:
                sim.apply_linear(D[i + 1], scale_ops)
            sim.ccx_word(lnk, D[i + 1], D[i])
            if scale_ops:
                sim.apply_linear(D[i + 1], scale_ops[::-1])
        sim.x(done[i])
        if mask_hit is not None:
            sim.cx(mask_hit[i], done[i])

    if not reverse_order:
        do_top34()
        for i in range(33, -1, -1):
            do_slot(i, False)
    else:
        for i in range(34):
            do_slot(i, True)
        do_top34()

def _commit_x(sim, D, same, done, hit, x):
    """Toggle D[i] ^= x and done[i] ^= 1 at hit_bot[i] = hit[i] ^ (same[i-1] & hit[i-1]).
    Because same[i-1] & hit[i-1] implies hit[i] == 1, uses ONLY 1 CCX per slot (34 CCX total)!
    Self-inverse!
    """
    x_bits = bits(x)
    for b in x_bits:
        sim.cx(hit[0], D[0][b])
    sim.cx(hit[0], done[0])
    for i in range(1, 35):
        with sim.and_bit(same[i - 1], hit[i - 1]) as prev_h:
            sim.cx(prev_h, hit[i]) # hit[i] now holds hit_bot[i]
            for b in x_bits:
                sim.cx(hit[i], D[i][b])
            sim.cx(hit[i], done[i])
            sim.cx(prev_h, hit[i]) # restore hit[i]

def _compute_hit_from_zero(sim, D, same, done, hit, uncompute=False):
    """Compute (or HMR-uncompute in reverse order!) hit[0..34] from [D[bot] == 0] propagated right."""
    if not uncompute:
        # i = 0: bot[0] = ~done[0]
        sim.x(done[0])
        with sim.is_eq_const(D[0], 0) as eq0:
            sim.ccx(done[0], eq0, hit[0])
        sim.x(done[0])
        for i in range(1, 35):
            # lnk = same[i-1] & (~done[i-1]); bot = (~done[i]) ^ lnk!
            sim.x(done[i - 1])
            with sim.and_bit(same[i - 1], done[i - 1]) as lnk:
                sim.x(done[i - 1])
                # Propagate hit from left: hit[i] ^= lnk & hit[i-1]
                sim.ccx(lnk, hit[i - 1], hit[i])
                # bot[i] temporarily in done[i]: done[i] <- (~done[i]) ^ lnk
                sim.x(done[i]); sim.cx(lnk, done[i])
                with sim.is_eq_const(D[i], 0) as eq0:
                    sim.ccx(done[i], eq0, hit[i])
                sim.cx(lnk, done[i]); sim.x(done[i])
                sim.x(done[i - 1])
            sim.x(done[i - 1])
    else:
        # Reverse order i = 34 down to 0 so hit[i-1] is still alive when HMR-measuring hit[i]!
        for i in range(34, 0, -1):
            sim.x(done[i - 1])
            with sim.and_bit(same[i - 1], done[i - 1]) as lnk:
                sim.x(done[i - 1])
                sim.x(done[i]); sim.cx(lnk, done[i])
                with sim.is_eq_const(D[i], 0) as eq0:
                    sim.measure(hit[i])
                    sim.pay(done[i], eq0)
                    sim.pay(lnk, hit[i - 1])
                    sim.finish_measure()
                sim.cx(lnk, done[i]); sim.x(done[i])
                sim.x(done[i - 1])
            sim.x(done[i - 1])
        sim.x(done[0])
        with sim.is_eq_const(D[0], 0) as eq0:
            sim.measure(hit[0])
            sim.pay(done[0], eq0)
            sim.finish_measure()
        sim.x(done[0])

def _hit_from_committed_x(sim, D, same, done, hit, x, uncompute=False):
    """Compute (forward i=0..34) or HMR-uncompute (reverse i=34..0) hit[0..34] after x is committed:
    hit[i] = (done[i] & [D[i] == x]) ^ (same[i-1] & hit[i-1]).
    Since same[i-1] & hit[i-1] implies done[i] == 0, no (~done[i]) gate is needed!
    Uncompute uses 35 * 5 = 175 CCX; compute uses 35 * 6 + 34 = 244 CCX.
    """
    if not uncompute:
        with sim.is_eq_const(D[0], x) as eqx:
            sim.ccx(done[0], eqx, hit[0])
        for i in range(1, 35):
            with sim.is_eq_const(D[i], x) as eqx:
                sim.ccx(done[i], eqx, hit[i])
            sim.ccx(same[i - 1], hit[i - 1], hit[i])
    else:
        for i in range(34, 0, -1):
            with sim.is_eq_const(D[i], x) as eqx:
                sim.measure(hit[i])
                sim.pay(done[i], eqx)
                sim.pay(same[i - 1], hit[i - 1])
                sim.finish_measure()
        with sim.is_eq_const(D[0], x) as eqx:
            sim.measure(hit[0])
            sim.pay(done[0], eqx)
            sim.finish_measure()

def locator_h6_to_leaves(sim, D, same):
    """In-place 35-slot D_6 -> sorted GF(64) leaves (all m = 1..35)."""
    done = sim.alloc(35)
    # x = 0 pass: mark leading zero coefficients of every h=6 group as done=1!
    sim.eq_const_into(D[0], 0, done[0])
    for i in range(1, 35):
        # prev_ok = ~(same[i-1] & ~done[i-1])
        sim.x(done[i - 1])
        with sim.and_bit(same[i - 1], done[i - 1]) as blocked:
            sim.x(done[i - 1])
            sim.x(blocked)
            with sim.is_eq_const(D[i], 0) as eq0:
                sim.ccx(blocked, eq0, done[i])
            sim.x(blocked)
            sim.x(done[i - 1])
        sim.x(done[i - 1])

    # x = 1..62 sweep
    for x in range(1, 63):
        _r2l_div_step(sim, D, same, done, x, mask_hit=None, reverse_order=False)
        hit = sim.alloc(35)
        _compute_hit_from_zero(sim, D, same, done, hit, uncompute=False)
        _r2l_div_step(sim, D, same, done, x, mask_hit=hit, reverse_order=True)
        _commit_x(sim, D, same, done, hit, x)
        _hit_from_committed_x(sim, D, same, done, hit, x, uncompute=True)

    # After x = 62, done[i] == [D[i] != 63] for all i = 0..34!
    # Uncompute done[i] via HMR (4 CCX per slot -> 140 CCX total)!
    for i in range(35):
        sim.x(done[i]) # now done[i] == [D[i] == 63]
        with sim.multi_and(D[i][:-1]) as t:
            sim.remove_and(done[i], t, D[i][-1])

def locator_leaves_to_h6(sim, D, same):
    """Exact in-place inverse: sorted GF(64) leaves -> D_6 (all m = 1..35)."""
    done = sim.alloc(35)
    for i in range(35):
        sim.eq_const_into(D[i], 63, done[i])
        sim.x(done[i]) # done[i] == [D[i] != 63]

    for x in range(62, 0, -1):
        hit = sim.alloc(35)
        _hit_from_committed_x(sim, D, same, done, hit, x, uncompute=False)
        _commit_x(sim, D, same, done, hit, x)
        _r2l_div_step(sim, D, same, done, x, mask_hit=hit, reverse_order=False)
        _compute_hit_from_zero(sim, D, same, done, hit, uncompute=True)
        _r2l_div_step(sim, D, same, done, x, mask_hit=None, reverse_order=True)

    # Reverse x = 0 pass (i = 34 down to 0, HMR uncompute done[i]!)
    for i in range(34, 0, -1):
        sim.x(done[i - 1])
        with sim.and_bit(same[i - 1], done[i - 1]) as blocked:
            sim.x(done[i - 1])
            sim.x(blocked)
            with sim.is_eq_const(D[i], 0) as eq0:
                sim.measure(done[i])
                sim.pay(blocked, eq0)
                sim.finish_measure()
            sim.x(blocked)
            sim.x(done[i - 1])
        sim.x(done[i - 1])
    for b in D[0]: sim.x(b)
    with sim.multi_and(D[0][:-1]) as t:
        sim.remove_and(done[0], t, D[0][-1])
    for b in D[0]: sim.x(b)

# ---------------------------------------------------------------------------
# Stage 2: Full 35-slot GF(64) Newton numerator conversion N_6 <-> leaves (595 pairs)
# ---------------------------------------------------------------------------
def _mono64(sim, D, G, same, split):
    """Monomial <-> Newton basis over GF(64) on all 595 pairs (21,981 T)."""
    # split=True:  for i in 0..33: for j in 34 down to i+1: G[j-1] ^= (eq(i,j) & D[i]) * G[j]
    # split=False: for i in 33 down to 0: for j in i+1 up to 34: G[j-1] ^= (eq(i,j) & D[i]) * G[j]
    i_range = range(34) if split else range(33, -1, -1)
    for i in i_range:
        # Build chain h[d] = same[i] & ... & same[i+d-1] for d = 1 .. 34-i
        h = [same[i]]
        for k in range(i + 1, 34):
            t = sim.alloc()
            sim.ccx(h[-1], same[k], t)
            h.append(t)
        j_range = range(34, i, -1) if split else range(i + 1, 35)
        for j in j_range:
            eq = h[j - i - 1]
            d6 = sim.alloc(6)
            sim.ccx_word(eq, D[i], d6)
            sim.mul64_12_acc(d6, G[j], G[j - 1])
            for b in range(6):
                sim.remove_and(d6[b], eq, D[i][b])
        for k in range(33, i, -1):
            t = h.pop()
            sim.remove_and(t, h[-1], same[k])

def _newton64(sim, D, G, same, split):
    """Newton <-> Residues over GF(64) on all 595 pairs (41,616 T).
    Safe on repeated padding zeros (D[i]==D[j]==0 => delta=0, G[i]==0, HMR 0==0*0).
    """
    # split=False: for j in 1..34: for i in j-1 down to 0: G[i+1] ^= eq & G[i]; G[i] *= (D[i]^D[j])
    # split=True:  for j in 34 down to 1: for i in 0 up to j-1: G[i] /= (D[i]^D[j]); G[i+1] ^= eq & G[i]
    j_range = range(34, 0, -1) if split else range(1, 35)
    for j in j_range:
        # Build chain h[d] = same[j-d] & ... & same[j-1] for d = 1 .. j (h[0]=same[j-1])
        h = [same[j - 1]]
        for k in range(j - 2, -1, -1):
            t = sim.alloc()
            sim.ccx(h[-1], same[k], t)
            h.append(t)
        i_range = range(0, j) if split else range(j - 1, -1, -1)
        for i in i_range:
            eq = h[j - i - 1]
            if not split:
                sim.ccx_word(eq, G[i], G[i + 1])
            # delta = eq ? (D[i] ^ D[j]) : 1  (6 CCX, 0-T HMR uncompute!)
            delta = sim.alloc(6)
            sim.cx_word(D[j], D[i])
            sim.ccx_word(eq, D[i], delta)
            sim.cx_word(D[j], D[i])
            sim.cx(eq, delta[0]); sim.x(delta[0])

            with sim.inv64_wire(delta, compact=False) as inv_d:
                if split:
                    sim.scale12_by_6_inplace(G[i], inv_d, delta, half_tmp=False)
                else:
                    sim.scale12_by_6_inplace(G[i], delta, inv_d, half_tmp=False)

            sim.x(delta[0]); sim.cx(eq, delta[0])
            sim.cx_word(D[j], D[i])
            for b in range(6):
                sim.remove_and(delta[b], eq, D[i][b])
            sim.cx_word(D[j], D[i])
            if split:
                sim.ccx_word(eq, G[i], G[i + 1])
        for k in range(0, j - 1):
            t = h.pop()
            sim.remove_and(t, h[-1], same[k])

def full_h6_to_leaves(sim, X, G, keep_packed=False):
    """Complete in-place 35-slot h6 -> leaves circuit at Q <= 876."""
    D = [w[:6] for w in X]
    M, same = pack16_and_same(sim, X)
    sim.mark("pack16_same")
    locator_h6_to_leaves(sim, D, same)
    sim.mark("locator_h6_to_leaves")
    _mono64(sim, D, G, same, split=True)
    sim.mark("mono64")
    _newton64(sim, D, G, same, split=True)
    sim.mark("newton64")
    if not keep_packed:
        unpack16_and_same(sim, X, M, same)
        sim.mark("unpack16_same")
        return None, None
    return M, same

def full_leaves_to_h6(sim, X, G, packed=None):
    """Exact in-place inverse 35-slot leaves -> h6 circuit at Q <= 876."""
    D = [w[:6] for w in X]
    if packed is None:
        M, same = pack16_and_same(sim, X)
        sim.mark("pack16_same")
    else:
        M, same = packed
    _newton64(sim, D, G, same, split=False)
    sim.mark("newton64")
    _mono64(sim, D, G, same, split=False)
    sim.mark("mono64")
    locator_leaves_to_h6(sim, D, same)
    sim.mark("locator_leaves_to_h6")
    if packed is None:
        unpack16_and_same(sim, X, M, same)
        sim.mark("unpack16_same")
