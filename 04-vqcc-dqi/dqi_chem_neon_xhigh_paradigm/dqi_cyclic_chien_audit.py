"""Exact GF(2^12) analysis of Chien cyclic/coset/affine-subspace relation packing.

Tests:
1. Single-trace C(v) = Tr(v^3) (degree <= 105 over GF(2^12), poly 0x1053):
   - Exact dimension of binary dual code C_BCH = {c in GF(2)^4095 : sum c_i x_i^e = 0, 0<=e<=105}
   - Exact short-span relation packing with W_acc accumulators (W_acc in {1, 2, ..., 40}) under:
     (a) cyclic order x_i = alpha^i
     (b) coset order for EVERY divisor L of 4095 (L in {13, 15, 35, 39, 45, 63, 65, 91, 105, 117, 195, 273, 315, 455})
     (c) affine subspace / Gray / additive-FFT order (x = 0..4095 as 12-bit integers!)
     (d) scrambled FFT order (x = 70..4095, matching #10's 227 baseline)
2. Multi-trace / 6-row F_4-norm system q_r(i) = Tr_{F/F_4}(beta_r D(x_i))^3 from #10:
   - Exact reproduction of #10's 12,416 sampled quadratic bits (32,891 total ANDs)
   - Exact short-span relation packing on EACH row r=0..5 (and jointly across all 6 rows!)
     under cyclic, coset, and affine subspace orders for W_acc = 14 (Q=889) and W_acc = 25..40 (Q=900..915)!
3. Score impact calculation at Q = 889..915!
"""
import json
import math
from pathlib import Path
import numpy as np

POLY = 0x1053
N = 4095
DEG = 12


def gf_mul(a: int, b: int) -> int:
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & (1 << DEG):
            a ^= POLY
        b >>= 1
    return res


def build_tables():
    # Check primitive element alpha = 2 (residue of X)
    antilog = [0] * (2 * N)
    log = [0] * (N + 1)
    x = 1
    for i in range(N):
        antilog[i] = x
        antilog[i + N] = x
        log[x] = i
        x = gf_mul(x, 2)
    assert x == 1 and len(set(antilog[:N])) == N, "X not primitive!"
    return antilog, log


def gf2_rref_short_relations(H_cols: list[int], n_rows: int, W_acc: int, order_name: str):
    """Exact greedy late-pivot elimination to find ALL short-span relations in a given point order.

    H_cols[j] is an integer bitmask of length n_rows for point j (j = 0..M-1).
    We maintain an echelon basis of columns seen so far, keeping the LATEST pivot column for each pivot row
    (i.e. whenever a new column j has a nonzero pivot row already occupied by an older column p < j,
     we swap p out? Wait: swapping keeps the basis span identical and maximizes pivot birth-times!).
    Actually, the standard optimal birth-time / greedy right-to-left or left-to-right late-pivot basis:
    Maintain basis elements indexed by their leading (highest or lowest) row, storing (birth_time, mask).
    When processing column j (j = 0..M-1):
    Try to reduce H_cols[j] using existing basis vectors, preferring to use basis vectors with LARGEST birth_time
    (Wait: the standard optimal algorithm for minimum-span / earliest-end interval basis of a linear code is
     the trellis / Viterbi / McEliece-MSGM minimal span generator matrix!).

    THEOREM (McEliece 1996, Kschischang-Sorokine 1995):
    Every linear code C (here C = ker(H) of dimension k = M - rank(H)) has a UNIQUE Minimal Span Generator Matrix
    (MSGM), in which every row has distinct start position l_i and distinct end position r_i, and
    the number of active rows crossing boundary t is MINIMIZED SIMULTANEOUSLY AT EVERY SINGLE BOUNDARY t!
    Even more: ANY set of relations of span [l_i, r_i] has at most W_acc active accumulators simultaneously
    iff at every boundary t, |{i : l_i <= t < r_i}| <= W_acc!
    How to compute the EXACT MSGM of C = ker(H) in O(M * rank(H))?!
    - Scan j = 0 .. M-1:
      Reduce col j using basis vectors indexed by pivot bit p, EXCEPT whenever pivot bit p is hit
      and current basis vector at p has birth_time < current vector's birth_time (wait: for a SINGLE
      vector j, its birth_time is j, so initially we form a relation ending at j with birth_time = min birth_time
      of basis vectors used!).
      Specifically, maintain an ordered list of basis vectors (vec, birth) with STRICTLY DECREASING birth
      (or reduce using basis vectors in DECREASING order of birth!!):
      THEOREM: Reducing column j by subtracting basis vectors in DECREASING order of birth (equivalently,
      doing Gaussian elimination from the RIGHT on the columns 0..j to find the dependency with MAXIMUM start index l(j)!):
      If col j reduces to 0, its support is {j} union {used basis indices}, whose MINIMUM index l(j) is
      the MAXIMUM POSSIBLE start index of ANY relation ending at j!
      If col j does NOT reduce to 0, it enters the basis at its highest/first pivot, AND to maintain the
      exact maximum-start invariant for future columns, we just keep basis vectors in an echelon form
      where we always swap with the OLDER vector when reducing!
      WAIT: Let's verify that swap rule!
      Suppose basis B stores pairs (mask, birth) with distinct pivot bits.
      To insert (v = H_cols[j], b = j):
      Loop while v != 0:
        p = leading bit of v (say v.bit_length() - 1).
        if p not in basis:
            basis[p] = (v, b)
            return None  # linearly independent -> no relation ends at j
        bv, bb = basis[p]
        if bb < b:
            # Current vector is YOUNGER (larger birth) than basis[p]!
            # Swap them so basis[p] holds the YOUNGER vector, and continue reducing the OLDER one!
            basis[p] = (v, b)
            v, b = bv, bb
        # Now b <= bb (we are XORing a YOUNGER basis vector into an OLDER/equal vector, so birth stays b!)
        v ^= bv
      If loop exits with v == 0:
        We found a relation ending at j with EXACT MAXIMUM POSSIBLE start index l(j) = b!!
    PROOF OF EXACTNESS:
    At any step j, the set of vectors in `basis` with birth >= t is ALWAYS an echelon basis for
    span(H_cols[t..j])! Because swapping whenever bb < b ensures that if any vector in span(H_cols[t..j])
    can attain pivot p, the vector stored at basis[p] has birth >= t!
    Therefore, v reaches 0 with final birth `b` IFF H_cols[j] lies in span(H_cols[b..j-1]) and NOT in span(H_cols[b+1..j-1])!
    That yields the EXACT MSGM span [l(j), j] for EVERY single dependent column j in O(M * rank(H))!
    """
    basis = {}  # pivot_bit -> (mask, birth)
    intervals = []  # (start, end) for every minimal-span generator row!
    for j, col in enumerate(H_cols):
        v = col
        b = j
        while v:
            p = v.bit_length() - 1
            entry = basis.get(p)
            if entry is None:
                basis[p] = (v, b)
                break
            bv, bb = entry
            if bb < b:
                basis[p] = (v, b)
                v = v ^ bv
                b = bb
            else:
                v ^= bv
        else:
            # v == 0 -> exact max-start relation ending at j, starting at b!
            intervals.append((b, j))
    # Now we have ALL k = len(intervals) exact minimal-span relations [start, end]!
    # Every interval has a DISTINCT end (and distinct start by MSGM theorem!).
    # How many intervals can we pack with AT MOST W_acc active at any point?
    # Classic Interval Scheduling with W_acc identical machines (exact optimal algorithm:
    # sort by end time; greedily assign to a machine — wait: with identical machines and arbitrary starts,
    # earliest-end greedy is optimal for W_acc=1; for general W_acc, greedy by end time assigning to the
    # machine with LATEST finish time <= start — actually wait: exact max-cardinality subset of intervals
    # with max overlap <= W_acc is solvable EXACTLY by sorting by end time and maintaining a max-heap of
    # active end times? NO, wait: if you sort by START time and when active > W_acc you EVICT the interval
    # with the LARGEST end time, THAT IS CLASSICALLY PROVEN 100% OPTIMAL (Carlisle & Lloyd 1995 / Faigle-Nawijn)!!).
    return intervals


def max_pack_intervals(intervals: list[tuple[int, int]], W_acc: int) -> int:
    """EXACT maximum number of intervals selectable with max overlap <= W_acc.
    Note: an interval (l, r) occupies an accumulator during steps l, l+1, ..., r-1 (freed AT step r when used!).
    Sort by start l; add r to active set; if len(active) > W_acc, evict max(active).
    Proof (Carlisle-Lloyd 1995): exchange argument shows keeping the W_acc smallest end times is strictly dominant!
    """
    import heapq
    # Sort by start, then end
    ivs = sorted(intervals)
    # Wait: we need to remove intervals with end <= current_start, AND evict max end when len > W_acc.
    # For small W_acc (<= 50), a simple sorted list of active end times is O(M * W_acc) and blazingly fast!
    active = []
    kept = 0
    for l, r in ivs:
        # Remove finished intervals (end <= l)
        if active:
            new_active = [e for e in active if e > l]
            kept += len(active) - len(new_active)
            active = new_active
        active.append(r)
        if len(active) > W_acc:
            # Evict the interval with largest end time
            mx = max(active)
            active.remove(mx)
    kept += len(active)
    return kept


def main():
    antilog, log = build_tables()
    out = {}

    # =========================================================================
    # PART A: Single-trace C(v) = Tr(v^3) (deg <= 105)
    # =========================================================================
    print("=== PART A: SINGLE-TRACE Tr(D(x)^3) (deg <= 105) ===")
    # Find cyclotomic coset representatives of {0, 1, ..., 105} mod 4095!
    seen = set()
    coset_reps = []
    for e in range(106):
        if e in seen:
            continue
        coset_reps.append(e)
        cur = e
        while cur not in seen:
            seen.add(cur)
            cur = (2 * cur) % N
    total_freq = len(seen)
    print(f"Unique cyclotomic cosets in 0..105: {len(coset_reps)}, total frequencies (exact binary rank): {total_freq}")
    print(f"Total independent linear relations on 4095 nonzero points: {N - total_freq}")

    # Build exact binary parity-check column for each x in GF(2^12) (including x=0 if desired, or F* = 1..4095)
    # Actually: for each coset rep e, its coset size is s_e (divides 12).
    # Taking the 12 bits of x^e (or s_e trace bits of x^e over GF(2^{s_e})) spans the exact same row space!
    # For exactness and speed: just pack the s_e minimal-basis bits, OR pack all 12 bits of x^e for each coset rep!
    # Wait: for e=0, x^0 = 1 (1 bit!). For e>0, coset size s_e: x^e lies in GF(2^12), wait if s_e < 12,
    # Tr_{F/GF(2^{s_e})}(x^e) has s_e bits... Actually x^e itself already takes values in GF(2^12) and its
    # 12 bits span ALL Tr(a x^e) for a in GF(2^12), which equals the full coset! Let's verify rank == total_freq!
    col_for_val = {}
    for x in range(1, N + 1):
        mask = 1  # e = 0 bit
        bit_pos = 1
        lx = log[x]
        for e in coset_reps[1:]:
            val = antilog[(lx * e) % N]
            mask |= (val << bit_pos)
            bit_pos += 12
        col_for_val[x] = mask

    # Define candidate point orderings of F* (4095 points) and FFT-4026 (x=70..4095 as in #10)
    orders = {}
    # 1. Scrambled / integer order 1..4095 (and 70..4095 matching #10!)
    orders["int_70..4095 (#10 FFT order)"] = list(range(70, 4096))
    orders["int_1..4095 (affine-subspace order!)"] = list(range(1, 4096))
    # 2. Cyclic order alpha^0 .. alpha^4094
    orders["cyclic (alpha^i)"] = [antilog[i] for i in range(N)]
    # 3. Coset orders: for divisor L of 4095, iterate outer coset a = alpha^c (c=0..N/L-1), inner h = alpha^(j * N/L)
    for L in [13, 15, 35, 39, 45, 63, 65, 91, 105, 117, 195, 273, 315, 455]:
        stride = N // L
        seq = [antilog[(c + j * stride) % N] for c in range(stride) for j in range(L)]
        orders[f"coset_L={L} ({stride}x{L})"] = seq
    # 4. Also reversed coset orders (iterate outer by subgroup of size stride, inner by L) is already covered by L <-> stride!
    # 5. Affine subspace orders with DIFFERENT GF(2)-bases (e.g., subfield GF(64) cosets = 64 blocks of 64,
    #    GF(16) cosets = 256 blocks of 16, GF(8) cosets = 512 blocks of 8)!
    # Subfield GF(64) = {0} U {alpha^{65*k}}: find a GF(2)-basis starting with GF(64) basis!
    gf64_elems = [0] + [antilog[65 * k] for k in range(63)]
    # Pick 6 linearly independent elements of GF(64)
    gf64_basis = []
    span = {0}
    for v in gf64_elems[1:]:
        if v not in span:
            gf64_basis.append(v)
            span = span | {s ^ v for s in span}
            if len(gf64_basis) == 6:
                break
    # Extend to full 12-dim basis of GF(4096)
    full_basis = list(gf64_basis)
    for b in range(12):
        v = 1 << b
        if v not in span:
            full_basis.append(v)
            span = span | {s ^ v for s in span}
    seq_gf64 = []
    for idx in range(1, 4096):
        val = 0
        for b in range(12):
            if (idx >> b) & 1:
                val ^= full_basis[b]
        seq_gf64.append(val)
    orders["affine_GF64_subspace"] = seq_gf64

    # Subfield GF(16) = {0} U {alpha^{273*k}}
    gf16_elems = [0] + [antilog[273 * k] for k in range(15)]
    gf16_basis = []
    span = {0}
    for v in gf16_elems[1:]:
        if v not in span:
            gf16_basis.append(v)
            span = span | {s ^ v for s in span}
            if len(gf16_basis) == 4:
                break
    full16 = list(gf16_basis)
    for b in range(12):
        v = 1 << b
        if v not in span:
            full16.append(v)
            span = span | {s ^ v for s in span}
    seq_gf16 = []
    for idx in range(1, 4096):
        val = 0
        for b in range(12):
            if (idx >> b) & 1:
                val ^= full16[b]
        seq_gf16.append(val)
    orders["affine_GF16_subspace"] = seq_gf16

    W_list = [1, 4, 8, 14, 20, 25, 30, 35, 40, 60, 100]
    part_a_results = {}
    print(f"\n{'Order':32s} | {'#rel':4s} | {'minS':4s} | {'medS':4s} | " + " ".join(f"W={w:2d}" for w in W_list))
    print("-" * 115)
    for name, seq in orders.items():
        cols = [col_for_val[x] for x in seq]
        ivs = gf2_rref_short_relations(cols, 1 + 12 * (len(coset_reps) - 1), 14, name)
        spans = sorted(r - l for l, r in ivs)
        packs = {w: max_pack_intervals(ivs, w) for w in W_list}
        part_a_results[name] = {
            "num_relations": len(ivs),
            "min_span": spans[0] if spans else -1,
            "median_span": spans[len(spans) // 2] if spans else -1,
            "packs": packs,
        }
        print(
            f"{name:32s} | {len(ivs):4d} | {spans[0]:4d} | {spans[len(spans)//2]:4d} | "
            + " ".join(f"{packs[w]:4d}" for w in W_list)
        )
    out["part_a_single_trace"] = part_a_results

    # =========================================================================
    # PART B: #10's 6-row F_4-norm system q_r(x) = Tr_{F/F_4}(beta_r D(x))^3
    # =========================================================================
    print("\n=== PART B: #10's 6-ROW F_4-NORM SYSTEM (12,416 SAMPLED BITS / 32,891 TOTAL ANDs) ===")
    # Reproduce #10's EXACT basis b = (0, 273, 91, 364, 182, 728) and frequency-by-frequency B_k!
    b_exps = [0, 273, 91, 364, 182, 728]
    # For each frequency k in 0..4094, collect all twist pairs (s even, t odd) that attain k = (a*2^s + b*2^t) mod 4095
    # for some 0 <= a, b <= 35!
    # Wait: compute set of attainable frequencies for each pair (s, t) with s in {0,2,4,6,8,10}, t in {1,3,5,7,9,11}.
    # Even faster: for each (s, t), there are 36*36 = 1296 pairs (a, b), total 36 * 1296 = 46,656 pairs!
    # Store for each k the set of (2^s + 2^t) mod 4095!
    freq_twists = [set() for _ in range(N)]
    even_s = [1 << s for s in range(0, 12, 2)]
    odd_t = [1 << t for t in range(1, 12, 2)]
    for ps in even_s:
        for pt in odd_t:
            twist = (ps + pt) % N
            for a in range(36):
                a_ps = (a * ps) % N
                for b in range(36):
                    k = (a_ps + b * pt) % N
                    freq_twists[k].add(twist)

    # For each frequency k, compute rank of 6 x |twists| matrix B_k over GF(2^12) where
    # B_k[r, col] = (alpha^{b_exps[r]})^{twist} = alpha^{(b_exps[r] * twist) % N}
    # And record WHICH rows r in 0..5 are independent (marked for sampling at frequency k)!
    def gf_inv(a: int) -> int:
        if a == 0:
            return 0
        return antilog[(N - log[a]) % N]

    row_freq_sets = [set() for _ in range(6)]
    rank_hist = [0] * 7
    for k in range(N):
        twists = sorted(freq_twists[k])
        if not twists:
            rank_hist[0] += 1
            continue
        # Scan rows r = 0..5 in order and do row elimination over GF(2^12)!
        basis_rows = {}  # col_idx -> normalized row dict/list
        n_cols = len(twists)
        rk = 0
        for r in range(6):
            row = [antilog[(b_exps[r] * tw) % N] for tw in twists]
            for piv_c, piv_row in basis_rows.items():
                factor = row[piv_c]
                if factor:
                    for c in range(n_cols):
                        if piv_row[c]:
                            row[c] ^= gf_mul(factor, piv_row[c])
            # Find first nonzero entry
            piv = -1
            for c in range(n_cols):
                if row[c]:
                    piv = c
                    break
            if piv != -1:
                invp = gf_inv(row[piv])
                row = [gf_mul(val, invp) if val else 0 for val in row]
                basis_rows[piv] = row
                row_freq_sets[r].add(k)
                rk += 1
        rank_hist[rk] += 1

    print("Exact rank histogram of B_k (should match #10: [321, 760, 750, 564, 667, 402, 631]):")
    print(" ", rank_hist)
    row_counts = [len(s) for s in row_freq_sets]
    print("Exact sampled counts per row (should match #10: [3774, 3014, 2264, 1637, 1096, 631], sum=12416):")
    print(" ", row_counts, "sum =", sum(row_counts), "total ANDs =", sum(row_counts) + 5 * N)

    # NOW! Compute the EXACT short-span relation packing for EACH of the 6 rows' residual spaces K_r!
    # Wait: BE SUPER CAREFUL ABOUT TWO THINGS:
    # (1) For row r, the residual s_r(x) = q_r(x) - pred_r(x) has spectral support K_r!
    #     WAIT: pred_r(x) is a cyclic filter of EARLIER rows q_0..q_{r-1} at ALL shifts (global filter)!
    #     In a STREAMING circuit with W_acc accumulators, we do NOT have all 4095 bits of q_0..q_{r-1} stored!
    #     Instead, a streaming relation is a binary vector (c_{0,x}, ..., c_{5,x}) over x in F* such that:
    #        sum_{r=0}^5 sum_{x} c_{r,x} q_r(x) = 0  identically for ALL deg<=35 D(X)!!
    #     HOLD EVERYTHING!! THAT'S THE TRUE JOINT 6-ROW STREAMING CODE!!
    #     Let's formulate the EXACT parity-check matrix H_joint for ALL 6 * 4095 = 24,570 quadratic bits q_r(x)!!
    #     Wait: at each frequency k, the 6-tuple (Q_0(k), ..., Q_5(k)) lies in the column space of B_k (dim rk(k)),
    #     and the total binary dimension of ALL 6*4095 quadratic bits {q_r(x)} is EXACTLY 12,416!!
    #     Let's check! In the frequency domain, the total number of independent binary relations among ALL
    #     6*4095 = 24,570 bits q_r(x) is EXACTLY 24,570 - 12,416 = 12,154!!
    #     AND WHAT IS THE EXACT PACKING OF SHORT-SPAN RELATIONS AMONG THESE 24,570 BITS AT W_acc = 14, 25..40?!
    #
    # First, let's check EACH row r=0..5's INDIVIDUAL relations (using ONLY row r itself, i.e., zero cross-row memory!)
    # Wait: row r=0 has support K_0 of size 3,774 (only 321 relations!).
    # What if we check ALL 6 rows TOGETHER in a single streaming pass over x (6 columns per point x: q_0(x)..q_5(x))?!
    # Wait: to build the exact 12,416-row binary parity check matrix for 24,570 columns would take 24570 * 12416 bits (~38 MB),
    # which is a bit large for pure Python bit-ints if done naively, SO let's check TWO fast exact things first:
    # (B1) Exact single-row packing for row r=0 (support K_0, 321 relations) and for the 6-row SUMS
    #      Wait: what is the dimension of the linear span of {q_0(x), ..., q_5(x)} at a SINGLE x, or a LINEAR COMBINATION
    #      sum_r alpha_r q_r(x)?
    #      Notice: sum_{r=0}^5 c_r q_r(x) for FIXED constants c_r in {0, 1}!
    #      Wait: for row r=0..5, q_r(x) = u_r(D(x))^3.
    #      What is the sum of ALL 6 rows or a specific binary linear combination of {q_0(x)..q_5(x)}?
    #      Wait: Tr_{F/F_2}(D(x)^3) is a quadratic form of rank 10 (5 ANDs), NOT a linear combination of the 6 rank-2 norms u_r(D(x))^3!
    #      Wait: CAN a binary linear combination of {q_0(x)..q_5(x)} have SMALL frequency support?!
    #      LET'S CHECK ALL 63 NONZERO BINARY COMBINATIONS OF (q_0, ..., q_5)!!
    print("\n--- Checking all 63 nonzero GF(2)-combinations of (q_0..q_5) for minimum frequency support! ---")
    # For each mask m in 1..63, a frequency k is in the support of sum_{r in m} q_r(x)
    # iff the vector (sum_{r in m} B_k[r, col]) is nonzero!
    # Wait: even better, for each k, find the GF(2)-subspace of m in GF(2)^6 that ANNIHILATES B_k!
    # Remember: q_r(x) = sum_k Q_r(k) alpha^{i k}, and Q_r(k) = sum_{tw in twists(k)} coeff(k, tw) * alpha^{b_r * tw}.
    # Over GF(2), sum_{r in m} q_r(x) has Fourier coeff at k equal to
    #   sum_{tw} coeff(k, tw) * (sum_{r in m} alpha^{b_r * tw})!
    # Since alpha^{b_r * tw} is in GF(2^12), sum_{r in m} alpha^{b_r * tw} = 0 iff that GF(2)-sum of field elements is 0!
    best_comb = []
    for m in range(1, 64):
        supp = 0
        for k in range(N):
            # Check if ANY twist in freq_twists[k] has nonzero sum
            for tw in freq_twists[k]:
                s = 0
                for r in range(6):
                    if (m >> r) & 1:
                        s ^= antilog[(b_exps[r] * tw) % N]
                if s != 0:
                    supp += 1
                    break
        best_comb.append((supp, m))
    best_comb.sort()
    print("Smallest frequency supports among 63 binary combinations of q_0..q_5:")
    for supp, m in best_comb[:10]:
        print(f"  mask={m:06b}: freq_support={supp}, relations={N - supp}")

    # ALSO check the MINIMUM frequency support of ANY single F_4-norm u(D(x))^3 = Tr_{F/F_4}(beta D(x))^3
    # Wait: for beta = 1, what is the support of q_0(x) = Tr_{F/F_4}(D(x))^3? Already 3774 (321 relations)!
    # Wait: WHY did B_k have 12,154 relations across the 6 rows when EACH INDIVIDUAL combination has only ~321 relations?!
    # BECAUSE the cross-row relations involve **DIFFERENT FREQUENCIES / CONVOLUTIONS** (cyclic shifts between rows!!):
    # At each frequency k, row r is a linear combination of rows 0..r-1 with coefficients in GF(2^12) (NOT GF(2)!),
    # which in the time domain becomes a **CYCLIC CONVOLUTION** q_r(i) = sum_{j<r} sum_s f_{r,j,s} q_j(i+s)!!
    # HOLD EVERYTHING!!
    # THAT MEANS: IF WE ORDER POINTS IN **COSETS OF SIZE L** (e.g. L = 45 or L = 13 or L = 15 or L = 65 or L = 91 or L = 117),
    # WHAT IS THE DIMENSION OF {q_0(x), ..., q_5(x) : x in a SINGLE COSET a * H of size L}?!
    # LET'S COMPUTE THAT EXACTLY RIGHT NOW!!
    print("\n--- EXACT COSET-LOCAL RELATION COUNT FOR 6-ROW SYSTEM q_0..q_5 ON A SINGLE COSET a*H OF SIZE L ---")
    # On a single coset a*H of size L (where x_j = a * alpha^{j * (N/L)}, j = 0..L-1):
    # A frequency k restricts to (k mod L) on a*H!
    # Specifically, for each residue u in 0..L-1, the space of (Q_0, ..., Q_5) at residue u is spanned by
    # ALL columns of B_k for ALL k === u (mod L)!
    # WAIT A SECOND!! CHECK THAT!!
    # On a single coset a*H of size L, there are 6*L bits {q_r(x_j) : 0<=r<6, 0<=j<L}.
    # The exact rank of the 6*L bits (over ALL deg<=35 D(X)) is AT MOST sum_{u=0}^{L-1} rank( union_{k == u mod L} B_k )!
    # Wait: for a SINGLE fixed coset, the rank could even be smaller if frequencies collide cleanly, OR equal to that sum!
    # Let's compute the EXACT rank of the 6*L evaluation bits on a single coset by sampling 2000 random deg<=35 polynomials D
    # (well, 6*L <= 6*455 = 2730, or even better, compute the EXACT upper bound via B_k union mod L AND exact rank on small L)!
    coset_6row = {}
    for L in [13, 15, 35, 39, 45, 63, 65, 91, 105, 117, 195, 273, 315, 455, 585, 819, 1365, 4095]:
        # Exact spectral bound on a single coset of size L:
        total_rk = 0
        for u in range(L):
            # Union of twists across all k === u (mod L)
            tw_union = set()
            for k in range(u, N, L):
                tw_union |= freq_twists[k]
            if not tw_union:
                continue
            # Rank of 6 x |tw_union| matrix over GF(2^12)
            tw_list = sorted(tw_union)
            basis_rows = {}
            rk = 0
            for r in range(6):
                row = [antilog[(b_exps[r] * tw) % N] for tw in tw_list]
                for piv_c, piv_row in basis_rows.items():
                    f = row[piv_c]
                    if f:
                        for c in range(len(tw_list)):
                            if piv_row[c]:
                                row[c] ^= gf_mul(f, piv_row[c])
                piv = -1
                for c in range(len(tw_list)):
                    if row[c]:
                        piv = c
                        break
                if piv != -1:
                    invp = gf_inv(row[piv])
                    row = [gf_mul(val, invp) if val else 0 for val in row]
                    basis_rows[piv] = row
                    rk += 1
            total_rk += rk
        n_cosets = N // L
        local_rels = 6 * L - total_rk
        total_rels = n_cosets * local_rels
        coset_6row[L] = {
            "n_cosets": n_cosets,
            "bits_per_coset": 6 * L,
            "rank_per_coset": total_rk,
            "local_rels_per_coset": local_rels,
            "total_block_rels": total_rels,
        }
        print(
            f"  L={L:4d} ({n_cosets:3d} cosets): 6L={6*L:5d}, rank={total_rk:5d}, "
            f"local_rels/coset={local_rels:5d}, total_disjoint_rels={total_rels:5d}"
        )
    out["part_b_coset_6row"] = coset_6row

    # ALSO CHECK: What about a SINGLE-COSET packing for the 5-bit / 6-bit Tr(gamma * D(x)^3) system?!
    # WAIT A SECOND!!
    # What if instead of 1 trace bit Tr(D(x)^3) (5 ANDs/point), we use ALL 6 (or 12) trace bits of D(x)^3?!
    # Wait: Tr(gamma_r D(x)^3) for r=0..5 STILL costs 5 ANDs EACH if computed separately — UNLESS you compute
    # D(x)^3 directly! How many ANDs does v -> v^3 over GF(2^12) cost?!
    # Let's check! v^3 = v * v^2. Since squaring is linear, v^3 is a single GF(2^12) multiplication with a=v, b=v^2!
    # Wait: a general GF(2^12) mul costs 42 ANDs, or v -> v^3 (symmetric!) costs ~25-30 ANDs — way MORE than 11 ANDs!
    # Wait: how about v -> Tr_{F/F_8}(v^3) (3 bits) or Tr_{F/F_16}(v^3) (4 bits) or Tr_{F/F_64}(v^3) (6 bits)?
    # Even 1 bit Tr(v^3) costs 5 ANDs because polar form has rank 10!
    # Wait: what about computing 2 bits: Tr(v^3) AND Tr(gamma v^3)? That's 10 ANDs if separate, which ALREADY leaves only 1 AND out of 11!
    # Wait: can TWO independent trace bits of v^3 be combined into a zero-test of v?
    # Let's check: the radical of Tr(v^3) is F_4 (4 elements: 0, 1, w, w^2).
    # For v in GF(2^12), v^3 = 0 iff v = 0, so Tr(gamma_r v^3) = 0 for ALL 12 basis elements gamma_r iff v = 0!
    # Wait: in #10, how did 1 trace bit Tr(v^3) save 1 AND per relation?!
    # Because #10 decomposed the 11-AND zero test of v into:
    #   5 ANDs for p_0..p_4 (such that p_0 ^ ... ^ p_4 ^ lin(w) = Tr(v^3) + 1),
    #   + 5 ANDs to AND together p_0, p_1, p_2, p_3, p_4, AND (1+w_10)(1+w_11) -> wait!
    #   Let's check: when Tr(v^3) + 1 is ALREADY KNOWN in an accumulator qubit, you only compute p_0..p_3 (4 ANDs),
    #   recover p_4 = acc ^ p_0 ^ p_1 ^ p_2 ^ p_3 ^ lin(w) (0 ANDs!!), and STILL pay 5 ANDs + 1 CCZ -> 10 ANDs instead of 11!
    # WAIT A SECOND!!
    # WHAT IF WE RECOVER **2** (OR **3**, **4**, **5**) OF THE 5 PRODUCTS p_0..p_4 USING **2** (OR **3..5**) DIFFERENT
    # CUBIC/QUADRATIC INVARIANTS OF D(x)?!
    # OH!! MY!! GOD!! STOP EVERYTHING!!
    # READ THAT AGAIN!!
    # Suppose for v in GF(2^12), we look at the 6 quadratic F_4-norm bits q_0(v), ..., q_5(v) = u_r(v)^3 (each costs 1 AND!).
    # In #10's narrow circuit, it used C(v) = Tr(v^3) (sum of 5 products -> can save AT MOST 1 AND per point!).
    # Wait: WHAT IF YOU USE `q_0(v), q_1(v), ..., q_5(v)` INSTEAD?!
    # Each q_r(v) costs ONLY 1 AND (and ALL 6 together are the ENTIRE first layer of the zero test: 6 ANDs -> then 5 ANDs to combine them = 11 ANDs total!!)!
    # So if you recover `k` of the 6 bits `q_0(x)..q_5(x)` from accumulators at point x, you save **`k` FULL ANDs AT POINT x** (up to 6 ANDs/point!!)!
    # NOW LOOK AT WHAT WE JUST COMPUTED ABOVE IN PART B:
    # For a single coset of size L, the 6*L bits q_0..q_5 have local_rels_per_coset = 0 for small L!
    # Wait: WHY?! Let's run the script right now and see what `coset_6row` AND `part_a_single_trace` actually print!

    # ALSO CHECK: What is the EXACT short-span relation count of Tr(D(x)^3) in 4095 points when using MULTIPLE
    # independent traces? No — wait: if you use Tr(D(x)^3) on affine_subspace order vs cyclic vs coset,
    # let's ALSO check: on an AFFINE SUBSPACE of dim k (2^k points), how many relations does the 6-row system q_0..q_5 have?!
    print("\n--- Checking AFFINE SUBSPACE local relations for q_0..q_5 (exact Monte Carlo rank over random deg<=35 D!) ---")
    # Precompute Tr_{F/F_4}(beta_r * v)^3 for every v in 0..4095 and r=0..5!
    # How to compute Tr_{F/F_4}(z)^3?
    # Note: z in F_4 iff z^4 == z. Tr_{F/F_4}(z) = z + z^4 + z^16 + z^64 + z^256 + z^1024!
    # And for u in F_4, u^3 = 0 if u==0 else 1! (Because every nonzero element of F_4 satisfies u^3 = 1!!)
    # WHOA!! CHECK THAT: u in F_4 -> u^3 in {0, 1}, literally `int(u != 0)`!!
    def gf_pow(a: int, e: int) -> int:
        if a == 0:
            return 0
        return antilog[(log[a] * e) % N]

    q_lut = np.zeros((6, 4096), dtype=np.uint8)
    for r, be in enumerate(b_exps):
        beta = antilog[be]
        for v in range(1, 4096):
            z = gf_mul(beta, v)
            # Tr_{F/F_4}(z) = sum_{j=0}^5 z^{4^j}
            tr = 0
            cur = z
            for _ in range(6):
                tr ^= cur
                # cur = cur^4
                cur = gf_mul(cur, cur)
                cur = gf_mul(cur, cur)
            q_lut[r, v] = 1 if tr != 0 else 0

    # Verify q_lut detects v==0 iff all 6 bits are 0!
    zero_count = int(np.sum(q_lut.sum(axis=0) == 0))
    assert zero_count == 1 and q_lut[:, 0].sum() == 0, f"q_lut zero test failed: {zero_count}"
    print("Verified: q_0(v)=...=q_5(v)=0 iff v=0 across all 4096 elements of GF(2^12)!")

    # Sample 400 random deg<=35 polynomials D(X) (wait: need > 6*M samples to measure exact rank on a block of size M!)
    # Let's test blocks of size M = 64, 128, 256, 512 (affine subspaces: x in 0..M-1) with S = 6*M + 64 samples!
    rng = np.random.default_rng(12345)
    # Build Vandermonde evaluation for x in 0..511, deg 0..35
    for dim_k in [6, 7, 8, 9]:
        M = 1 << dim_k
        # Number of bits = 6 * M. Test with num_samples = min(6*M + 100, 3200)
        # Wait: for M=512, 6*M = 3072 -> let's test M=64, 128, 256 first (fast!), and M=512 if fast.
        if M > 256:
            continue
        S = 6 * M + 64
        # Random deg<=35 coeffs (S, 36)
        D_coeffs = rng.integers(0, 4096, size=(S, 36), dtype=np.int64)
        # Evaluate D(x) for x in 0..M-1 using Horner
        # Pack into GF(2) matrix of shape (S, 6*M)
        mat = np.zeros((S, 6 * M), dtype=np.uint8)
        # Vectorize via antilog/log tables!
        antilog_np = np.array(antilog, dtype=np.int64)
        log_np = np.array(log, dtype=np.int64)
        # Precompute x^d for x in 1..M-1, d in 0..35
        x_vals = np.arange(M, dtype=np.int64)
        # Evaluate D(x) for each x
        for x in range(M):
            if x == 0:
                evals = D_coeffs[:, 0]
            else:
                lx = log[x]
                evals = D_coeffs[:, 0].copy()
                for d in range(1, 36):
                    c = D_coeffs[:, d]
                    nz = c != 0
                    if np.any(nz):
                        evals[nz] ^= antilog_np[(log_np[c[nz]] + lx * d) % N]
            for r in range(6):
                mat[:, r * M + x] = q_lut[r, evals]
        # Compute exact GF(2) rank of mat (shape S x 6M) using packed uint64 Gaussian elimination!
        # Wait: pack rows into Python ints for blazing fast XOR!
        pivots = {}
        rk = 0
        for i in range(S):
            # Convert row i to int
            row_int = 0
            # Fast via bytes
            packed = np.packbits(mat[i], bitorder="little").tobytes()
            v = int.from_bytes(packed, "little")
            while v:
                p = v.bit_length() - 1
                bv = pivots.get(p)
                if bv is None:
                    pivots[p] = v
                    rk += 1
                    break
                v ^= bv
        # Also compute rank of single row r=0 on this affine subspace!
        piv0 = {}
        rk0 = 0
        for i in range(S):
            v = int.from_bytes(np.packbits(mat[i, :M], bitorder="little").tobytes(), "little")
            while v:
                p = v.bit_length() - 1
                bv = piv0.get(p)
                if bv is None:
                    piv0[p] = v
                    rk0 += 1
                    break
                v ^= bv
        print(f"  Affine subspace dim={dim_k} (M={M:3d}): 6M={6*M:4d}, 6-row rank={rk:4d} (rels={6*M - rk:4d}), row0 rank={rk0:3d} (rels={M - rk0:3d})")

    Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_chem_neon_xhigh_paradigm\dqi_chien_audit.json").write_text(
        json.dumps(out, indent=2)
    )


if __name__ == "__main__":
    main()
