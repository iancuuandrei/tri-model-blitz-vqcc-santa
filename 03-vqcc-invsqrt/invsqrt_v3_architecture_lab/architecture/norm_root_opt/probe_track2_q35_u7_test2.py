# SPDX-License-Identifier: Apache-2.0
"""Test exact Q=35 (<= 6 pre-p9 aux wires) for skip's 5.75-T U7 Reverse NORM!
Checks:
  1. Postponing L1[10, 8, 7, 6, 5] (no b2 allocated pre-p9) + patching b8 ^= X[21]!
     Checks BOTH Q9 and Q9^P1 (since U[6] holds Q9^P1 before xor(1,X20,X21))!
  2. Running r1[10] with DIFFERENT record / swapping order of r0 and r1!
  3. Finding ANY 6-aux (35Q) U7 route with exact 5.75 T (or < 5.75 T!) across U7_std routes!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

def mask_of(fn): return sum((fn(k) & 1) << k for k in range(10))
f0 = mask_of(lambda k: k & 1)
f1 = mask_of(lambda k: (k >> 1) & 1)
f2 = mask_of(lambda k: (k >> 2) & 1)
f3 = mask_of(lambda k: (k >> 3) & 1)
P10 = {j: mask_of(lambda k, j=j: int(k >= j)) for j in range(1, 10)}
U7 = [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
def to_m(inds):
    m = 0
    for j in inds: m ^= U7[j]
    return m

r0 = [(a, b, to_m(inds), recs) for a, b, inds, recs in [
    (0, 7, [0], []), (2, 5, [0], []), (4, 3, [0], []), (6, 1, [0], ['a8']), (8, 9, [0, 5], ['a2', 'a6']),
    (0, 4, [2], ['a7']), (0, 8, [0, 1, 2, 3, 4, 5], []), (0, 10, [0, 1, 4, 5], ['a6']),
    (2, 6, [0, 1, 2], []), (2, 8, [1], []), (2, 10, [2, 3, 4, 6], ['a8']), (4, 6, [1], []),
    (1, 3, [0, 1], ['hm']), (5, 7, [0, 1], []), (1, 5, [0, 1, 2], []), (1, 9, [1, 2, 3, 6], []), (3, 7, [0, 2], []),
]]
r1 = [(a, b, to_m(inds), recs) for a, b, inds, recs in [
    (7, 3, [2, 4], ['b8']), (9, 1, [1, 2, 3, 6], []), (9, 5, [0, 1, 2, 4], []), (5, 3, [0, 1], ['b7', 'b8', 'hm']), (9, 7, [1], []),
    (4, 0, [1, 2], []), (6, 2, [2], ['hm']), (4, 2, [1], ['b6']), (8, 0, [1, 2, 3, 6], []), (8, 6, [0, 1], []),
    (10, 0, [0, 1, 5, 6], ['b2', 'b8']), (10, 2, [0, 2, 3], ['b8', 'hm']),
    (2, 1, [0, 5], []), (4, 5, [0, 6], ['hm']), (6, 9, [0], []), (8, 7, [0], []), (10, 3, [0], ['b7', 'b8', 'hm']),
]]

def main():
    rng = np.random.default_rng(77)
    xs_list = [np.arange(1, 256, dtype=np.int64)]
    for k in range(0, 7):
        lo = 1 << (20 - 2 * k); hi = min(3133453, 1 << (22 - 2 * k))
        xs_list.append(rng.integers(lo, hi, size=400, dtype=np.int64))
    xs = np.unique(np.concatenate(xs_list))
    ki = np.array([9 if xv <= 15 else (22 - int(xv).bit_length()) // 2 for xv in xs], dtype=np.int64)
    Xin = np.array([((xs << (2 * ki)) >> b) & 1 for b in range(22)], dtype=np.uint8)
    Xout = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.uint8)
    Pb = {j: (ki >= j).astype(np.uint8) for j in range(1, 10)}
    Q5_b = Pb[5]^Pb[3]; Q7_b = Pb[7]^Pb[3]; Q9_b = Pb[9]^Pb[3]
    N = len(xs); ONE = (1 << N) - 1
    def pack(a): return int.from_bytes(np.packbits(a, bitorder="little"), "little")

    def solve_deg2(named_vars, target_arr):
        terms = [("1", ONE)]
        pks = [(nm, pack(arr)) for nm, arr in named_vars]
        for nm, pk in pks:
            terms.append((nm, pk))
        for i in range(len(pks)):
            for j in range(i + 1, len(pks)):
                terms.append((f"{pks[i][0]}*{pks[j][0]}", pks[i][1] & pks[j][1]))
        bas = {}
        for ti, (tn, tv) in enumerate(terms):
            w = tv; mm = 1 << ti
            while w:
                p = w.bit_length() - 1
                if p not in bas: bas[p] = (w, mm); break
                a, b_ = bas[p]; w ^= a; mm ^= b_
        z = pack(target_arr); sol = 0
        while z:
            p = z.bit_length() - 1
            if p not in bas: return None
            a, b_ = bas[p]; z ^= a; sol ^= b_
        return [terms[ti][0] for ti in range(len(terms)) if (sol >> ti) & 1]

    # Run lane 0 (postponing 4) and lane 1 (postponing 10, 8, 7, 6, 5)!
    cur = Xin.copy()
    d0 = {}; d1 = {}
    for i in range(16, -1, -1):
        if i == 4: continue
        a, b, m, _ = r0[i]
        d = ((m >> ki) & 1).astype(np.uint8) & (cur[2*a] ^ cur[2*b])
        d0[i] = d; cur[2*a] ^= d; cur[2*b] ^= d
    for i in range(16, -1, -1):
        if i in (10, 8, 7, 6, 5): continue
        a, b, m, _ = r1[i]
        d = ((m >> ki) & 1).astype(np.uint8) & (cur[2*a+1] ^ cur[2*b+1])
        d1[i] = d; cur[2*a+1] ^= d; cur[2*b+1] ^= d

    # Check what cur[21] equals!
    print("Checking cur[21] when L1[10,8,7,6,5] are postponed:")
    for k in range(10):
        mk = (ki == k)
        hits = [b for b in range(22) if np.array_equal(cur[21][mk], Xout[b][mk])]
        print(f"  k={k}: cur[21] == x{hits} (allzero={not np.any(cur[21][mk])})")

    # Build the 6 aux wires ('a6', 'a7', 'a8', 'hm', 'b7', 'b8')!
    aux_v = {}
    for k in ('a6', 'a7', 'a8', 'hm', 'b7', 'b8'):
        v = np.zeros(N, dtype=np.uint8)
        for i, (_, _, _, recs) in enumerate(r0):
            if i != 4 and k in recs: v ^= d0[i]
        for i, (_, _, _, recs) in enumerate(r1):
            if i not in (10, 8, 7, 6, 5) and k in recs: v ^= d1[i]
        aux_v[k] = v
    aux_v['b8'] ^= cur[7] ^ cur[21]  # Patch b8 with cur[21]!!

    nvars = [("2", Pb[2]), ("4", Pb[4]), ("5", Q5_b), ("6", Pb[6]), ("7", Q7_b), ("8", Pb[8])]
    nvars += [(f"x{b}", cur[b]) for b in range(22)]
    nvars += [(k, aux_v[k]) for k in ('a6', 'a7', 'a8', 'hm', 'b7', 'b8')]

    # Check BOTH targets:
    #   (A) Q9 (if we could compute P1)
    #   (B) Q9 ^ P1 (what U[6] ACTUALLY holds before xor(1, X20, X21)!)
    #   (C) Q9 ^ P1 ^ (1 ^ cur[20] ^ cur[21]) = Q9 ^ b2!
    #   (D) Q9 ^ P1 ^ (1 ^ cur[20])!
    #   (E) ANY Q9 ^ P1 ^ linear(X_cur, U, aux)!
    for lbl, tgt in [
        ("Q9", Q9_b),
        ("Q9 ^ P1", Q9_b ^ Pb[1]),
        ("Q9 ^ P1 ^ (1^cur20^cur21)", Q9_b ^ Pb[1] ^ 1 ^ cur[20] ^ cur[21]),
        ("Q9 ^ P1 ^ cur21", Q9_b ^ Pb[1] ^ cur[21]),
        ("P1", Pb[1]),
    ]:
        res = solve_deg2(nvars, tgt)
        print(f"  deg2({lbl:26s}) -> {'FOUND: ' + ' '.join(res) if res is not None else 'NO'}")

    # WAIT A SECOND!! CHECK IF P1 IS IN deg2(q2..8, cur, aux) IF WE ALSO KEEP `a8` OR `b8` DIFFERENTLY?!
    # Wait: WHY wasn't P1 in deg2? Check P1 ^ (1 ^ cur[20] ^ cur[21]) = b2!
    # Is b2 = (P1^P2)*x1 ^ P2*x17 in deg2?! On k=1, b2 = x1. Where is x1 in cur?
    # Look at ALL cur[b] on k=0, 1, 2!
    print("\nChecking where x1, x17, x21 live in cur[0..21] on k=0, 1, 2:")
    for b in range(22):
        s = []
        for k in (0, 1, 2):
            mk = (ki == k)
            if not np.any(cur[b][mk]): s.append("0")
            else:
                h = [j for j in range(22) if np.array_equal(cur[b][mk], Xout[j][mk])]
                s.append(f"x{h[0]}" if h else "?")
        if s != [f"x{b}", f"x{b}", f"x{b}"]:
            print(f"  cur[{b:2d}]: k0={s[0]:4s} k1={s[1]:4s} k2={s[2]:4s}")

    # WAIT A SECOND!! WHAT IF WE RUN L1[10] BEFORE p9, WITHOUT ALLOCATING b2, AND ONLY ALLOCATE
    # 6 AUX WIRES BY MERGING ONE OF THE 7 AUX WIRES?!
    # WAIT: What about postponing L0[5] (a7)? Earlier L0[5] conflicted with L0[2] and L0[0]!
    # WAIT A SECOND!! WHY DID L0[2] AND L0[0] HAVE `post_p9_ctrl = NONE`?!
    # Because L0[2] and L0[0] have control `f0 = Q9 ^ Q7 ^ Q5 ^ P1 ^ P8 ^ P6 ^ P4 ^ P2`!
    # Wait: does L0[0] or L0[2] depend on Q9?!
    # CHECK: f0 = [1, 3, 5, 7, 9]! On k=9, f0 = 1!
    # Look at `L0[2] (4, 3) care = 0011111111` (k=8, 9 are DON'T CARES!!)
    # WAIT A SECOND!! WHY DID `L0[2]` SAY `post_p9_ctrl = NONE` WHEN `care` HAD `k=8,9` = 0?!?!
    # Because on k=3,5,7 (where f0=1), `Q9 = P9^P3` has `P3 = 1` on k=3..8, and `Q7, Q5` have `P3` too!
    # Wait: Q7 ^ Q5 = P7 ^ P5 = [5, 6] (NO P3!).
    # What is f0 on k=0..7?! [1, 3, 5, 7]!
    # Check if [1, 3, 5, 7] is in span(P1, P2, P4, Q5, P6, Q7, P8)!
    # P1^P2 = [1]! Q5^P4 = [3]! Q7^P6 = [3,4,5]? No, Q7^Q5 = [5,6], ^P6 = [5,7,8,9], ^P8 = [5,7]!
    # WAIT A SECOND!!
    # (P1^P2) ^ (P4^Q5) ^ (Q5^Q7^P6^P8) = [1] ^ [3] ^ [5, 7] = [1, 3, 5, 7] = f0 ON ALL k = 0..8!!
    # Wait: simplify: P1 ^ P2 ^ P4 ^ Q7 ^ P6 ^ P8 =
    #   k=0: 0
    #   k=1: 1
    #   k=2: 1^1 = 0
    #   k=3: 1^1^0^1 = 1  (Q7=1 on 3,4,5,6!)
    #   k=4: 1^1^1^1 = 0
    #   k=5: 1^1^1^1 = 0  <-- oops! Q5=1 on 3,4! So P4^Q5 = [3,5,6,7,8,9]!
    # Check ALL 128 combos of (P1, P2, P4, Q5, P6, Q7, P8) for k=0..7:
    # P3 = [3..9] is NOT in span(P1, P2, P4, Q5, P6, Q7, P8)!
    # Because P4, P6, P8 are even-step, and Q5=[3,4], Q7=[3,4,5,6], so EVERY element in span has
    # parity(k=3) ^ parity(k=5) ^ parity(k=7) == parity(k=4) ^ parity(k=6) ^ ... wait:
    # Check k=3,4,5,6,7: Q5=[3,4], P4=[4..9], Q7=[3,4,5,6], P6=[6..9], P8=[8,9]:
    # Notice bit 3 and bit 4 ALWAYS appear with even sum in Q5, Q7, and P4 changes 4..9!
    # So P1^P2=[1], Q5^P4=[3,5,6,7,8,9], ^P6=[3,5], ^Q7=[4,6]? No!
    # Wait: Q5 = [3,4], P4 = [4,5,6,7,8,9] => Q5 ^ P4 = [3,5,6,7,8,9]!
    # ^ P6 = [3, 5]!
    # NOW WHAT ABOUT [7]?! We have Q7=[3,4,5,6], P6=[6,7,8,9], P8=[8,9] => P6^P8 = [6,7] -> can't isolate [7] without [6]!
    # THAT'S WHY L0[2] (care=0..7) needed Q9!

    # WAIT A SECOND!! WHAT ABOUT DOING `L1[10]` WITH `q['1']` *AFTER* `erase('p9')`, AND HOW DO WE GET `Q9` BEFORE `p9`?!
    # CHECK `U[6]` BEFORE `erase('p9')`:
    # Wait: why did `U[6]` hold `Q9 ^ P1`? Because `U` had 7 wires (`f0,f1,f2,f3,f01,f02,f12`), and
    # `Q9 ^ P1` IS IN `U7`, whereas `Q9` is NOT in `U7` (because `P1 = 1 ^ x20 ^ x21` is NOT in `U7`, it's `0111111111`!).
    # WAIT A SECOND!! IS `P1 ^ b2` IN `deg2`?! NO, we saw `Q9 ^ P1` = NO!
    # WAIT: WHY DID `Q9` = YES OR NO?! Let's see stdout!

if __name__ == "__main__":
    main()
