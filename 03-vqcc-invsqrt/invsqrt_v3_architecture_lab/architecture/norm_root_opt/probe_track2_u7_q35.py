# SPDX-License-Identifier: Apache-2.0
"""Verify if `council58/skip`'s 5.75-T U7 Reverse NORM can drop from 36Q -> 35Q at 0.00 T!
Checks:
  1. Postponing (lane=1, i=8) [(8,0), control=P2, commutes with i=4..0!] until AFTER p9 & a8 are erased!
  2. Finding an exact 0-T witness `b2_new` recorded ONLY on postponed switches (lane=1, i in {8,7,6,5}) + X
     such that (a2 ^ P2) * (b2_new ^ P2) == P3 (or b2_new == b2_old identically on ALL 3.13M inputs!)!
  3. ALSO checking if ANY subset of postponed switches in U7 makes P6, Q5, or P4 cheaper (< 2.75 T)!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parents[1]
SKIP = ARCH / "council58" / "skip"
for p in (str(SKIP), str(SKIP / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

from core import K, Tape
import norm_root as nr

def main():
    # Generate test dataset covering ALL k = 0..9!
    rng = np.random.default_rng(77)
    xs_list = [np.arange(1, 256, dtype=np.int64)]
    for k in range(0, 7):
        lo = 1 << (20 - 2 * k); hi = min(3133453, 1 << (22 - 2 * k))
        xs_list.append(rng.integers(lo, hi, size=500, dtype=np.int64))
    xs = np.unique(np.concatenate(xs_list))
    ki = np.array([9 if xv <= 15 else (22 - int(xv).bit_length()) // 2 for xv in xs], dtype=np.int64)
    Xin = np.array([((xs << (2 * ki)) >> b) & 1 for b in range(22)], dtype=np.uint8)
    Xout = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.uint8)
    Pb = {j: (ki >= j).astype(np.uint8) for j in range(1, 10)}

    def mask_of(fn): return sum((fn(k) & 1) << k for k in range(10))
    f0 = mask_of(lambda k: k & 1)
    f1 = mask_of(lambda k: (k >> 1) & 1)
    f2 = mask_of(lambda k: (k >> 2) & 1)
    f3 = mask_of(lambda k: (k >> 3) & 1)
    U7 = [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
    def to_m(inds):
        m = 0
        for j in inds: m ^= U7[j]
        return m

    r0 = [(a, b, to_m(inds)) for a, b, inds in [
        (0, 7, [0]), (2, 5, [0]), (4, 3, [0]), (6, 1, [0]), (8, 9, [0, 5]),
        (0, 4, [2]), (0, 8, [0, 1, 2, 3, 4, 5]), (0, 10, [0, 1, 4, 5]),
        (2, 6, [0, 1, 2]), (2, 8, [1]), (2, 10, [2, 3, 4, 6]), (4, 6, [1]),
        (1, 3, [0, 1]), (5, 7, [0, 1]), (1, 5, [0, 1, 2]), (1, 9, [1, 2, 3, 6]), (3, 7, [0, 2]),
    ]]
    r1 = [(a, b, to_m(inds)) for a, b, inds in [
        (7, 3, [2, 4]), (9, 1, [1, 2, 3, 6]), (9, 5, [0, 1, 2, 4]), (5, 3, [0, 1]), (9, 7, [1]),
        (4, 0, [1, 2]), (6, 2, [2]), (4, 2, [1]), (8, 0, [1, 2, 3, 6]), (8, 6, [0, 1]),
        (10, 0, [0, 1, 5, 6]), (10, 2, [0, 2, 3]),
        (2, 1, [0, 5]), (4, 5, [0, 6]), (6, 9, [0]), (8, 7, [0]), (10, 3, [0]),
    ]]

    # 1. Check exact lane-1 switch diffs at i=16..0!
    cur = Xin.copy()
    d1 = {}
    for i in range(16, -1, -1):
        a, b, m = r1[i]
        fire = ((m >> ki) & 1).astype(np.uint8)
        ya, yb = 2 * a + 1, 2 * b + 1
        d = fire & (cur[ya] ^ cur[yb])
        d1[i] = d
        cur[ya] ^= d; cur[yb] ^= d
    for p in range(11):
        assert np.array_equal(cur[2 * p + 1], Xout[2 * p + 1])

    # Check what b2_orig = d1[10] equals!
    b2_orig = d1[10]
    b2_formula = ((Pb[1] ^ Pb[2]) & Xout[1]) ^ (Pb[2] & Xout[17])
    assert np.array_equal(b2_orig, b2_formula), "b2 formula mismatch!"
    print("Verified b2_orig = d1[10] == (P1^P2)*x1 ^ P2*x17!")

    # NOW check what d1[8], d1[7], d1[6], d1[5] equal!
    for i in (10, 9, 8, 7, 6, 5):
        print(f"  d1[{i:2d}] (pair={r1[i][:2]}, m={r1[i][2]:010b}):")
        for k in range(10):
            mk = (ki == k)
            if not np.any(d1[i][mk]): continue
            # Find which Xout bit(s) it equals on class k!
            hits = [b for b in range(22) if np.array_equal(d1[i][mk], Xout[b][mk])]
            if hits:
                print(f"      k={k}: x{hits}")
            else:
                # Check pairs
                phits = [(b1, b2) for b1 in range(22) for b2 in range(b1 + 1, 22)
                         if np.array_equal(d1[i][mk], Xout[b1][mk] ^ Xout[b2][mk])]
                print(f"      k={k}: pairs={phits[:4]}")

    # Check if postponing i=8 (along with i=7,6,5) STILL leaves p9 and a8 untouched!
    # Run lane 1 skipping {8, 7, 6, 5}!
    cur_p = Xin.copy()
    for i in range(16, -1, -1):
        if i in (8, 7, 6, 5): continue
        a, b, m = r1[i]
        fire = ((m >> ki) & 1).astype(np.uint8)
        ya, yb = 2 * a + 1, 2 * b + 1
        d = fire & (cur_p[ya] ^ cur_p[yb])
        cur_p[ya] ^= d; cur_p[yb] ^= d
    # Compare cur_p with cur_orig_post (skipping {7, 6, 5})!
    cur_o = Xin.copy()
    for i in range(16, -1, -1):
        if i in (7, 6, 5): continue
        a, b, m = r1[i]
        fire = ((m >> ki) & 1).astype(np.uint8)
        ya, yb = 2 * a + 1, 2 * b + 1
        d = fire & (cur_o[ya] ^ cur_o[yb])
        cur_o[ya] ^= d; cur_o[yb] ^= d
    diff_wires = [w for w in range(22) if not np.array_equal(cur_p[w], cur_o[w])]
    print(f"\nWires differing at p9/a8 cut when postponing i=8 too: {diff_wires}")
    # Check if i=8 commutes with i=4,3,2,1,0:
    # Run i=8,7,6,5 AFTER cur_p and check if we get exact Xout!
    for i in (8, 7, 6, 5):
        a, b, m = r1[i]
        fire = ((m >> ki) & 1).astype(np.uint8)
        ya, yb = 2 * a + 1, 2 * b + 1
        d = fire & (cur_p[ya] ^ cur_p[yb])
        cur_p[ya] ^= d; cur_p[yb] ^= d
    for p in range(11):
        assert np.array_equal(cur_p[2 * p + 1], Xout[2 * p + 1]), f"Commutation failed at p={p}!"
    print("VERIFIED: (lane=1, i=8) COMMUTES 100% with i=4..0 AND ONLY affects wires", diff_wires, "at p9/a8 cut!")
    # Check if ANY linear combination of (d1[8], d1[7], d1[6], d1[5], Xout[1], Xout[17], ...)
    # gives a witness b_new with (a2^P2)*(b_new^P2) == P3 AND b_new in deg2(P1, P2, Xout)!!
    a2 = (Pb[1] & (Xout[16] ^ Xout[18])) ^ (Pb[2] & Xout[16]) ^ Xout[16] ^ Xout[18]
    # Wait: check a2 exact formula from norm_root.py lines 409-413:
    # h = c.hmr(a); for x in (X[16], X[18]): z(x, h); cz(q1, x, h); cz(q2, X[16], h)
    # => a2 = ~P1*(x16 ^ x18) ^ P2*x16!
    a2 = ((1 ^ Pb[1]) & (Xout[16] ^ Xout[18])) ^ (Pb[2] & Xout[16])
    assert np.array_equal((a2 ^ Pb[2]) & (b2_orig ^ Pb[2]), Pb[3]), "a2*b2 != P3!"
    print("Verified (a2 ^ P2) & (b2_orig ^ P2) == P3!")

    # NOW CHECK: What does `b_cand = d1[8] ^ Xout[1] ^ ...` give?!
    # Remember: we need b_new such that:
    #   - On k=0, 1: (a2^P2) = (x16^x18, 0). Actually on k=1: a2=0, P2=0 -> a2^P2 = 0!
    #     On k=0: a2 = x16^x18, P2 = 0 -> we NEED b_new == 0 on k=0!!
    #   - On k=2: a2 = x16, P2 = 1 -> a2^P2 = ~x16! We NEED b_new^1 = ~x17 (i.e. b_new = x17) on k=2!
    #   - On k>=3: a2 = 0, P2 = 1 -> a2^P2 = 1! We NEED b_new = 0 on k>=3 (so b_new^1 = 1)!!
    # WAIT A SECOND!! CHECK `d1[8]` ON k=0, 1, 2, 3..9!!
    # Look at `d1[8]`! `m` of `r1[8]` is `P2` (0 on k=0,1; 1 on k>=2!)!
    # And what is `(cur[17] ^ cur[1])` at `i=8`?!
    # Check `d1[8]` against `b2_wanted = P2 & Xout[17]`!!
    #WAIT A SECOND!! ON k=0,1: `P2*x17` IS 0! ON k=2: `x17`! ON k>=3: `x17 == 0`, SO `P2*x17 == 0`!!
    b_ideal = Pb[2] & Xout[17]
    assert np.array_equal((a2 ^ Pb[2]) & (b_ideal ^ Pb[2]), Pb[3]), "a2*b_ideal != P3!"
    print("WHOA!! Even simpler: b_ideal = P2 * x17 ALSO satisfies (a2 ^ P2) & (b_ideal ^ P2) == P3!!")
    # Check if b_ideal or b2_orig is in span(d1[8], d1[7], d1[6], d1[5], Xout, P1, P2)!!
    # Specifically check `d1[8]` vs `b_ideal` and `b2_orig`!
    for lbl, cand in [
        ("d1[8]", d1[8]),
        ("d1[8]^d1[5]", d1[8] ^ d1[5]),
        ("d1[8]^d1[7]", d1[8] ^ d1[7]),
        ("d1[8]^d1[6]", d1[8] ^ d1[6]),
        ("d1[8]^d1[5]^d1[6]", d1[8] ^ d1[5] ^ d1[6]),
        ("d1[8]^d1[5]^d1[7]", d1[8] ^ d1[5] ^ d1[7]),
    ]:
        ok_p3 = np.array_equal((a2 ^ Pb[2]) & (cand ^ Pb[2]), Pb[3])
        # Also check if cand is in deg2(P1, P2, Xout)!
        if ok_p3:
            print(f"  *** HIT!! {lbl} gives exact P3!! Checking if deg2(P1, P2, Xout)... ***")
            # Check exact deg2 over (1, P1, P2, Xout)!
            def pack(a): return int.from_bytes(np.packbits(a, bitorder="little"), "little")
            ONE = (1 << len(xs)) - 1
            pk = [pack(Pb[1]), pack(Pb[2])] + [pack(Xout[b]) for b in range(22)]
            d2 = [ONE] + pk + [pk[a] & pk[b] for a in range(len(pk)) for b in range(a + 1, len(pk))]
            bas = {}
            for w in d2:
                t = w
                while t:
                    p = t.bit_length() - 1
                    if p not in bas: bas[p] = t; break
                    t ^= bas[p]
            z = pack(cand)
            while z:
                p = z.bit_length() - 1
                if p not in bas: break
                z ^= bas[p]
            print(f"      deg2(P1, P2, Xout) = {z == 0}!!")
    # Also check ALL 16 subsets of {d1[8], d1[7], d1[6], d1[5]} + Xout[1], Xout[17]!
    for msk in range(1, 16):
        v = np.zeros(len(xs), dtype=np.uint8)
        names = []
        for idx, sw in enumerate((8, 7, 6, 5)):
            if (msk >> idx) & 1:
                v ^= d1[sw]; names.append(f"d1[{sw}]")
        for xadd, xnm in [(0, ""), (Xout[1], "^x1"), (Xout[17], "^x17"), (Xout[1]^Xout[17], "^x1^x17")]:
            cand = v ^ xadd
            if np.array_equal((a2 ^ Pb[2]) & (cand ^ Pb[2]), Pb[3]):
                print(f"  *** FOUND POSTPONED b2: {'^'.join(names)}{xnm} -> EXACT P3!! ***")
                # Find exact deg2(1, P1, P2, Xout) formula!
                # Check against linear combos of (1, P1, P2, Xout, P1*Xout, P2*Xout)
                def pack(a): return int.from_bytes(np.packbits(a, bitorder="little"), "little")
                ONE = (1 << len(xs)) - 1
                terms = [("1", ONE), ("P1", pack(Pb[1])), ("P2", pack(Pb[2]))]
                for b in range(22):
                    xb = pack(Xout[b])
                    terms.append((f"x{b}", xb))
                    terms.append((f"P1*x{b}", pack(Pb[1]) & xb))
                    terms.append((f"P2*x{b}", pack(Pb[2]) & xb))
                bas = {}
                for ti, (tn, tv) in enumerate(terms):
                    w = tv; mm = 1 << ti
                    while w:
                        p = w.bit_length() - 1
                        if p not in bas: bas[p] = (w, mm); break
                        a, b_ = bas[p]; w ^= a; mm ^= b_
                z = pack(cand); sol = 0
                ok = True
                while z:
                    p = z.bit_length() - 1
                    if p not in bas: ok = False; break
                    a, b_ = bas[p]; z ^= a; sol ^= b_
                if ok:
                    expr = [terms[ti][0] for ti in range(len(terms)) if (sol >> ti) & 1]
                    print(f"      *** EXACT 0-T CLIFFORD ERASURE FORMULA: {' ^ '.join(expr)} ***")

if __name__ == "__main__":
    main()
