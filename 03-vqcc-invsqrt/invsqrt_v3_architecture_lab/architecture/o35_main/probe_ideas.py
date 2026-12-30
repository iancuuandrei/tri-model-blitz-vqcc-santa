# SPDX-License-Identifier: Apache-2.0
"""Quantitative probe of all major optimization levers for m=6, F1=5, F2=1 Q35 MAIN."""
import json
import sys
from pathlib import Path
from itertools import combinations
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))

from short_body import front, formula, batches, N
from prefix import anf, compact, solve
from logic import factors

def check_func(name, inputs_list, y, max_d=4):
    """Inspect care set size, conflicts, and ANF degree/rank."""
    r = compact(inputs_list, y)
    if r is None:
        return None
    inp, target, one = r
    # count care states
    key = sum(w.astype(np.int64) << i for i, w in enumerate(inputs_list))
    n_care = len(np.unique(key))
    # try ANF up to degree max_d
    terms = anf(inputs_list, y, dmax=max_d)
    deg = max((len(t) for t in terms), default=0) if terms is not None else -1
    rk = len(factors(terms)[1]) if terms is not None and deg <= 2 else -1
    return dict(name=name, n_vars=len(inputs_list), n_care=n_care, deg=deg, quad_rank=rk, n_terms=len(terms) if terms else -1)

def main():
    db = front(0)
    t_arr, q_arr, c3_arr = formula(0)
    f = ((q_arr + np.minimum(c3_arr, 60) + 1) & ~1) + (t_arr & 1)

    # Collect unique (v, X, R14_hi, R13_hi, w21, w22, w23, w24, w25) across all 3.13M inputs!
    # Wait: R14_hi and R13_hi depend only on (v, U >> 13)!
    # Let's collect unique (v, U >> 13) across all N inputs (at most 64 * 256 = 16384 states!)
    seen = set()
    for sl in batches():
        d0 = db[sl]
        p = d0['p'].astype(np.int64)
        qv = d0['q'].astype(np.int64)
        v = qv - 64
        u = 2 * p + f[(p >> 6) + 8192]
        u13 = (u >> 13) & 255
        keys = (v << 8) | u13
        seen.update(np.unique(keys).tolist())

    keys = np.array(sorted(seen), dtype=np.int64)
    v = keys >> 8
    u13 = keys & 255
    u13s = np.where(u13 >= 128, u13 - 256, u13)
    d = 129 + 2 * v
    # Verify h = ((1<<27) + u) // (d << 15) depends only on u >> 15 = u13s >> 2
    Xhi = u13s >> 2
    X = u13s >> 1
    h = (4096 + Xhi) // d
    # R14 = 2^27 + u - (2h+1)*d*2^14 => R14 >> 13 = 16384 + u13s - (2h+1)*d*2
    r14_13 = 16384 + u13s - (2 * h + 1) * d * 2
    r14_hi = r14_13 >> 1
    s13 = (r14_13 < 0).astype(np.int64)
    w21 = 1 - s13
    r13_hi = r14_13 - (1 - 2 * s13) * d  # exact R13 >> 13 (9-bit signed in [-d, d-1])
    assert np.all(r13_hi >= -d) and np.all(r13_hi < d)
    assert np.all(r13_hi >= -256) and np.all(r13_hi < 256)

    print(f"Total unique (v, U>>13) states: {len(keys)} / 16384")

    # ==========================================================
    # PROBE 1: Reclaiming r[22] (~w21) -> restoring w21 from (v, R13_hi)!
    # ==========================================================
    print("\n=== PROBE 1: Restoring w21 (r[22]) from (v[0..5], top bits of R13_hi) ===")
    vbits = [(v >> i) & 1 for i in range(6)]
    r13bits = [(r13_hi >> i) & 1 for i in range(9)]  # bit 8 is sign of R13 (= ~w20 = r[21])
    for n_top in range(1, 10):
        ins = vbits + r13bits[9 - n_top:]
        res = check_func(f"w21(v, R13[top {n_top}])", ins, w21, max_d=4)
        if res is None:
            # count conflicts
            k = sum(w << i for i, w in enumerate(ins))
            mp = {}
            for kk, ww in zip(k, w21):
                mp.setdefault(int(kk), set()).add(int(ww))
            conf = sum(len(s) > 1 for s in mp.values())
            print(f"  top {n_top} bits of R13_hi (r[{13+9-n_top}..21]): {len(mp)} keys, {conf} conflicts")
        else:
            print(f"  top {n_top} bits of R13_hi (r[{13+9-n_top}..21]): 0 conflicts! {res}")
            break

    # Also check how many v have w21 depending on R13_hi vs constant!
    w21_by_v = [set() for _ in range(64)]
    for vv, b in zip(v, w21):
        w21_by_v[int(vv)].add(int(b))
    const_v = sum(len(s) == 1 for s in w21_by_v)
    split_v = [vv for vv in range(64) if len(w21_by_v[vv]) == 2]
    print(f"  w21 constant for {const_v}/64 values of v, split for {len(split_v)} values: {split_v[:15]}...")
    # For each split v, check the R13_hi ranges for w21=0 vs w21=1!
    for vv in split_v[:10]:
        m0 = (v == vv) & (w21 == 0)
        m1 = (v == vv) & (w21 == 1)
        print(f"    v={vv:2d} (d={129+2*vv:3d}): w21=0 R13_hi=[{r13_hi[m0].min():4d},{r13_hi[m0].max():4d}], "
              f"w21=1 R13_hi=[{r13_hi[m1].min():4d},{r13_hi[m1].max():4d}]")

    # ==========================================================
    # PROBE 2: Exact m=6 care sets & complexity of HEAD's 9 functions!
    # ==========================================================
    print("\n=== PROBE 2: Exact m=6 care sets for HEAD's existing 9 prefix functions ===")
    # Trace R18, R17, R16, R15, R14 exactly as in short_end.py!
    # Recall R18 = 2^27 + u - 3*d*2^18; let's work at >>14 granularity!
    # R18_14 = 8192 + X - 48*d
    R18 = 8192 + X - 48 * d
    s17 = (R18 < 0).astype(np.int64)  # ~w25
    R17 = R18 - (1 - 2 * s17) * 8 * d
    s16 = (R17 < 0).astype(np.int64)  # ~w24
    R16 = R17 - (1 - 2 * s16) * 4 * d
    s15 = (R16 < 0).astype(np.int64)  # ~w23
    R15 = R16 - (1 - 2 * s15) * 2 * d
    s14 = (R15 < 0).astype(np.int64)  # ~w22
    R14 = R15 - (1 - 2 * s14) * d
    assert np.array_equal(R14, r14_hi)
    assert np.array_equal(1 - s17, (h >> 3) & 1)
    assert np.array_equal(1 - s16, (h >> 2) & 1)
    assert np.array_equal(1 - s15, (h >> 1) & 1)
    assert np.array_equal(1 - s14, h & 1)

    # Note: in short_end.py forward, z is bit 23 = bit 9 of R_hi (in the framed coordinate!)
    # Check frame17 (t=17): input is (v5,v4,v3,v2, R18_bit9), target is s17 ^ 1 (= w25)
    # Wait: in head.init, reg[1:] is complemented (c.flip(r[17:])), so z = ~R18[23] initially!
    # After t=17 frame flips r[16..22] by s17 (wait: z is NOT flipped by frame!),
    # z_18 = (R18 >> 9) & 1, z_17 = (R17 >> 9) & 1, z_16 = (R16 >> 9) & 1, z_15 = (R15 >> 9) & 1 (= s14!)
    for name, ins, tgt in [
        ("fwd f17: s17 from (v2..5, R18[9])", vbits[2:] + [(R18 >> 9) & 1], s17),
        ("fwd f16: s17^s16 from (v2..5, R17[9])", vbits[2:] + [(R17 >> 9) & 1], s17 ^ s16),
        ("fwd f15: s16^s15 from (v2..5, R16[9])", vbits[2:] + [(R16 >> 9) & 1], s16 ^ s15),
        ("fwd w23: s15 from (v1..5, s14)", vbits[1:] + [s14], s15),
        ("rev w22: s14 from (v0..5, s13)", vbits + [s13], s14),
        ("rev rot14: s14^s15 from (v1..5, R15[8])", vbits[1:] + [(R15 >> 8) & 1], s14 ^ s15),
        ("rev rot15: s15^s16 from (v1..5, R16[8])", vbits[1:] + [(R16 >> 8) & 1], s15 ^ s16),
        ("rev rot16: s16^s17 from (v1..5, R17[8])", vbits[1:] + [(R17 >> 8) & 1], s16 ^ s17),
        ("rev rot17: s17 from (v2..5, R18[8])", vbits[2:] + [(R18 >> 8) & 1], s17),
        ("END owed14: w23 from (v0..5, s13)", vbits + [s13], 1 - s15),
        ("END owed15: w24 from (v1..5, s13)", vbits[1:] + [s13], 1 - s16),
        ("END owed14: w23 from (v1..5, s14)", vbits[1:] + [s14], 1 - s15),
        ("END owed15: w24 from (v2..5, s14)", vbits[2:] + [s14], 1 - s16),
        ("END owed15: w24 from (v1..5, s14)", vbits[1:] + [s14], 1 - s16),
    ]:
        res = check_func(name, ins, tgt, max_d=5)
        print(" ", res)

    # ==========================================================
    # PROBE 3: Level 1 (3-row HEAD: h_center in {20, 24, 28})
    # ==========================================================
    print("\n=== PROBE 3: Level 1 (3-row HEAD using h_center in {20, 24, 28}) ===")
    # h_center = 28 if (v5=0, v4=0), 24 if (v5=0, v4=1), 20 if (v5=1)
    hc1 = np.where((v >> 5) & 1, 20, np.where((v >> 4) & 1, 24, 28))
    R17_new = 8192 + X - 2 * hc1 * d
    # Check bounds: must have |R17_new| < 8*d so 3 rows (+/-4d, +/-2d, +/-d) reach R14!
    ok1 = np.all((R17_new >= -8 * d) & (R17_new < 8 * d))
    s16_n = (R17_new < 0).astype(np.int64)
    R16_n = R17_new - (1 - 2 * s16_n) * 4 * d
    s15_n = (R16_n < 0).astype(np.int64)
    R15_n = R16_n - (1 - 2 * s15_n) * 2 * d
    s14_n = (R15_n < 0).astype(np.int64)
    R14_n = R15_n - (1 - 2 * s14_n) * d
    print(f"  Level 1 valid: {ok1}, exact R14 match: {np.array_equal(R14_n, R14)}")
    print(f"  R17_new range: [{R17_new.min()}, {R17_new.max()}]")
    print(f"  s14==~w22: {np.array_equal(s14_n, s14)}, s15==~w23: {np.array_equal(s15_n, s15)}")
    print(f"  R17_new[9] determines s16_n with v2..5?", check_func("L1 f16", vbits[2:] + [(R17_new >> 9) & 1], s16_n, 5))
    print(f"  R16_n[9] determines s16_n^s15_n with v2..5?", check_func("L1 f15", vbits[2:] + [(R16_n >> 9) & 1], s16_n ^ s15_n, 5))
    print(f"  R17_new[8] determines s16_n with v1..5?", check_func("L1 rot16", vbits[1:] + [(R17_new >> 8) & 1], s16_n, 5))
    print(f"  R16_n[8] determines s16_n^s15_n with v1..5?", check_func("L1 rot15", vbits[1:] + [(R16_n >> 8) & 1], s16_n ^ s15_n, 5))

    # ==========================================================
    # PROBE 4: Level 2 (2-row HEAD using h_center(v5, v4, v3))
    # ==========================================================
    print("\n=== PROBE 4: Level 2 (2-row HEAD using h_center(v5, v4, v3)) ===")
    # Per octant v >> 3 in 0..7: find valid h_center such that h in [hc-2, hc+1]
    oct_hc = []
    for o in range(8):
        hs = h[(v >> 3) == o]
        hmin, hmax = int(hs.min()), int(hs.max())
        cands = [c for c in range(16, 33) if c - 2 <= hmin and hmax <= c + 1]
        print(f"  octant {o} (v={8*o:2d}..{8*o+7:2d}): h in [{hmin}, {hmax}], valid hc={cands}")
        oct_hc.append(cands[0])
    hc2_table = np.array(oct_hc, dtype=np.int64)
    hc2 = hc2_table[v >> 3]
    R16_2 = 8192 + X - 2 * hc2 * d
    s15_2 = (R16_2 < 0).astype(np.int64)
    R15_2 = R16_2 - (1 - 2 * s15_2) * 2 * d
    s14_2 = (R15_2 < 0).astype(np.int64)
    R14_2 = R15_2 - (1 - 2 * s14_2) * d
    print(f"  Level 2 exact R14 match: {np.array_equal(R14_2, R14)}")
    print(f"  R16_2 range: [{R16_2.min()}, {R16_2.max()}], R16_2>>1 range: [{(R16_2>>1).min()}, {(R16_2>>1).max()}]")
    print(f"  R16_2[9] determines s15_2 with v2..5?", check_func("L2 f15(v2..5,z)", vbits[2:] + [(R16_2 >> 9) & 1], s15_2, 5))
    print(f"  R16_2[9] determines s15_2 with v1..5?", check_func("L2 f15(v1..5,z)", vbits[1:] + [(R16_2 >> 9) & 1], s15_2, 5))
    print(f"  R16_2[8] determines s15_2 with v1..5?", check_func("L2 rot15(v1..5,r22)", vbits[1:] + [(R16_2 >> 8) & 1], s15_2, 5))
    # Also check how complex C2(v) = (4096 - hc2 * d) mod 512 is!
    C2 = (4096 - hc2_table[np.arange(64) >> 3] * (129 + 2 * np.arange(64))) & 511
    v64 = np.arange(64, dtype=np.int64)
    v64bits = [(v64 >> i) & 1 for i in range(6)]
    print("  Level 2 C2(v) = (4096 - hc2(v3..5)*d) mod 512 bit-by-bit ANF:")
    for b in range(9):
        res = check_func(f"C2[{b}]", v64bits, (C2 >> b) & 1, max_d=6)
        print("   ", res)

    # ==========================================================
    # PROBE 5: Level 3 (1-row HEAD: S = Xhi + C(v), ONLY t=14!)
    # ==========================================================
    print("\n=== PROBE 5: Level 3 (1-row HEAD: S = Xhi + C(v), ONLY t=14!) ===")
    # Check h_cut(v) with 15 mandatory and 49 flexible choices!
    h_sets = [sorted(set(h[v == vv].tolist())) for vv in range(64)]
    h_cut_lo = np.array([hs[1] if len(hs) == 2 else hs[0] for hs in h_sets], dtype=np.int64)
    h_cut_hi = np.array([hs[1] if len(hs) == 2 else hs[0] + 1 for hs in h_sets], dtype=np.int64)
    # Verify both extremes!
    for label, hc3 in [("h_cut_lo (z=0 on fixed)", h_cut_lo), ("h_cut_hi (z=1 on fixed)", h_cut_hi)]:
        S = Xhi + 4096 - hc3[v] * d
        z3 = (S < 0).astype(np.int64)
        R14_3 = 2 * S + (X & 1) + (2 * z3 - 1) * d
        w22_rec = (hc3[v] - z3) & 1
        assert np.all(S >= -256) and np.all(S < 256), (label, S.min(), S.max())
        assert np.array_equal(R14_3, R14)
        assert np.array_equal(w22_rec, h & 1)
        print(f"  {label}: VERIFIED! S in [{S.min()}, {S.max()}] (exact 9-bit signed!)")

    # Check if we can make (h_cut & 1) ultra-simple using the 49 don't-cares!
    mand = np.array([len(hs) == 2 for hs in h_sets])
    v_m = np.flatnonzero(mand)
    y_m = h_cut_lo[v_m] & 1
    vm_bits = [(v_m >> i) & 1 for i in range(6)]
    print("  h_cut(v) & 1 on 15 mandatory points:", check_func("h_cut[0] (15 pts)", vm_bits, y_m, max_d=5))
    for b in range(4):
        print(f"  h_cut[{b}] on 15 mandatory points:", check_func(f"h_cut[{b}] (15 pts)", vm_bits, (h_cut_lo[v_m] >> b) & 1, max_d=5))

if __name__ == "__main__":
    main()
