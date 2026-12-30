# SPDX-License-Identifier: Apache-2.0
"""Evaluate and compare exact care sets, bit widths, and arithmetic structures
of HEAD Designs A (4-row), B (3-row h_2bit), C1 (2-row h_lin), C2 (2-row h_3bit_fix),
and D (1-row h_cut), plus check available solvers."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))

from short_body import front, formula, batches
from prefix import anf, compact
from logic import factors

def check_fn(name, ins, y, dmax=5):
    r = compact(ins, y)
    if r is None:
        key = sum(w.astype(np.int64) << i for i, w in enumerate(ins))
        mp = {}
        for kk, yy in zip(key, y):
            mp.setdefault(int(kk), set()).add(int(yy))
        conf = sum(len(s) > 1 for s in mp.values())
        return f"{name}: CONFLICTS={conf} ({len(mp)} keys)"
    key = sum(w.astype(np.int64) << i for i, w in enumerate(ins))
    nc = len(np.unique(key))
    terms = anf(ins, y, dmax=dmax)
    if terms is None:
        return f"{name}: n={len(ins)} care={nc} deg>{dmax}"
    deg = max((len(t) for t in terms), default=0)
    rk = len(factors(terms)[1]) if deg <= 2 else -1
    return f"{name}: n={len(ins)} care={nc} deg={deg} rk={rk} terms={len(terms)}"

def main():
    for pkg in ("pysat", "z3", "scipy", "ortools", "highspy"):
        try:
            __import__(pkg)
            print(f"pkg {pkg}: AVAILABLE")
        except Exception as e:
            print(f"pkg {pkg}: missing ({e})")

    db = front(0)
    t_arr, q_arr, c3_arr = formula(0)
    f = ((q_arr + np.minimum(c3_arr, 60) + 1) & ~1) + (t_arr & 1)
    seen = set()
    for sl in batches():
        d0 = db[sl]
        p = d0['p'].astype(np.int64)
        v = d0['q'].astype(np.int64) - 64
        u = 2 * p + f[(p >> 6) + 8192]
        seen.update(np.unique((v << 7) | ((u >> 14) & 127)).tolist())
    keys = np.array(sorted(seen), dtype=np.int64)
    v = keys >> 7
    X = keys & 127
    Xs = np.where(X >= 64, X - 128, X)
    Xhi = Xs >> 1
    d = 129 + 2 * v
    h = (4096 + Xhi) // d
    R14 = 8192 + Xs - (2 * h + 1) * d
    s13 = (R14 < 0).astype(np.int64)
    vbits = [(v >> i) & 1 for i in range(6)]
    w22 = h & 1
    w23 = (h >> 1) & 1
    w24 = (h >> 2) & 1

    # ------------------------------------------------------------
    # DESIGN B: 3-row HEAD with h_2bit = 28 - 4*(v >> 4)
    # ------------------------------------------------------------
    print("\n=== DESIGN B: 3-row HEAD, h_2bit = 28 - 4*(v>>4) ===")
    hb = 28 - 4 * (v >> 4)
    R17b = 8192 + Xs - 2 * hb * d
    s16b = (R17b < 0).astype(np.int64)
    R16b = R17b - (1 - 2 * s16b) * 4 * d
    s15b = (R16b < 0).astype(np.int64)
    R15b = R16b - (1 - 2 * s15b) * 2 * d
    s14b = (R15b < 0).astype(np.int64)
    R14b = R15b - (1 - 2 * s14b) * d
    assert np.array_equal(R14b, R14)
    assert np.array_equal(1 - s14b, w22)
    assert np.array_equal(1 - s15b, w23)
    assert np.array_equal((1 - s16b) ^ vbits[4], w24)
    print(f"  Verified R14, w22=~s14, w23=~s15, w24=(~s16)^v4! R17b in [{R17b.min()}, {R17b.max()}]")
    print(" ", check_fn("B fwd f16(v2..5, R17[9])", vbits[2:] + [(R17b >> 9) & 1], s16b))
    print(" ", check_fn("B fwd f16(v3..5, R17[9])", vbits[3:] + [(R17b >> 9) & 1], s16b))
    print(" ", check_fn("B fwd f15(v2..5, R16[9])", vbits[2:] + [(R16b >> 9) & 1], s16b ^ s15b))
    print(" ", check_fn("B fwd w23(v1..5, s14)", vbits[1:] + [s14b], s15b))
    print(" ", check_fn("B rev rot14(v1..5, R15[8])", vbits[1:] + [(R15b >> 8) & 1], s14b ^ s15b))
    print(" ", check_fn("B rev rot15(v1..5, R16[8])", vbits[1:] + [(R16b >> 8) & 1], s15b ^ s16b))
    print(" ", check_fn("B rev rot16(v1..5, R17[8])", vbits[1:] + [(R17b >> 8) & 1], s16b))
    print(" ", check_fn("B rev rot16(v2..5, R17[8])", vbits[2:] + [(R17b >> 8) & 1], s16b))
    # Check bits of init_B = (-(7 - (v>>4))*d) mod 128 on v[0..5]
    v64 = np.arange(64, dtype=np.int64)
    v64b = [(v64 >> i) & 1 for i in range(6)]
    cb = (-(7 - (v64 >> 4)) * (129 + 2 * v64)) & 127
    print("  init_B constant (- (7-(v>>4))*d mod 128) bit ANFs:")
    for b in range(7):
        print("   ", check_fn(f"cb[{b}]", v64b, (cb >> b) & 1, 6))

    # ------------------------------------------------------------
    # DESIGN C1: 2-row HEAD with h_lin = 30 - (v >> 2)
    # ------------------------------------------------------------
    print("\n=== DESIGN C1: 2-row HEAD, h_lin = 30 - (v>>2) ===")
    hc1 = 30 - (v >> 2)
    R16c = 8192 + Xs - 2 * hc1 * d
    s15c = (R16c < 0).astype(np.int64)
    R15c = R16c - (1 - 2 * s15c) * 2 * d
    s14c = (R15c < 0).astype(np.int64)
    R14c = R15c - (1 - 2 * s14c) * d
    assert np.array_equal(R14c, R14)
    assert np.array_equal((1 - s14c) ^ vbits[2], w22)
    assert np.array_equal(vbits[3] ^ (1 - s15c) ^ (vbits[2] & s14c), w23)
    print(f"  Verified R14, w22=(~s14)^v2, w23=v3^(~s15)^(v2&s14)! R16c in [{R16c.min()}, {R16c.max()}]")
    # Check w24 in terms of (v2, v3, v4, s14c, s15c)!
    print(" ", check_fn("C1 w24(v2..4, s14c, s15c)", vbits[2:5] + [s14c, s15c], w24))
    print(" ", check_fn("C1 fwd f15(v2..5, R16[9])", vbits[2:] + [(R16c >> 9) & 1], s15c))
    print(" ", check_fn("C1 fwd f15(v1..5, R16[9])", vbits[1:] + [(R16c >> 9) & 1], s15c))
    print(" ", check_fn("C1 fwd f15(v0..5, R16[9])", vbits + [(R16c >> 9) & 1], s15c))
    print(" ", check_fn("C1 fwd f15^z(v2..5, R16[9])", vbits[2:] + [(R16c >> 9) & 1], s15c ^ ((R16c >> 9) & 1)))
    print(" ", check_fn("C1 fwd unframe s15c(v1..5, s14c)", vbits[1:] + [s14c], s15c))
    print(" ", check_fn("C1 fwd unframe s15c(v2..5, s14c)", vbits[2:] + [s14c], s15c))
    print(" ", check_fn("C1 rev s14c(v0..5, s13)", vbits + [s13], s14c))
    print(" ", check_fn("C1 rev rot14(v1..5, R15[8])", vbits[1:] + [(R15c >> 8) & 1], s14c ^ s15c))
    print(" ", check_fn("C1 rev rot15(v1..5, R16[8])", vbits[1:] + [(R16c >> 8) & 1], s15c))
    print(" ", check_fn("C1 rev rot15(v2..5, R16[8])", vbits[2:] + [(R16c >> 8) & 1], s15c))
    print(" ", check_fn("C1 rev rot15(v0..5, R16[8])", vbits + [(R16c >> 8) & 1], s15c))
    cc1 = (-(30 - (v64 >> 2)) * (129 + 2 * v64)) & 511
    print("  init_C1 constant (-(30-(v>>2))*d mod 512) bit ANFs:")
    for b in range(9):
        print("   ", check_fn(f"cc1[{b}]", v64b, (cc1 >> b) & 1, 6))

    # ------------------------------------------------------------
    # DESIGN C2: 2-row HEAD with h_3bit_fix = 29 - 2*(v>>3) + (v5==v4==v3)
    # ------------------------------------------------------------
    print("\n=== DESIGN C2: 2-row HEAD, h_3bit_fix = 29 - 2*(v>>3) + (v5==v4==v3) ===")
    eq3 = (((v >> 5) & 1) == ((v >> 4) & 1)) & (((v >> 4) & 1) == ((v >> 3) & 1))
    hc2 = 29 - 2 * (v >> 3) + eq3.astype(np.int64)
    R16c2 = 8192 + Xs - 2 * hc2 * d
    s15c2 = (R16c2 < 0).astype(np.int64)
    R15c2 = R16c2 - (1 - 2 * s15c2) * 2 * d
    s14c2 = (R15c2 < 0).astype(np.int64)
    R14c2 = R15c2 - (1 - 2 * s14c2) * d
    print(f"  Valid R14 match? {np.array_equal(R14c2, R14)}, R16c2 in [{R16c2.min()}, {R16c2.max()}]")
    print(f"  R16c2 fits in 10 bits [-512,511]? {R16c2.min()>=-512 and R16c2.max()<512}")
    print(" ", check_fn("C2 fwd f15(v2..5, R16[9])", vbits[2:] + [(R16c2 >> 9) & 1], s15c2))
    print(" ", check_fn("C2 fwd unframe s15c2(v1..5, s14c2)", vbits[1:] + [s14c2], s15c2))
    print(" ", check_fn("C2 rev rot14(v1..5, R15[8])", vbits[1:] + [(R15c2 >> 8) & 1], s14c2 ^ s15c2))
    print(" ", check_fn("C2 rev rot15(v1..5, R16[8])", vbits[1:] + [(R16c2 >> 8) & 1], s15c2))
    eq3_64 = (((v64 >> 5) & 1) == ((v64 >> 4) & 1)) & (((v64 >> 4) & 1) == ((v64 >> 3) & 1))
    hc2_64 = 29 - 2 * (v64 >> 3) + eq3_64.astype(np.int64)
    cc2 = (-hc2_64 * (129 + 2 * v64)) & 511
    print("  init_C2 constant (-hc2*d mod 512) bit ANFs:")
    for b in range(9):
        print("   ", check_fn(f"cc2[{b}]", v64b, (cc2 >> b) & 1, 6))

    # ------------------------------------------------------------
    # DESIGN C3: 2-row HEAD with h_c3 = [30, 27, 24, 22, 20, 19, 18, 17][v>>3] -> check fits10!
    # Wait: oct 0 had 30 -> [-445, 515], oct 2 had 24 -> [-255, 515], oct 4 had 20 -> [-128, 514]
    # What about 2*h_c3 = 2*hc2 + 1 (half-integer center = odd multiple of d?!)
    # WAIT A SECOND!! CHECK HALF-INTEGER CENTERS (2*hc + 1)*d!!
    # ------------------------------------------------------------
    print("\n=== Check C3: h_c3 using v[3..5] = [30, 27, 25, 22, 21, 19, 18, 17] ===")
    # Check if 2*R16 = 8192 + X - M(v)*d where M(v) is EVEN vs ODD!
    # Wait: if we start at R16_even = 8192 + X - (2*hc)*d, then R16_even is in [-512, 511] if we shift by 0!
    # Check if ANY 4-bit function hc4(v2..5) makes R16 fit in [-512, 511] with TINY degree!
    # From probe_head_math, valid fits10 hc per nibble (v>>2):
    nib_cands = []
    for nib in range(16):
        m = (v >> 2) == nib
        hs = h[m]
        cands = []
        for c in range(16, 33):
            if c - 2 <= hs.min() and hs.max() <= c + 1:
                R = 8192 + Xs[m] - 2 * c * d[m]
                if R.min() >= -512 and R.max() < 512:
                    cands.append(c)
        nib_cands.append(cands)
    print("  Nibble fits10 hc candidates:", nib_cands)
    # Try simple formula hc = 31 - (v>>2) + corr:
    # Look at nib_cands vs 31 - nib:
    # nib 0:31(ok), 1:30(ok), 2:29(no,27/28), 3:28(no,26/27), 4:27(no,25), 5:26(no,23/24)...
    # Try picking hc from nib_cands so hc = 16 + (4-bit simple function of nib)!
    import itertools
    best_deg = (99, None)
    n16 = np.arange(16, dtype=np.int64)
    n16b = [(n16 >> i) & 1 for i in range(4)]
    for choice in itertools.product(*nib_cands):
        arr = np.array(choice, dtype=np.int64)
        # sum of ANF degrees of the 4 bits of (arr - 16)
        tot_d = 0
        tot_t = 0
        for b in range(4):
            ts = anf(n16b, ((arr - 16) >> b) & 1, dmax=4)
            tot_d += max((len(t) for t in ts), default=0)
            tot_t += len(ts)
        if (tot_d, tot_t) < best_deg[:2]:
            best_deg = (tot_d, tot_t, choice)
    print("  Best nibble fits10 hc (min bit-ANF deg, terms):", best_deg)
    # Check 31 - nib - something simple!
    hc_n = np.array(best_deg[2], dtype=np.int64)
    for b in range(4):
        print("   ", check_fn(f"hc_n[{b}]", n16b, ((hc_n - 16) >> b) & 1, 4))

if __name__ == "__main__":
    main()
