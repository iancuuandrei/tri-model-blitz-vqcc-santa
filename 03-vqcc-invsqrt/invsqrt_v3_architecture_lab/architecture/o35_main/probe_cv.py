# SPDX-License-Identifier: Apache-2.0
"""Explore exact algebraic / shared XOR-AND complexity of:
  - Design D: 1-row HEAD (S = Xhi + C(v) + t=14), exploiting the 49 2-choice don't-cares!
  - Design C1: 2-row HEAD (R16 = Xhi + C_lin(v) + t=15,14), pure quadratic polynomial!
  - Design B: 3-row HEAD (R17 = U[17..20] + cb(v) + t=16,15,14)!
  - Also check END phase debts w24(v1..5, s14) with 3 hidden ANDs / CCZ!
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fast_synth import load_cache, care_bitvecs, gf2_solve_all, min_quad_rank, search_mc

def main():
    v, u13s = load_cache()
    Xs = u13s >> 1
    Xhi = Xs >> 1
    d = 129 + 2 * v
    h = (4096 + Xhi) // d
    R14 = 8192 + Xs - (2 * h + 1) * d
    s13 = (R14 < 0).astype(np.int64)
    vbits = [(v >> i) & 1 for i in range(6)]
    s14 = 1 - (h & 1)
    w23 = (h >> 1) & 1
    w24 = (h >> 2) & 1

    # 1. Check END w24 phase debt with up to 3 hidden ANDs!
    print("=== 1. END w24 phase debt from (v1..5, s14) ===")
    r_w24 = search_mc("END w24(v1..5,s14)", vbits[1:] + [s14], w24, max_hidden=3)
    if r_w24:
        print(f"  w24(v1..5,s14): hidden={r_w24['hidden']} (phase_T={0.5*r_w24['hidden']:.1f}), rk={r_w24['rk']}, bit_cost={r_w24['cost']}")
    else:
        print("  w24(v1..5,s14): not found <= h=3")

    # Wait: check w24 from (v2..5, s14, w23)? No, we don't have w23 on a wire unless we compute it.
    # Wait: what about w24 ^ w23 or paying BOTH m14*w23 and m15*w24 using SHARED hidden ANDs?!
    # Check if w23 and w24 share the same 2 or 3 hidden ANDs on (v1..5, s14)!
    cv23 = care_bitvecs(vbits[1:] + [s14], w23)
    cv24 = care_bitvecs(vbits[1:] + [s14], w24)
    print(f"  care set sizes: w23={cv23[0]}, w24={cv24[0]}")

    # 2. Check Design D: h_cut(v) with 49 2-choice don't-cares!
    print("\n=== 2. Design D: h_cut(v) choices & C(v) = (4096 - h_cut*d) mod 512 ===")
    h_sets = [sorted(set(h[v == vv].tolist())) for vv in range(64)]
    h_lo = np.array([hs[1] if len(hs) == 2 else hs[0] for hs in h_sets], dtype=np.int64)
    h_hi = np.array([hs[1] if len(hs) == 2 else hs[0] + 1 for hs in h_sets], dtype=np.int64)
    is_split = np.array([len(hs) == 2 for hs in h_sets])
    d64 = 129 + 2 * np.arange(64, dtype=np.int64)

    # Check if there exists a choice of h_cut(v) in {h_lo[v], h_hi[v]} such that:
    # (a) h_cut(v) & 1 has degree 1 or 2!
    # Wait: for each v where is_split[v] == False, h_lo[v] and h_hi[v] = h_lo[v] + 1 have OPPOSITE parity!
    # SO h_cut[0] IS 100% FREE ON ALL 49 NON-SPLIT POINTS!
    # Choosing h_cut[0] UNIQUELY FIXES h_cut(v) on all 64 points!!
    print("  NOTE: Since h_hi = h_lo + 1 on all 49 fixed v, choosing parity h_cut[0] on 49 fixed v UNIQUELY determines h_cut(v)!")
    v_split = np.flatnonzero(is_split)
    v_sb = [(v_split >> i) & 1 for i in range(6)]
    r_p0 = search_mc("h_cut[0] on 15 splits", v_sb, h_lo[v_split] & 1, max_hidden=1)
    print(f"  Min complexity of h_cut[0](v) on 15 splits: {r_p0['cost'] if r_p0 else None} (h={r_p0['hidden']}, rk={r_p0['rk']})")

    # WAIT A SECOND!! Check if h_cut(v) itself can be chosen to minimize complexity of h_cut(v) (4 bits)!
    # E.g. what if h_cut(v) is a piecewise-constant / simple function of v[1..5] or v[2..5]?!
    print("\n  Check h_cut(v) = f(v >> 1) (5 bits, 32 pairs) or f(v >> 2) (4 bits, 16 nibbles):")
    for shift in (1, 2, 3):
        ok_all = True
        vals = []
        for g in range(64 >> shift):
            lo_m = max(h_lo[g << shift : (g + 1) << shift])
            hi_m = min(h_hi[g << shift : (g + 1) << shift])
            if lo_m > hi_m:
                ok_all = False
            vals.append((lo_m, hi_m))
        print(f"    shift={shift} ({64>>shift} groups): valid={ok_all}, conflicts={sum(a>b for a,b in vals)}")

    # Look at the 32 pairs (v >> 1): which pairs have lo_m > hi_m?
    bad_pairs = []
    for g in range(32):
        lo_m = max(h_lo[2*g : 2*g+2])
        hi_m = min(h_hi[2*g : 2*g+2])
        if lo_m > hi_m:
            bad_pairs.append((g, (h_lo[2*g], h_hi[2*g]), (h_lo[2*g+1], h_hi[2*g+1])))
    print(f"    shift=1 bad pairs: {bad_pairs}")

    # Check z_sign = h_cut(v) - h as a function of (v[0..5], s13) for h_lo, h_hi, and "match ~s13"!
    # Remember: for fixed v where R14_hi is always >=0 (s13=0), choosing h_cut=h+1 makes z_sign=1=~s13!
    # For fixed v where R14_hi is always <0 (s13=1), choosing h_cut=h makes z_sign=0=~s13!
    h_match = h_lo.copy()
    for vv in range(64):
        if not is_split[vv]:
            s13_vals = set(s13[v == vv].tolist())
            if s13_vals == {0}:
                h_match[vv] = h_hi[vv]  # z_sign = 1 = ~s13
            elif s13_vals == {1}:
                h_match[vv] = h_lo[vv]  # z_sign = 0 = ~s13
    for name, hc_arr in [("h_lo", h_lo), ("h_hi", h_hi), ("h_match", h_match)]:
        z_s = hc_arr[v] - h
        # Check z_s ^ (1 - s13) — where does z_s differ from ~s13?
        diff_v = sorted(set(v[z_s != (1 - s13)].tolist()))
        r_zs = search_mc(f"z_sign({name})", vbits + [s13], z_s, max_hidden=2)
        print(f"  Design D z_sign({name}): differs from ~s13 on {len(diff_v)} v's; "
              f"mc={r_zs['cost'] if r_zs else '>2h'} (h={r_zs['hidden'] if r_zs else '-'}, rk={r_zs['rk'] if r_zs else '-'})")

    # 3. Check Design D: how many bits of C(v) can be computed simply, OR check C(v) for h_lo/h_hi/h_match!
    print("\n=== 3. Design D: Check bit-by-bit complexity of C(v) for h_lo, h_hi, and greedy-simple h_cut ===")
    v64 = np.arange(64, dtype=np.int64)
    v64b = [(v64 >> i) & 1 for i in range(6)]
    for name, hc_arr in [("h_lo", h_lo), ("h_hi", h_hi)]:
        C_arr = (4096 - hc_arr * d64) & 511
        # Check GF(2) degree of each bit C[0..8]
        from prefix import anf
        degs = []
        for b in range(9):
            ts = anf(v64b, (C_arr >> b) & 1, dmax=6)
            degs.append(max((len(t) for t in ts), default=0))
        print(f"  {name}: C[0..8] ANF degrees = {degs}")

    # 4. Check Design C1: Can we decompose R16_lin = Xhi + (q - 30)*d mod 512 using pure arithmetic?
    # Look at (q - 30) * (129 + 2v) = (q - 30) + 2*(q - 30)*v + 128*(q - 30) mod 512
    # Wait: q = v >> 2 (4 bits), v = 4*q + r_v (r_v = 2 bits)!
    # Let's check the EXACT number of partial products and adder bits to add (q - 30)*d to Xhi!
    print("\n=== 4. Design C1 algebraic breakdown of C_lin(v) = (q - 30)*(129 + 2v) mod 512 ===")
    # Check if we write q = v[2] + 2*v[3] + 4*v[4] + 8*v[5]:
    # C_lin(v) = (226 - 60*r_v - 111*q + 2*q*r_v + 8*q^2) mod 512
    q64 = v64 >> 2
    rv64 = v64 & 3
    c_lin = ((q64 - 30) * (129 + 2 * v64)) & 511
    c_chk = (226 - 60 * rv64 - 111 * q64 + 2 * q64 * rv64 + 8 * q64 * q64) & 511
    assert np.array_equal(c_lin, c_chk)
    print("  Verified C_lin(v) = (226 - 60*r_v - 111*q + 2*q*r_v + 8*q^2) mod 512!")
    # Look at bits of 8*q^2 + 2*q*r_v vs linear!
    # Wait: how many bits are in the NONLINEAR part: NL = 8*q^2 + 2*q*r_v (mod 512)?
    # NL = 2*(q*r_v + 4*q^2) -> even! Bits 1..8!
    # Wait: q^2 = v2 + 4*v3 + 16*v4 + 4*v2v3 + 8*v2v4 + 16*v2v5 + 16*v3v4 + 32*v3v5 (mod 64)!
    # And 2*q*r_v = 2*v0*(v2+2v3+4v4+8v5) + 4*v1*(v2+2v3+4v4+8v5)
    # Count ALL pairwise AND products in NL = 2*q*r_v + 8*q^2 (mod 512):
    #   from 8*q^2: v2v3(32), v2v4(64), v2v5(128), v3v4(128), v3v5(256) -> 5 products!
    #   from 2*v0*q: v0v2(2), v0v3(4), v0v4(8), v0v5(16) -> 4 products!
    #   from 4*v1*q: v1v2(4), v1v3(8), v1v4(16), v1v5(32) -> 4 products!
    # Total = 13 pairwise AND products!
    # WAIT A SECOND! Look at the weights of those 13 products:
    #   bit 1 (2):   v0v2
    #   bit 2 (4):   v0v3, v1v2
    #   bit 3 (8):   v0v4, v1v3
    #   bit 4 (16):  v0v5, v1v4
    #   bit 5 (32):  v1v5, v2v3
    #   bit 6 (64):  v2v4
    #   bit 7 (128): v2v5, v3v4
    #   bit 8 (256): v3v5
    # OH!! EACH COLUMN HAS AT MOST 2 PRODUCTS!!
    # So NL = W1 + W2 where:
    #   W1 = 2*v0*q + 64*v2v4 + 128*v2v5 + 256*v3v5 (8 bits, 1 product per bit!)
    #   W2 = 4*v1*q + 32*v2v3 + 128*v3v4 (6 bits!)
    # Wait: even simpler, 2*(v0*q) + 4*(v1*q) + 8*q^2!
    print("  C_lin nonlinear part has ONLY 13 pairwise ANDs (at most 2 per bit column!)")

    # 5. Check Design B: cb(v) = -(7 - v4 - 2*v5)*(129 + 2v) mod 128!
    print("\n=== 5. Design B algebraic breakdown of cb(v) = -(7 - v4 - 2*v5)*(129 + 2v) mod 128 ===")
    # cb(v) = -(4 + ~v4 + 2*~v5)*(1 + 2v) mod 128
    #       = (-4 - 8v - (1-v4) - 2(1-v5) - 2(1-v4)v - 4(1-v5)v) mod 128
    # Let a = 1 - v4, b = 1 - v5:
    #   linear part: -4 - 8*v - a - 2*b
    #   nonlinear: -2*a*v - 4*b*v (mod 128)
    #   Note v = v0 + 2v1 + 4v2 + 8v3 + 16v4 + 32v5:
    #   a*v mod 64 = a*(v0 + 2v1 + 4v2 + 8v3 + 32v5)  (a*v4 = 0! ONLY 5 products!)
    #   b*v mod 32 = b*(v0 + 2v1 + 4v2 + 8v3 + 16v4)  (ONLY 5 products!)
    #   Wait: 2*a*v + 4*b*v = 2*v0*(a+2b) + 4*v1*(a+2b) + 8*v2*(a+2b) + 16*v3*(a+2b) + 64*(a*v5 + b*v4)!
    #   Count ALL products: ONLY 10 products!
    a64 = 1 - ((v64 >> 4) & 1)
    b64 = 1 - ((v64 >> 5) & 1)
    cb = (-(4 + a64 + 2 * b64) * (129 + 2 * v64)) & 127
    cb_chk = (-4 - 8 * v64 - a64 - 2 * b64 - 2 * a64 * (v64 & 15) - 4 * b64 * (v64 & 15) - 64 * (a64 * (1 - b64) + b64 * (1 - a64))) & 127
    assert np.array_equal(cb, cb_chk)
    print("  Verified cb(v) exact formula with ONLY 10 pairwise products!")

if __name__ == "__main__":
    main()
