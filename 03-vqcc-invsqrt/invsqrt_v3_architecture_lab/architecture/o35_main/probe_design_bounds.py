# SPDX-License-Identifier: Apache-2.0
"""Quantitative audit of alternative HEAD architectures (Design B, Design C1, Design D)
for m=6, Q=35, verifying exact gate-level lower bounds and costs vs baseline HEAD (91.00 T).
"""
import sys
from pathlib import Path
from itertools import combinations
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fast_synth import load_cache, care_bitvecs


def anf_deg(vals, n):
    """Exact ANF degree of a truth table of length 2^n."""
    a = np.asarray(vals, dtype=np.uint8).copy()
    for i in range(n):
        step = 1 << i
        a = a.reshape(-1, 2, step)
        a[:, 1, :] ^= a[:, 0, :]
        a = a.reshape(-1)
    idx = np.flatnonzero(a)
    if len(idx) == 0:
        return 0
    return max(int(int(x).bit_count()) for x in idx)


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1; Xhi = Xs >> 1; d = 129 + 2 * v
    h = (4096 + Xhi) // d
    vbits = [(v >> i) & 1 for i in range(6)]

    # Verify h ranges per (v5, v4)
    print("=== 1. Exact h = (4096 + Xhi)//d ranges by (v5, v4) on legal m=6 domain ===", flush=True)
    for v5 in (0, 1):
        m5 = (vbits[5] == v5)
        print(f"  v5={v5}: h in [{int(h[m5].min())}, {int(h[m5].max())}] ({len(np.unique(h[m5]))} values)", flush=True)
        for v4 in (0, 1):
            m = m5 & (vbits[4] == v4)
            print(f"    v5={v5}, v4={v4}: h in [{int(h[m].min())}, {int(h[m].max())}] ({len(np.unique(h[m]))} values)", flush=True)

    # Design B: h_B = 28 - 4*v4 - 8*v5 -> R17_B = 8192 + Xs - 2*h_B*d
    print("\n=== 2. Design B (3-row HEAD, h_B = 28 - 4*v4 - 8*v5) ===", flush=True)
    vv = np.arange(64, dtype=np.int64)
    dd = 129 + 2 * vv
    v4a = (vv >> 4) & 1; v5a = (vv >> 5) & 1
    # R17_B = 2^27 + U - 8*(7 - v4 - 2*v5)*d*2^14 -> in 2^17 units: (1024 + U_hi4) - (7 - v4 - 2*v5)*d
    # Wait: (7 - v4 - 2*v5)*d = (8 - 1 - v4 - 2*v5)*d = 8*d - (1 + v4 + 2*v5)*d
    # So modulo 128 (7 bits: r17..r22, z): - (7 - v4 - 2*v5)*d mod 128 = (1 + v4 + 2*v5)*d - 8*d mod 128!
    M_B = (-(7 - v4a - 2 * v5a) * dd) & 127
    degs_B = [anf_deg((M_B >> b) & 1, 6) for b in range(7)]
    print(f"  M_B(v) = -(7 - v4 - 2*v5)*d mod 128: bit ANF degrees = {degs_B} (max deg = {max(degs_B)})", flush=True)
    hB = 28 - 4 * vbits[4] - 8 * vbits[5]
    R17B = 8192 + Xs - 2 * hB * d
    s16B = (R17B < 0).astype(np.int64)
    R16B = R17B - (1 - 2 * s16B) * 4 * d
    s15B = (R16B < 0).astype(np.int64)
    R15B = R16B - (1 - 2 * s15B) * 2 * d
    s14B = (R15B < 0).astype(np.int64)
    R14B = R15B - (1 - 2 * s14B) * d
    R14_ref = 8192 + Xs - (2 * h + 1) * d
    print(f"  R17B in [{int(R17B.min())}, {int(R17B.max())}], exact R14 match = {np.array_equal(R14B, R14_ref)}", flush=True)
    # Check bit degrees of f16B, f15B, w23B, rot16B, rot15B, rot14B
    for nm, ins, y in [
        ("f16_B (v2..5, R17B[9])", vbits[2:] + [(R17B >> 9) & 1], s16B),
        ("f15_B (v2..5, R16B[9])", vbits[2:] + [(R16B >> 9) & 1], s15B),
        ("rot16_B (v1..5, R17B[8])", vbits[1:] + [(R17B >> 8) & 1], s16B),
        ("rot15_B (v1..5, R16B[8])", vbits[1:] + [(R16B >> 8) & 1], s15B ^ s16B),
        ("rot14_B (v1..5, R15B[8])", vbits[1:] + [(R15B >> 8) & 1], s14B ^ s15B),
    ]:
        cv = care_bitvecs(ins, y)
        if cv is None:
            print(f"  {nm:28s}: CONFLICTS!", flush=True)
        else:
            M, ones, xs, yt = cv
            n = len(xs)
            b = {}; dg = n + 1
            for k in range(n + 1):
                for comb in combinations(range(n), k):
                    w = ones
                    for i in comb: w &= xs[i]
                    while w:
                        p = w.bit_length() - 1
                        if p not in b: b[p] = w; break
                        w ^= b[p]
                z = yt
                for p in sorted(b.keys(), reverse=True):
                    if (z >> p) & 1: z ^= b[p]
                if z == 0: dg = k; break
            print(f"  {nm:28s}: M={M:2d}, min_deg={dg} (MC >= {max(0, dg-1)})", flush=True)

    # Design D: 1-row HEAD S = Xhi + C(v) + t=14
    print("\n=== 3. Design D (1-row HEAD: S = Xhi + C(v) + t=14) ===", flush=True)
    # For each u in 0..31 (v = 2u + v0), find valid h_cut(u) such that
    # R15(v, Xhi) = 8192 + 2*Xhi - 2*h_cut(u)*d lies in [-2d, 2d) for BOTH v0=0 and v0=1?
    # Better: check per v in 0..63, exact valid set of h_cut(v) such that R15 in [-2d, 2d)!
    # Wait: R15 = 8192 + Xs - 2*h_cut*d; after t=14, R14 = R15 - (1 - 2*s14)*d in [-d, d), so need R15 in [-2d, 2d)!
    # i.e. 2*h_cut*d in (8192 + Xs - 2d, 8192 + Xs + 2d] for all Xs of that v!
    # That means h_cut(v) in {min_h(v)+1, ..., max_h(v)} (since 2*h_cut - 1 <= 2*h + 1 <= 2*h_cut + 1 -> h in {h_cut-1, h_cut})!
    # Wait: for fixed v, h takes AT MOST 2 values {h_min, h_max} (check!)
    h_spans = []
    for vi in range(64):
        hv = h[v == vi]
        h_spans.append((int(hv.min()), int(hv.max())))
    max_span = max(b - a for a, b in h_spans)
    n_ambig = sum(1 for a, b in h_spans if b > a)
    print(f"  Per-v h span: max(h_max - h_min) = {max_span}, ambiguous v count = {n_ambig}/64", flush=True)
    # For each v where h_max == h_min + 1, h_cut(v) MUST equal h_max (1 choice)!
    # For each v where h_max == h_min, h_cut(v) can be h_min or h_min + 1 (2 choices -> 2^(64-n_ambig) total)!
    # Check C(v) = 4096 - h_cut(v)*d (9 bits signed! Since R15/2 = Xhi + C(v) in [-d, d) subset [-255, 255] -> 9 bits!)
    # Check ANF degrees of C(v) for canonical choice h_cut(v) = h_max(v)
    h_cut = np.array([b for a, b in h_spans], dtype=np.int64)
    C_v = 4096 - h_cut * dd
    degs_C = [anf_deg((C_v >> b) & 1, 6) for b in range(9)]
    print(f"  Canonical C(v) = 4096 - h_cut(v)*d (in [{int(C_v.min())}, {int(C_v.max())}]): 9-bit ANF degs = {degs_C}", flush=True)
    # Also check how many bits of C(v) are non-quadratic / high degree!
    # In Design D, we must compute R15 = 8192 + Xs - 2*h_cut(v)*d into r[15..22] + z (9 bits = r15..r22, z;
    # note r[14] = U[14] is untouched by 2*h_cut*d since 2*h_cut*d is EVEN!).
    # Wait: U[15..20] = Xhi (6 bits signed, in [-32, 31])!
    # Adding C(v) (9 bits!) to Xhi (6 bits dirty!) onto r[15..22] + z (3 clean bits r21, r22, z):
    # Even if C(v) were given for FREE on clean wires, adding a 9-bit constant to 6 dirty bits (sign-extended)
    # needs 8 carries -> 8.0 T fwd + >= 8.0 T rev = 16.0 T!
    # PLUS computing/uncomputing C(v) (9 bits with degs up to 6 on 6 variables, with only 5 clean wires r21,r22,32,33,34!):
    # AND Design D STILL pays t=14 (7.0 fwd + 8.5 rev = 15.5 T) + w22 (6.0 T) + rev_init? No, it replaces
    # init + t=17 + t=16 + t=15 + w23(fwd) + rot17 + rot16 + rot15 + rot14(rev)!
    # Let's print the EXACT baseline budget that Design D replaces:
    # Baseline HEAD = 91.0 T:
    #   Kept by Design D: add14 fwd (7.0) + add14 rev (8.5) + w22 rev (6.0) = 21.5 T!
    #   Wait: in Design D, does t=14 STILL need s14 = R15[23] -> z? YES (z IS R15[23] = s14 = ~w22!!).
    #   Wait: does Design D STILL need to repay c.owed[14] (w23) and c.owed[15] (w24) in HEAD reverse?!
    #   YES!! Because endpoint.restore() STILL measures w23 (c.owed[14]) and w24 (c.owed[15]) via HMR!
    #   In baseline HEAD reverse, c.owed[14] (w23) and c.owed[15] (w24) are repaid at 0.00 T during rot15..17!
    #   In Design D, there ARE NO rot15..17, so Design D MUST EXPLICITLY REPAY w23 and w24!
    #   Wait: w23 = h_cut(v)[1] ^ (s14 & (h_cut(v)[0]==0)) -> STILL depends on s14 (= ~w22), and h_cut(v)[1] has deg 5/6!
    print(f"  Design D h_cut(v) bit ANF degs (bits 0..3): {[anf_deg((h_cut >> b) & 1, 6) for b in range(4)]}", flush=True)
    # Budget check:
    print("  Baseline HEAD total = 91.00 T = 21.50 T (add14 fwd/rev + w22 rev) + 69.50 T (replaced by Design D)", flush=True)
    print("  Design D must fit ALL of: fwd (U->R15) + rev (R15->U) + repay owed[14](w23) + repay owed[15](w24) < 69.50 T!", flush=True)


if __name__ == "__main__":
    main()
