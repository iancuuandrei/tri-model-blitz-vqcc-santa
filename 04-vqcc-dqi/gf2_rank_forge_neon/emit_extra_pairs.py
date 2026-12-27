#!/usr/bin/env python3
"""Emit & exhaustively verify pair6_xy_xy4_21T_zeroanc (from gf4_3_xy_xy4_best.txt R_GF4=7 => 21 T!)
and pair12_xy_xy16_63T_zeroanc (63 T exact GF(2^12) (x*y, x*y^16)), and merge into kickmix_primitives_receipts.json!"""
import json
import sys
from pathlib import Path
import numpy as np

from emit_kickmix_primitives import (
    OUT_DIR, gf_mul, gf_frob, invert_gf2_cols,
    build_and_verify_pair_tensor
)

M4 = [[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]

def mat_apply(cols, x):
    r = 0
    for j, c in enumerate(cols):
        if (x >> j) & 1: r ^= c
    return r

def mat_T(cols, u):
    r = 0
    for j, c in enumerate(cols):
        if bin(u & c).count("1") & 1: r |= (1 << j)
    return r

def build_gf6_xy_xy4_21T() -> list[tuple[int, int, int]]:
    """Lift verified R_GF4=7 GF(4)[z]/(z^3+z+1) (x*y, x*y^4) -> 21-T GF(2^6) mod 0x43!"""
    # Load gf4_3_xy_xy4_best.txt
    terms4 = []
    for ln in (OUT_DIR / "gf4_3_xy_xy4_best.txt").read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"): continue
        u, v, w = (int(t, 16) for t in ln.split())
        terms4.append((u, v, w))
    assert len(terms4) == 7

    # Tower GF(4)[z]/(z^3+z+1) <-> GF(2^6) mod 0x43 isomorphism
    def tmul(A, B):
        a = [A & 3, (A >> 2) & 3, (A >> 4) & 3]
        b = [B & 3, (B >> 2) & 3, (B >> 4) & 3]
        c = [0]*5
        for i in range(3):
            for j in range(3):
                c[i+j] ^= M4[a[i]][b[j]]
        c[2] ^= c[4]; c[1] ^= c[4]
        c[1] ^= c[3]; c[0] ^= c[3]
        return c[0] | (c[1] << 2) | (c[2] << 4)
    root = next(cand for cand in range(2, 64) if (tmul(tmul(tmul(tmul(tmul(cand, cand), cand), cand), cand), cand) ^ cand ^ 1) == 0)
    fwd = []
    cur = 1
    for _ in range(6): fwd.append(cur); cur = tmul(cur, root)
    inv = invert_gf2_cols(fwd, 6)

    # Expand each GF(4) rank-1 term (u4, v4, w4) into 3 GF(2) Karatsuba terms!
    # For a in GF(4)^3, u4 . a = sum_i u4_i * a_i in GF(4):
    #   bit 0 of (c * x) where c=(c0,c1), x=(x0,x1): c0*x0 ^ c1*x1
    #   bit 1 of (c * x): c0*x1 ^ c1*x0 ^ c1*x1
    def gf4_dot_masks(vec4, n):
        m0 = m1 = 0
        for i in range(n):
            c = (vec4 >> (2*i)) & 3
            c0, c1 = c & 1, (c >> 1) & 1
            if c0: m0 ^= (1 << (2*i));     m1 ^= (1 << (2*i+1))
            if c1: m0 ^= (1 << (2*i+1));   m1 ^= (1 << (2*i)) ^ (1 << (2*i+1))
        return m0, m1

    def scale_vec4(vec4, n, sc):
        r = 0
        for i in range(n):
            x = (vec4 >> (2*i)) & 3
            if x: r |= (M4[x][sc] << (2*i))
        return r

    terms2 = []
    for u4, v4, w4 in terms4:
        u0, u1 = gf4_dot_masks(u4, 3)
        v0, v1 = gf4_dot_masks(v4, 3)
        # Karatsuba in GF(4):
        # p0 = u0*v0 -> coeff 1+w = 3
        # p1 = u1*v1 -> coeff 1   = 1
        # p2 = (u0^u1)*(v0^v1) -> coeff w = 2
        w_lo = w4 & 63
        w_hi = (w4 >> 6) & 63
        for um, vm, sc in [(u0, v0, 3), (u1, v1, 1), (u0 ^ u1, v0 ^ v1, 2)]:
            us = mat_T(fwd, um)
            vs = mat_T(fwd, vm)
            ws1 = mat_apply(inv, scale_vec4(w_lo, 3, sc))
            ws2 = mat_apply(inv, scale_vec4(w_hi, 3, sc))
            terms2.append((us, vs, ws1 | (ws2 << 6)))
    assert len(terms2) == 21
    return terms2

def build_gf12_xy_xy16_63T() -> list[tuple[int, int, int]]:
    """Exact 63-T GF(2^12) (x*y, x*y^16) via Kronecker(R=7 GF(8) pair, R=9 GF(16) mul)."""
    r7 = [(6, 3, 62), (5, 4, 35), (2, 5, 44), (4, 7, 26), (7, 6, 23), (3, 2, 53), (1, 1, 9)]
    # R=9 GF(16) mod 0x13
    def tmul4(A, B):
        a0, a1, b0, b1 = A & 3, (A >> 2) & 3, B & 3, (B >> 2) & 3
        p0, p1, ps = M4[a0][b0], M4[a1][b1], M4[a0^a1][b0^b1]
        return (p0 ^ M4[2][p1]) | ((ps ^ p0) << 2)
    root4 = None
    for c in range(2, 16):
        p = 0; pc = 1
        for d in range(5):
            if (0x13 >> d) & 1: p ^= pc
            pc = tmul4(pc, c)
        if p == 0: root4 = c; break
    f4 = []; c4 = 1
    for _ in range(4): f4.append(c4); c4 = tmul4(c4, root4)
    i4 = invert_gf2_cols(f4, 4)
    mul4_r9 = []
    for b in range(3):
        m0 = 1 if b == 0 else (4 if b == 1 else 5)
        m1 = m0 << 1
        for km, kv in zip([m0, m1, m0^m1], [3, 1, 2]):
            wt = (kv | (kv << 2)) if b == 0 else (M4[2][kv] if b == 1 else (kv << 2))
            mul4_r9.append((mat_T(f4, km), mat_T(f4, km), mat_apply(i4, wt)))

    def tmul12(A, B):
        a = [A & 15, (A >> 4) & 15, (A >> 8) & 15]
        b = [B & 15, (B >> 4) & 15, (B >> 8) & 15]
        c = [0]*5
        for i in range(3):
            for j in range(3):
                c[i+j] ^= gf_mul(a[i], b[j], 0x13, 4)
        c[2] ^= c[4]; c[1] ^= c[4]
        c[1] ^= c[3]; c[0] ^= c[3]
        return c[0] | (c[1] << 4) | (c[2] << 8)
    root12 = None
    for c in range(2, 4096):
        p = 0; pc = 1
        for d in range(13):
            if (0x1053 >> d) & 1: p ^= pc
            pc = tmul12(pc, c)
        if p == 0: root12 = c; break
    fwd = []; cur = 1
    for _ in range(12): fwd.append(cur); cur = tmul12(cur, root12)
    inv = invert_gf2_cols(fwd, 12)
    terms = []
    for u8, v8, w8 in r7:
        for u4, v4, w4 in mul4_r9:
            ut = vt = wt1 = wt2 = 0
            for k in range(3):
                if (u8 >> k) & 1: ut |= (u4 << (4*k))
                if (v8 >> k) & 1: vt |= (v4 << (4*k))
                if (w8 >> k) & 1: wt1 |= (w4 << (4*k))
                if (w8 >> (k+3)) & 1: wt2 |= (w4 << (4*k))
            terms.append((mat_T(fwd, ut), mat_T(fwd, vt), mat_apply(inv, wt1) | (mat_apply(inv, wt2) << 12)))
    assert len(terms) == 63
    return terms

def main():
    rpath = OUT_DIR / "kickmix_primitives_receipts.json"
    receipts = json.loads(rpath.read_text())

    t21 = build_gf6_xy_xy4_21T()
    receipts["pair6_xy_xy4_21T"] = build_and_verify_pair_tensor("pair6_xy_xy4_21T_zeroanc", t21, 6, 0x43, 2, exhaustive=True)

    t63 = build_gf12_xy_xy16_63T()
    receipts["pair12_xy_xy16_63T"] = build_and_verify_pair_tensor("pair12_xy_xy16_63T_zeroanc", t63, 12, 0x1053, 4, exhaustive=False)

    chien_json = OUT_DIR / "chien_forge_results.json"
    if chien_json.exists():
        receipts["chien_44275T_Q863"] = json.loads(chien_json.read_text()).get("verified_kmb", {})

    rpath.write_text(json.dumps(receipts, indent=2) + "\n")
    print("Merged extra pair primitives & Chien receipt into kickmix_primitives_receipts.json!", flush=True)

if __name__ == "__main__":
    main()
