# SPDX-License-Identifier: Apache-2.0
"""Probe exact algebraic identities in m=6, F1=5 DIV1:
  1. ANF & minimal multiplicative complexity of R^(9) = (r[-5], r[-4]) after j=8 (vs 3.0 T baseline).
  2. ANF of c1, c2, c3 at j=6, j=7, j=8 for optimal reverse-row early wire freeing.
  3. Full affine_erase scan on baseline short_div1.build(retire=True).
  4. Check mod-4 telescoping identity for R^(17) and R^(18) across all legal inputs!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, itertools
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COUNCIL = ROOT / "council58"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(COUNCIL / "engine" / "vendor"))
sys.path.insert(0, str(SHORT))

import core
import short_div1
from short_audit import FD, VFC, E, SPECS

def anf_from_tt(tt, var_names):
    """Mobius transform over GF(2) to get exact ANF of boolean function on n vars."""
    n = len(var_names)
    a = list(tt)
    for i in range(n):
        step = 1 << i
        for j in range(0, 1 << n, 2 * step):
            for k in range(step):
                a[j + k + step] ^= a[j + k]
    terms = []
    max_deg = 0
    for m in range(1 << n):
        if a[m]:
            vs = [var_names[i] for i in range(n) if (m >> i) & 1]
            max_deg = max(max_deg, len(vs))
            terms.append("*".join(vs) if vs else "1")
    return max_deg, terms

def maj(a, b, c):
    return (a & b) ^ (a & c) ^ (b & c)

def probe_early_rows():
    print("=== 1. EXACT ANF OF j=6, j=7, j=8 CARRIES AND R^(9) ===")
    # j=6: vars (s3, s4, s5, s6)
    vs6 = ["s3", "s4", "s5", "s6"]
    tt_rm2_6, tt_c1_6, tt_c2_6 = [], [], []
    for m in range(16):
        s3, s4, s5, s6 = [(m >> i) & 1 for i in range(4)]
        cin = s6 & (1 ^ s5)
        rm2_pre = 1 ^ 1 ^ s6  # framed
        rm1_pre = (1 ^ s4 ^ s5) ^ 1 ^ s6  # framed
        src0 = 1 ^ s4
        src1 = 1 ^ s3
        c1 = maj(src0, rm2_pre, cin)
        rm2_post = (src0 ^ rm2_pre ^ cin) ^ 1 ^ s6
        c2 = maj(src1, rm1_pre, c1)
        tt_rm2_6.append(rm2_post); tt_c1_6.append(c1); tt_c2_6.append(c2)
    for name, tt in [("r[-2]_after_6", tt_rm2_6), ("c1(j=6)", tt_c1_6), ("c2(j=6)", tt_c2_6)]:
        d, t = anf_from_tt(tt, vs6)
        print(f"  {name:15s}: deg={d} ({len(t)} terms): {' ^ '.join(t)}")

    # j=7: vars (s3, s4, s5, s6, s7)
    vs7 = ["s3", "s4", "s5", "s6", "s7"]
    tt_rm4_7, tt_c1_7, tt_c2_7, tt_c3_7 = [], [], [], []
    for m in range(32):
        s3, s4, s5, s6, s7 = [(m >> i) & 1 for i in range(5)]
        cin = 1 ^ ((1 ^ s7) & s6)
        rm4_pre = s6 ^ 1 ^ s7
        rm3_pre = s5 ^ 1 ^ s7
        rm2_pre = (s4 ^ (s6 & (1 ^ s5))) ^ 1 ^ s7
        src0, src1, src2 = 1 ^ s5, 1 ^ s4, 1 ^ s3
        c1 = maj(src0, rm4_pre, cin)
        rm4_post = (src0 ^ rm4_pre ^ cin) ^ 1 ^ s7
        c2 = maj(src1, rm3_pre, c1)
        c3 = maj(src2, rm2_pre, c2)
        tt_rm4_7.append(rm4_post); tt_c1_7.append(c1); tt_c2_7.append(c2); tt_c3_7.append(c3)
    for name, tt in [("r[-4]_after_7", tt_rm4_7), ("c1(j=7)", tt_c1_7), ("c2(j=7)", tt_c2_7), ("c3(j=7)", tt_c3_7)]:
        d, t = anf_from_tt(tt, vs7)
        print(f"  {name:15s}: deg={d} ({len(t)} terms): {' ^ '.join(t[:12])}" + ("..." if len(t) > 12 else ""))

    # j=8: vars (s4, s5, s6, s7, s8)
    vs8 = ["s4", "s5", "s6", "s7", "s8"]
    tt_rm5_8, tt_rm4_8, tt_c1_8, tt_c2_8, tt_c3_8 = [], [], [], [], []
    for m in range(32):
        s4, s5, s6, s7, s8 = [(m >> i) & 1 for i in range(5)]
        # x = ~s7, y = ~s6, cin = ~s8
        c1 = maj(1 ^ s7, 1 ^ s6, 1 ^ s8)
        rm5_pre = (1 ^ s7) ^ 1 ^ s8
        rm4_pre = (s5 ^ (s6 & s7)) ^ 1 ^ s8
        src1, src2 = 1 ^ s5, 1 ^ s4
        c2 = maj(src1, rm5_pre, c1)
        rm5_post = (src1 ^ rm5_pre ^ c1) ^ 1 ^ s8
        c3 = maj(src2, rm4_pre, c2)
        rm4_post = (src2 ^ rm4_pre ^ c2) ^ 1 ^ s8
        tt_rm5_8.append(rm5_post); tt_rm4_8.append(rm4_post)
        tt_c1_8.append(c1); tt_c2_8.append(c2); tt_c3_8.append(c3)
    for name, tt in [("r[-5]_after_8", tt_rm5_8), ("r[-4]_after_8", tt_rm4_8),
                     ("c1(j=8)", tt_c1_8), ("c2(j=8)", tt_c2_8), ("c3(j=8)", tt_c3_8)]:
        d, t = anf_from_tt(tt, vs8)
        print(f"  {name:15s}: deg={d} ({len(t)} terms): {' ^ '.join(t[:14])}" + ("..." if len(t) > 14 else ""))

    # Check if (r[-5]_after_8, r[-4]_after_8) can be computed in 2 ANDs!
    # Note s4 only enters r[-4]_after_8 linearly (~s4). Strip ~s4 and inspect 4-var (s5,s6,s7,s8)!
    vs8_4 = ["s5", "s6", "s7", "s8"]
    tt_lo, tt_hi = [], []
    for m in range(16):
        s5, s6, s7, s8 = [(m >> i) & 1 for i in range(4)]
        c1 = maj(1 ^ s7, 1 ^ s6, 1 ^ s8)
        rm5_pre = s7 ^ s8
        rm4_pre = (s5 ^ (s6 & s7)) ^ 1 ^ s8
        c2 = maj(1 ^ s5, rm5_pre, c1)
        rm5_post = ((1 ^ s5) ^ rm5_pre ^ c1) ^ 1 ^ s8
        rm4_post = (1 ^ rm4_pre ^ c2) ^ 1 ^ s8  # stripped s4
        tt_lo.append(rm5_post); tt_hi.append(rm4_post)
    d_lo, t_lo = anf_from_tt(tt_lo, vs8_4)
    d_hi, t_hi = anf_from_tt(tt_hi, vs8_4)
    print(f"\n  R^(9) stripped of s4 on (s5,s6,s7,s8):")
    print(f"    r[-5]^(9): deg={d_lo}: {' ^ '.join(t_lo)}")
    print(f"    r[-4]^(9)^s4: deg={d_hi}: {' ^ '.join(t_hi)}")

    # Search ALL 1-AND + 1-AND circuits computing BOTH r[-5]^(9) and r[-4]^(9)^s4!
    # First AND must be w1 = (s6^s7)&(s7^s8) (unique quadratic form of r[-5]^(9)!)
    # Check if r[-4]^(9)^s4 is quadratic (1 AND!) in (s5, s6, s7, s8, w1)!
    w1_tt = [((m>>1)&1 ^ (m>>2)&1) & ((m>>2)&1 ^ (m>>3)&1) for m in range(16)]
    # Test all pairs of affine functions of (s5,s6,s7,s8,w1) for product matching tt_hi up to affine!
    vars5 = [[(m>>i)&1 for m in range(16)] for i in range(4)] + [w1_tt]
    vnames5 = ["s5", "s6", "s7", "s8", "w1"]
    def eval_aff(mask):
        res = [mask & 1] * 16
        for i in range(5):
            if (mask >> (i + 1)) & 1:
                for x in range(16): res[x] ^= vars5[i][x]
        return res
    def fmt_aff(mask):
        ts = (["1"] if mask & 1 else []) + [vnames5[i] for i in range(5) if (mask >> (i + 1)) & 1]
        return "^".join(ts) if ts else "0"
    aff_set = {tuple(eval_aff(m)): m for m in range(64)}
    found_2and = []
    for a in range(2, 64, 2):  # ignore const bit for factor pairs? No, include const bit!
        pass
    for a in range(1, 64):
        va = eval_aff(a)
        for b in range(a + 1, 64):
            vb = eval_aff(b)
            rem = tuple(tt_hi[x] ^ (va[x] & vb[x]) for x in range(16))
            if rem in aff_set:
                found_2and.append((fmt_aff(a), fmt_aff(b), fmt_aff(aff_set[rem])))
                if len(found_2and) >= 5:
                    break
        if len(found_2and) >= 5:
            break
    print(f"  2-AND circuits for R^(9) using w1=(s6^s7)&(s7^s8): found {len(found_2and)}!")
    for fa, fb, fl in found_2and[:5]:
        print(f"    r[-4]^(9)^s4 = ({fa}) & ({fb}) ^ ({fl})")

    # Also check if c3(j=8) has a 1-CCZ phase formula!
    # c3(j=8) is on 5 vars (s4,s5,s6,s7,s8): check if c3(j=8) = quad + L1*L2*L3!
    # Notice s4 is linear in c3(j=8): c3 = (1^s4)*(rm4_pre^c2) ^ (rm4_pre & c2)
    # Check degree-3+ part of c3(j=8):
    d3, t3 = anf_from_tt(tt_c3_8, vs8)
    print(f"\n  c3(j=8) full ANF (deg={d3}, {len(t3)} terms): {' ^ '.join(t3)}")

def probe_mod4_identity():
    print("\n=== 2. VERIFY MOD-4 TELESCOPING IDENTITY FOR R^(17) & R^(18) ===")
    xs = np.arange(1, 65537, dtype=np.int64)
    k, n, q, dr = FD.norm_root_full_m(xs, 6, small_n=SPECS[0]['small_n'])
    s1, u_end, w1 = VFC.div1_a1_m6_exact_ext(q, dr, m=6, F1=5)
    assert not w1
    v = [(q - 64) >> i & 1 for i in range(6)]
    def dig(j, pos):
        if pos == 14 - j: return np.ones_like(q)
        t = pos + j - 8
        return v[t] if t >= 0 else (1 - s1[-t])
    # Exact R^(8) = (~s7) + 2*(s5 ^ (s6 & s7))
    R = (1 - s1[7]) + 2 * (s1[5] ^ (s1[6] & s1[7]))
    # Check telescoping identity up to j=16, 17, 18:
    for j in range(8, 17):
        x = dig(j, -7); y = dig(j, -6); a = dig(j, -5); b = dig(j, -4); sj = s1[j]
        R = (R + 2 * b - x - a + s1[7] * (x - y) + sj * (x + y + 2 * a)) & 3
    # Add j=17 and j=18
    for j in (17, 18):
        cin = dig(j, -6); a = dig(j, -5); b = dig(j, -4); sj = s1[j]
        R = (R + (2 * sj - 1) * (2 * b + a + cin)) & 3
    assert np.array_equal(R, u_end & 3), "Mod-4 identity mismatch!"
    print("  EXACT MATCH on 65,536 legal inputs! Mod-4 telescoping identity VERIFIED!")

    # Now check R^(17) (BEFORE j=18) using telescoping sum:
    # sum_{j=8..16} (x_j - y_j) = ~s7 - v2 -> s7*(~s7 - v2) = -s7*v2 mod 4
    # sum_{j=8..16} (-x_j - a_j) + (~s7) = -(~s6 + v2 + v3) + 2*(~s5^~s4^~s3^~s2^~s1^v0^v1) mod 4
    # Check j=17: cin=v3, a=v4, b=v5 -> (2*s17-1)*(2*v5 + v4 + v3) = 2*v5 - v4 - v3 + 2*s17*(v4+v3)
    R17_tel = (
        2 * (s1[5] ^ (s1[6] & s1[7]))
        + 2 * sum(dig(j, -4) for j in range(8, 18))
        + 2 * ((1 - s1[5]) ^ (1 - s1[4]) ^ (1 - s1[3]) ^ (1 - s1[2]) ^ (1 - s1[1]) ^ v[0] ^ v[1])
        - (1 - s1[6]) - v[2] - 2 * v[3] - v[4]
        - s1[7] * v[2]
        + 2 * s1[17] * (v[3] ^ v[4])
        + sum(s1[j] * (dig(j, -7) + dig(j, -6) + 2 * dig(j, -5)) for j in range(8, 17))
    ) & 3
    # Add j=18 to R17_tel and verify against u_end & 3:
    R18_from_17 = (R17_tel + (2 * s1[18] - 1) * (2 * 1 + v[5] + v[4])) & 3
    assert np.array_equal(R18_from_17, u_end & 3), "Telescoped R17 mismatch!"
    print("  TELESCOPED R^(17) formula VERIFIED 100% EXACT!")

def probe_affine_erase():
    print("\n=== 3. AFFINE_ERASE SCAN ON BASELINE short_div1.build(retire=True) ===")
    import affine_erase as AE
    c, w, left = short_div1.build(retire=True)
    rev = c.rev(c.ops)
    # Build complete front? No, run Sim on legal (dr, v, k) directly!
    xs = np.unique(np.r_[np.arange(1, 513), np.linspace(513, 3133452, 2048, dtype=np.int64)])
    k, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SPECS[0]['small_n'])
    # Run forward and reverse ops manually checking every CCX/ANDC for linear/erase
    c_all = core.Tape(35)
    c_all.ops = c.ops + rev
    c_all.nbits = c.nbits
    lines = core.K.kmx_text(c_all, list(range(26))).splitlines()
    one = AE.packed(np.ones(len(xs)))
    wbits = [0] * 35
    for i in range(16): wbits[i] = AE.packed((dr >> i) & 1)
    for i in range(6): wbits[16 + i] = AE.packed(((q - 64) >> i) & 1)
    for i in range(4): wbits[22 + i] = AE.packed((k >> i) & 1)
    from prefix import solve
    fwd_lines = len(core.K.kmx_text(c, list(range(26))).splitlines())
    found = []
    enabled = []; inverted = set()
    for i, line in enumerate(lines):
        t = line.split(); op = t[0]
        if op == 'BIT_INVERT': inverted.symmetric_difference_update([t[-1]]); continue
        if op == 'PUSH_CONDITION': enabled.append(t[-1] in inverted); continue
        if op == 'POP_CONDITION': enabled.pop(); continue
        if not all(enabled) or 'if' in t: continue
        qs = [int(e[1:]) for e in t[1:] if e.startswith('q')]
        if op == 'X': wbits[qs[0]] ^= one
        elif op == 'CX': wbits[qs[1]] ^= wbits[qs[0]]
        elif op == 'HMR': wbits[qs[0]] = 0
        elif op == 'SWAP': wbits[qs[0]], wbits[qs[1]] = wbits[qs[1]], wbits[qs[0]]
        elif op == 'CCX':
            a, b, z = qs
            prod = wbits[a] & wbits[b]
            wbits[z] ^= prod
            basis = wbits[:]; basis[z] = 0; basis.append(one)
            for name, test in [('linear', prod), ('erase', wbits[z])]:
                sol = solve(basis, test)
                if sol is not None:
                    side = "FWD" if i < fwd_lines else "REV"
                    found.append((side, i, name, line))
                    break
    print(f"  Total affine-rewritable CCXs in baseline short_div1(retire=True): {len(found)}")
    for item in found[:30]:
        print("   ", item)

if __name__ == "__main__":
    probe_early_rows()
    probe_mod4_identity()
    probe_affine_erase()
