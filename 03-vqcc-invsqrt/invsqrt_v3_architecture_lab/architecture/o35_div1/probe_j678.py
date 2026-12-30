# SPDX-License-Identifier: Apache-2.0
"""Check exact AND / CCZ complexity of j=6, j=7, j=8 carries and check
which rows produced the 8 affine-rewritable CCXs in baseline short_div1."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COUNCIL = ROOT / "council58"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(COUNCIL / "engine" / "vendor"))
sys.path.insert(0, str(SHORT))

import core, short_div1

def maj(a, b, c):
    return (a & b) ^ (a & c) ^ (b & c)

def check_j8_c3():
    print("=== CHECK j=8: c3(j=8) FROM (s4,s5,s6,s7,s8, w1, w2) ===")
    # 32 truth table rows for (s4, s5, s6, s7, s8)
    s4 = [(m >> 0) & 1 for m in range(32)]
    s5 = [(m >> 1) & 1 for m in range(32)]
    s6 = [(m >> 2) & 1 for m in range(32)]
    s7 = [(m >> 3) & 1 for m in range(32)]
    s8 = [(m >> 4) & 1 for m in range(32)]
    w1 = [(s6[m] ^ s7[m]) & (s7[m] ^ s8[m]) for m in range(32)]
    w2 = [(1 ^ s5[m] ^ s6[m] ^ s8[m]) & (s5[m] ^ s6[m] ^ w1[m]) for m in range(32)]
    # Exact c1, c2, c3 at j=8:
    c1 = [maj(1 ^ s7[m], 1 ^ s6[m], 1 ^ s8[m]) for m in range(32)]
    rm5_pre = [s7[m] ^ s8[m] for m in range(32)]
    rm4_pre = [(s5[m] ^ (s6[m] & s7[m])) ^ 1 ^ s8[m] for m in range(32)]
    c2 = [maj(1 ^ s5[m], rm5_pre[m], c1[m]) for m in range(32)]
    c3 = [maj(1 ^ s4[m], rm4_pre[m], c2[m]) for m in range(32)]

    # Verify w1, w2 give exact r[-5]_after_8 and r[-4]_after_8:
    rm5_post = [((1 ^ s5[m]) ^ rm5_pre[m] ^ c1[m]) ^ 1 ^ s8[m] for m in range(32)]
    rm4_post = [((1 ^ s4[m]) ^ rm4_pre[m] ^ c2[m]) ^ 1 ^ s8[m] for m in range(32)]
    assert rm5_post == [w1[m] ^ 1 ^ s5[m] for m in range(32)]
    assert rm4_post == [w2[m] ^ s4[m] ^ s7[m] for m in range(32)]
    print("  Verified w1, w2 -> exact r[-5]_after_8, r[-4]_after_8!")

    # Pack truth tables as 32-bit ints!
    def pack32(arr):
        v = 0
        for i, b in enumerate(arr):
            v |= (b << i)
        return v

    ONE32 = (1 << 32) - 1
    vs = [pack32(s4), pack32(s5), pack32(s6), pack32(s7), pack32(s8), pack32(w1), pack32(w2)]
    vnames = ["s4", "s5", "s6", "s7", "s8", "w1", "w2"]
    c3_p = pack32(c3)
    c2_p = pack32(c2)

    # 1. Can c3(j=8) be computed in 1 AND from (s4..s8, w1, w2)? (i.e. A & B ^ L == c3)
    aff = {}
    for m in range(1 << 8):
        val = ONE32 if (m & 1) else 0
        for i in range(7):
            if (m >> (i + 1)) & 1:
                val ^= vs[i]
        aff[val] = m
    def fmt(m):
        ts = (["1"] if m & 1 else []) + [vnames[i] for i in range(7) if (m >> (i + 1)) & 1]
        return "^".join(ts) if ts else "0"

    aff_list = list(aff.items())
    found = []
    for i in range(len(aff_list)):
        va, ma = aff_list[i]
        for j in range(i + 1, len(aff_list)):
            vb, mb = aff_list[j]
            rem = c3_p ^ (va & vb)
            if rem in aff:
                found.append((fmt(ma), fmt(mb), fmt(aff[rem])))
                if len(found) >= 5:
                    break
        if len(found) >= 5:
            break
    print(f"  1-AND formula for c3(j=8) from (s4..s8, w1, w2): found {len(found)}!")
    for fa, fb, fl in found[:5]:
        print(f"    c3 = ({fa}) & ({fb}) ^ ({fl})")

    # 2. If not 1-AND, check if c3(j=8) is QUADRATIC in (s4..s8, w1, w2) (for 0-T HMR phase?!)
    # Check GF(2) span of degree<=2 in (s4..s8, w1, w2)
    from prefix import solve
    quad_vecs = [ONE32] + vs[:]
    quad_names = ["1"] + vnames[:]
    for i in range(7):
        for j in range(i + 1, 7):
            quad_vecs.append(vs[i] & vs[j])
            quad_names.append(f"{vnames[i]}*{vnames[j]}")
    qsol = solve(quad_vecs, c3_p)
    if qsol is not None:
        qterms = [quad_names[k] for k in range(len(quad_names)) if (qsol >> k) & 1]
        print(f"  c3(j=8) IS QUADRATIC in (s4..s8, w1, w2)! ({len(qterms)} terms): {' ^ '.join(qterms)}")
    else:
        print("  c3(j=8) is NOT quadratic in (s4..s8, w1, w2)")

    # 3. Check if c3(j=8) is QUADRATIC + 1 CCZ in (s4..s8) ONLY (when w1, w2 are ALREADY FREED!)
    vs5 = vs[:5]
    vnames5 = vnames[:5]
    q5_vecs = [ONE32] + vs5[:]
    q5_names = ["1"] + vnames5[:]
    for i in range(5):
        for j in range(i + 1, 5):
            q5_vecs.append(vs5[i] & vs5[j])
            q5_names.append(f"{vnames5[i]}*{vnames5[j]}")
    # Linear forms on 5 vars (ignoring const): 31 nonzero linear forms + const = 64 affine
    aff5 = []
    for m in range(1, 64):
        val = ONE32 if (m & 1) else 0
        for i in range(5):
            if (m >> (i + 1)) & 1: val ^= vs5[i]
        aff5.append((val, m))
    def fmt5(m):
        ts = (["1"] if m & 1 else []) + [vnames5[i] for i in range(5) if (m >> (i + 1)) & 1]
        return "^".join(ts) if ts else "0"

    # Build GF(2) basis of q5_vecs to test membership in O(1)!
    basis = {}
    for v in q5_vecs:
        x = v
        while x:
            h = x.bit_length() - 1
            if h not in basis:
                basis[h] = x; break
            x ^= basis[h]
    def in_quad5(x):
        while x:
            h = x.bit_length() - 1
            if h not in basis: return False
            x ^= basis[h]
        return True

    # Test 1-CCZ: c3 ^ (A & B & C) in quad5?
    # Note: A, B, C can be chosen from linear forms without const (changing const shifts by deg<=2!).
    lin5 = [(val, m) for val, m in aff5 if not (m & 1)]
    ccz_found = []
    for i in range(len(lin5)):
        va, ma = lin5[i]
        for j in range(i + 1, len(lin5)):
            vb, mb = lin5[j]
            vab = va & vb
            for k in range(j + 1, len(lin5)):
                vc, mc = lin5[k]
                if in_quad5(c3_p ^ (vab & vc)):
                    ccz_found.append((fmt5(ma), fmt5(mb), fmt5(mc)))
                    if len(ccz_found) >= 5:
                        break
            if len(ccz_found) >= 5:
                break
        if len(ccz_found) >= 5:
            break
    print(f"  1-CCZ phase for c3(j=8) in (s4..s8) ONLY: found {len(ccz_found)}!")
    for t in ccz_found[:5]:
        print("   ", t)

    # Also check 1-CCZ phase for c3(j=8) in (s4..s8, s6&s7) or (s4..s8, w1) or (s4..s8, w2)
    # Wait: what about 1-CCZ phase for c2(j=8) in (s5,s6,s7,s8)?
    c2_ccz = []
    for i in range(len(lin5)):
        va, ma = lin5[i]
        for j in range(i + 1, len(lin5)):
            vb, mb = lin5[j]
            vab = va & vb
            for k in range(j + 1, len(lin5)):
                vc, mc = lin5[k]
                if in_quad5(c2_p ^ (vab & vc)):
                    c2_ccz.append((fmt5(ma), fmt5(mb), fmt5(mc)))
                    if len(c2_ccz) >= 5: break
            if len(c2_ccz) >= 5: break
        if len(c2_ccz) >= 5: break
    print(f"  1-CCZ phase for c2(j=8) in (s4..s8): found {len(c2_ccz)}!")
    for t in c2_ccz[:5]:
        print("   ", t)

    # Check if c3(j=8) is 1-CCZ in (s4..s8, w1) (if w1 kept, w2 freed!)
    for extra_name, extra_v in [("w1", vs[5]), ("w2", vs[6]), ("s6*s7", vs[2] & vs[3])]:
        vs6 = vs5 + [extra_v]
        vn6 = vnames5 + [extra_name]
        q6 = [ONE32] + vs6[:] + [vs6[i] & vs6[j] for i in range(6) for j in range(i + 1, 6)]
        b6 = {}
        for v in q6:
            x = v
            while x:
                h = x.bit_length() - 1
                if h not in b6: b6[h] = x; break
                x ^= b6[h]
        def in_q6(x):
            while x:
                h = x.bit_length() - 1
                if h not in b6: return False
                x ^= b6[h]
            return True
        if in_q6(c3_p):
            print(f"  c3(j=8) IS PURE QUADRATIC (0 T phase!) in (s4..s8, {extra_name})!!")
        else:
            # check 1 CCZ
            lin6 = []
            for m in range(1, 64):
                val = 0
                for i in range(6):
                    if (m >> i) & 1: val ^= vs6[i]
                lin6.append((val, m))
            f6 = []
            for i in range(len(lin6)):
                va, ma = lin6[i]
                for j in range(i + 1, len(lin6)):
                    vb, mb = lin6[j]
                    vab = va & vb
                    for k in range(j + 1, len(lin6)):
                        vc, mc = lin6[k]
                        if in_q6(c3_p ^ (vab & vc)):
                            def f6s(m): return "^".join(vn6[q] for q in range(6) if (m >> q) & 1)
                            f6.append((f6s(ma), f6s(mb), f6s(mc)))
                            if len(f6) >= 3: break
                    if len(f6) >= 3: break
                if len(f6) >= 3: break
            print(f"  1-CCZ phase for c3(j=8) in (s4..s8, {extra_name}): found {len(f6)} {f6[:2]}")

def check_baseline_affine_rows():
    print("\n=== CHECK WHICH ROWS CONTAIN THE 8 AFFINE-REWRITABLE CCXs ===")
    c, w, left = short_div1.build(retire=True)
    # Count KMX lines per block in rev
    rev = c.rev(c.ops)
    c_fwd = core.Tape(35); c_fwd.ops = c.ops; c_fwd.nbits = c.nbits
    pos = len(core.K.kmx_text(c_fwd, list(range(26))).splitlines())
    # Reconstruct rev block by block
    # Actually mirror_blocks reverses blocks 18 down to 0
    cur = pos
    for bid in range(18, -1, -1):
        sub = core.Tape(35); sub.ops = c.blocks[bid]; sub.nbits = c.nbits
        n_ln = len(core.K.kmx_text(sub, list(range(26))).splitlines()) - 27
        print(f"  rev block {bid:2d} (j={bid+1 if bid<18 else 'retire':>6}): approx lines {cur}..{cur+n_ln}")
        cur += n_ln

if __name__ == "__main__":
    check_j8_c3()
    check_baseline_affine_rows()
