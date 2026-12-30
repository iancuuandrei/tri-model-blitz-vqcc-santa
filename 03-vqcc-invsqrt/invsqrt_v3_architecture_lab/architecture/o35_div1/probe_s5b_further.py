# SPDX-License-Identifier: Apache-2.0
"""Deep audit of S5b champion:
  1. Run affine_erase scan across ALL CCXs in S5b (retire=True and retire=False).
  2. Prove s[5] separate-restoration lower bound (>= 4 products vs 3.5 T gross gain).
  3. Print exact block-by-block cost breakdown of S5b vs S0 baseline.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COUNCIL = ROOT / "council58"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(COUNCIL / "engine" / "vendor"))
sys.path.insert(0, str(SHORT))

import core, div1_opt, affine_erase as AE
from short_audit import FD, VFC, E, SPECS
from prefix import solve

def scan_affine(retire):
    print(f"=== 1. AFFINE_ERASE SCAN ON S5b (retire={retire}) ===")
    c, w, left = div1_opt.build(retire=retire, strategy="S5b")
    rev = c.rev(c.ops)
    xs = np.unique(np.r_[np.arange(1, 513), np.linspace(513, 3133452, 2048, dtype=np.int64)])
    k, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SPECS[0]["small_n"])
    c_all = core.Tape(35); c_all.ops = c.ops + rev; c_all.nbits = c.nbits
    lines = core.K.kmx_text(c_all, list(range(26))).splitlines()
    fwd_lines = len(core.K.kmx_text(c, list(range(26))).splitlines())

    one = AE.packed(np.ones(len(xs)))
    wbits = [0] * 35
    for i in range(16): wbits[i] = AE.packed((dr >> i) & 1)
    for i in range(6): wbits[16 + i] = AE.packed(((q - 64) >> i) & 1)
    for i in range(4): wbits[22 + i] = AE.packed((k >> i) & 1)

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
    print(f"  Unconditioned affine-rewritable CCXs in S5b (retire={retire}): {len(found)}")
    for item in found[:20]:
        print("   ", item)

def check_s5_bound():
    print("\n=== 2. s[5] SEPARATE-RESTORATION LOWER BOUND AT j=10 ===")
    # At entry to j=10 reverse (after j=11 reverse has finished), live state is:
    #   v[0..5], s[1..4], s[6..10], r[-5..5] (after j=10), plus k[0..3].
    # Restrict to k=0 (all x in [2^20, 3133452] where k=0), freeze v[0..5] to a fixed value (say q=64, v=0)
    # AND freeze r[5]=s11? Actually freeze (k=0, v=0, s[1..4]=0) -> remaining state has 16 bits!
    # Wait: collect all x with k=0 and q=64 (there are ~2^15 = 32,768 such inputs!).
    # Compute the exact live state at j=10 (just before j=10 reverse reads s[5]) EXCLUDING s[5],
    # and check the dimension of GF(2) displacements witnessing both delta_s5=0 and delta_s5=1!
    # Wait: if we find an 8-dim GF(2) subspace where EVERY nonzero displacement witnesses both
    # delta_s5=0 and delta_s5=1, then any circuit with t <= 3 products (<= 6 linear forms) has
    # a >= 2-dim kernel on which s[5] must be affine (constant derivative), CONTRADICTION -> t >= 4!
    xs = np.arange(1 << 20, (1 << 20) + 65536, dtype=np.int64)
    k, _, q, dr = FD.norm_root_full_m(xs, 6, small_n=SPECS[0]["small_n"])
    # Pick the most populous (k, q) bucket!
    mask = (k == 0) & (q == 64)
    xs = xs[mask]; q = q[mask]; dr = dr[mask]
    # Simulate U up to after j=10 (before j=11)
    U = dr.astype(np.int64) << 5
    B_acc = q.astype(np.int64).copy()
    s1 = {1: (U < 0).astype(np.int64)}
    j_ref = None
    for j in range(1, 11):
        sj = s1[j]; bj = 1 - sj
        sq_pos = 6 - 2 * j; sh_lin = 14 - 2 * j
        if sq_pos >= -5:
            T_val = (B_acc << sh_lin) + (bj << (sq_pos + 7)) + ((1 + 2 * sj) << (sq_pos + 5))
            cin = 0
        else:
            B_full = (B_acc << 1) | bj
            rsh = -(sq_pos + 7)
            if rsh < 0: T_val = B_full << (-rsh); cin = sj
            elif rsh == 1: T_val = B_full >> 1; cin = sj; j_ref = j
            else:
                T_val = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1
                d_m2 = (B_full >> (rsh - 2)) & 1
                cin = np.where(sj == s1[j_ref], d_m2, d_m1)
        U = E._wrap(U - (1 - 2 * sj) * (T_val + cin), (16 - j) + 5)
        s1[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    # State at entry to j=10 reverse (after j=10 forward), excluding s[5]:
    #   s[1..4] (4 bits), s[6..10] (5 bits), U_rem (11 bits: r[-5..5] = U & 2047) -> 20 bits!
    # Freeze s[1..4] to their mode so we get a dense subset in 16 bits!
    s14 = (s1[1] << 3) | (s1[2] << 2) | (s1[3] << 1) | s1[4]
    vals, cnts = np.unique(s14, return_counts=True)
    best_s14 = vals[np.argmax(cnts)]
    m2 = (s14 == best_s14)
    state = (
        (s1[6][m2] << 15) | (s1[7][m2] << 14) | (s1[8][m2] << 13) |
        (s1[9][m2] << 12) | (s1[10][m2] << 11) | (U[m2] & 2047)
    )
    y = s1[5][m2]
    st_map = {}
    for st, yv in zip(state.tolist(), y.tolist()):
        if st in st_map:
            assert st_map[st] == yv, "Collision on s[5]!"
        st_map[st] = yv
    print(f"  Fixed (k=0, q=64, s[1..4]={best_s14}): {len(st_map)} distinct 16-bit states (0 collisions)")
    # Find all nonzero displacements d in 1..65535 that witness BOTH dy=0 and dy=1!
    both = []
    sts = list(st_map.keys())
    for d in range(1, 1 << 16):
        seen0 = seen1 = False
        for s0 in sts:
            s_other = s0 ^ d
            if s_other in st_map:
                if st_map[s0] == st_map[s_other]: seen0 = True
                else: seen1 = True
                if seen0 and seen1:
                    both.append(d); break
    both_set = set(both)
    print(f"  Nonzero displacements witnessing BOTH dy=0 and dy=1: {len(both)}")
    # Greedily find a GF(2) subspace where EVERY nonzero vector is in both_set!
    sub = [0]
    basis = []
    for d in both:
        if all((d ^ u) in both_set for u in sub):
            basis.append(d)
            sub = sub + [d ^ u for u in sub]
            if len(basis) >= 8:
                break
    print(f"  Verified GF(2) subspace where ALL 2^{len(basis)}-1 nonzero displacements witness non-constant dy:")
    print(f"    dim = {len(basis)}, basis = {basis}")
    if len(basis) >= 8:
        print(f"  THEOREM: Separate restoration of s[5] requires >= {(len(basis)+1)//2} products (>= 4.0 T) > 3.5 T gross gain -> BLOCKED!")
    elif len(basis) >= 7:
        print(f"  THEOREM: Separate restoration of s[5] requires >= 4 products (t<=3 -> <=6 linear forms -> >=1-dim kernel, wait: 7-dim gives 1-dim kernel where 1 nonzero d is constant? Needs 2-dim kernel? Actually 1 nonzero d in kernel means dy(x) = dy(x^d) for ALL x -> constant derivative in direction d, contradicting both dy=0 and dy=1!! So dim >= 2t+1 = 7 ALREADY PROVES t >= 4!!)")

def breakdown_s5b():
    print("\n=== 3. BLOCK-BY-BLOCK BREAKDOWN OF S5b (retire=True) ===")
    c, w, left = div1_opt.build(retire=True, strategy="S5b")
    labels = ["j=1", "j=2", "j=3", "j=4", "j=5", "j=6", "j=7+8", "j=9", "j=10", "j=11", "j=12", "j=13", "j=14", "j=15", "j=16..18+retire"]
    tf = tr = 0.0
    for bid in sorted(c.blocks):
        i0 = next(i for i, o in enumerate(c.ops) if o == ("BBEG", bid))
        i1 = next(i for i, o in enumerate(c.ops) if o == ("BEND", bid))
        fops = c.ops[i0:i1+1]
        cf = c.toffolis_exp(fops)
        cr = c.toffolis_exp(c.blocks[bid])
        tf += cf; tr += cr
        nm = labels[bid] if bid < len(labels) else f"blk_{bid}"
        print(f"  block {bid:2d} ({nm:15s}): fwd={cf:6.2f} rev={cr:6.2f} sum={cf+cr:6.2f} (ovh={cr-cf:+6.2f})")
    print(f"  TOTAL S5b (retire=True): fwd={tf:.2f}, rev={tr:.2f}, sum={tf+tr:.2f}")

if __name__ == "__main__":
    scan_affine(True)
    scan_affine(False)
    check_s5_bound()
    breakdown_s5b()
