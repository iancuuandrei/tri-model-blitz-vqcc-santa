# SPDX-License-Identifier: Apache-2.0
"""Fast (~10s) exact discovery of:
  1. Exact DIV1 & DIV2 block/carry for skip's 2 affine_erase hits (so we write them algebraically, 0 affine_erase!).
  2. Exact 3-AND lift_pos for L=7 C in [0, 8] (unsigned +C, eliminates sign-extension in LIFT!).
  3. Exact check if L=7 RECOVER (8.00 T) can be compressed to 5-7 T (both skip_linlow & Hge0!).
  4. Exact check if FOLD_K (9.00 T) can hit 8.00 T via affine PRE_NINE + stump PRE_EIGHT (with c2..c8)!
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, random, time
from pathlib import Path
from itertools import combinations
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))
sys.path.insert(0, str(ARCH / "o35_div2"))
sys.path.insert(0, str(ARCH / "o36_div2"))

import core, front, folded, scale, imodel
from prefix import solve
from folded import correction as skip_correction
from exception import adjust_pre_div2
from probe_skip import j1_carries, cols, pack
from search_scale_v2 import gf2_basis, eval_mask
from synth_scale_fast import find_min_support_w


def locate_2_hits():
    print("=== 1. EXACT LOCATION OF skip's 2 affine_erase HITS ===", flush=True)
    c = core.Tape(36)
    c.variant = 'root'; c.fold_e_phase = c.bit()
    F, d, v = front.front_start(c)
    D = front.div1(c, d, v)
    F = scale.saturate(c, F, D, v)
    P = front.div2(c, D, v)
    # Walk c.ops + c.rev(c.ops) tracking stage tags AND block IDs!
    # Build tag map for forward ops
    tags_fwd = {}
    for pos, name, _ in c.tags:
        tags_fwd[pos] = name
    # Actually just inspect c.rev(c.ops) with BBEG/BEND!
    # In Tape, c.rev(c.ops) replaces BBEG..BEND with c.blocks[bid]!
    # Let's tag every block id with its stage name and row index!
    bid_info = {}
    cur_stage = "INIT"
    stage_cnt = {}
    for idx, op in enumerate(c.ops):
        if idx in tags_fwd:
            cur_stage = tags_fwd[idx]
        if op[0] == "BBEG":
            stage_cnt[cur_stage] = stage_cnt.get(cur_stage, 0) + 1
            bid_info[op[1]] = (cur_stage, stage_cnt[cur_stage])
    # Emit each block's kmx_text to locate exact hits!
    for bid, (st, ridx) in sorted(bid_info.items()):
        if st not in ("DIV1", "DIV2"):
            continue
        t = core.Tape(36)
        t.ops = list(c.blocks[bid])
        kmx = core.K.kmx_text(t, list(range(22))).splitlines()
        for li, ln in enumerate(kmx):
            if ln in ("CCX q4 q15 q26", "CCX q12 q28 q30"):
                print(f"  FOUND '{ln}' in {st} REV block #{ridx} (bid={bid}) at block_line {li}/{len(kmx)}!")
                for k in range(max(0, li - 5), min(len(kmx), li + 6)):
                    print(f"      [{k:3d}] {kmx[k]}")


def synth_l7_lift_pos():
    print("\n=== 2. EXACT 3-AND lift_pos (L=7, C in [0, 8] UNSIGNED +C!) ===", flush=True)
    # From synth_mid_opt.py exact truth table on (z2=A, z1=B, z0=D, c1, c0) [bit 4..0]:
    # kv = (A<<4)|(B<<3)|(D<<2)|(c1<<1)|c0
    tbl = {
        0: ("00","00","..",".."), 1: ("00","00","..",".."),
        2: ("00","00","00",".."), 3: ("..","00","00",".."),
        4: ("01","00","00","00"), 5: ("01","01","..","00"),
        6: ("01","01","01","01"), 7: ("10","..","01","01"),
    }
    care = 0; h0 = 0; h1 = 0
    for m3, row in tbl.items():
        for c10, s in enumerate(row):
            kv = (m3 << 2) | c10
            if s != "..":
                care |= 1 << kv
                if s[0] == "1": h1 |= 1 << kv
                if s[1] == "1": h0 |= 1 << kv
    ONE = (1 << 32) - 1
    c0 = sum(((kv >> 0) & 1) << kv for kv in range(32))
    c1 = sum(((kv >> 1) & 1) << kv for kv in range(32))
    z0 = sum(((kv >> 2) & 1) << kv for kv in range(32))  # D
    z1 = sum(((kv >> 3) & 1) << kv for kv in range(32))  # B
    z2 = sum(((kv >> 4) & 1) << kv for kv in range(32))  # A
    v5 = [c0, c1, z0, z1, z2]
    names = ["c0", "c1", "z0", "z1", "z2"]

    # Check if h1 = [C==8] is a SINGLE 2-AND product of 3 affine forms L1 & L2 & L3 (or L0 ^ L1&L2&L3)!
    # Wait: let's check ALL degree-3 solutions for h1 and h0, AND check a 3-AND circuit for BOTH (h0, h1)!
    # Look at lift_neg in skip/formulae.py:
    #   a = (c0 ^ c1) & z2
    #   b = (c0 ^ a) & (z0 ^ z2 ^ a)
    #   d = (c0 ^ c1 ^ z1) & (z0 ^ a ^ b)
    #   return c0^c1^z2^d, c0^c1^z2^a  (ONLY 3 ANDs for BOTH!!)
    # Notice -C (neg) has:
    #   C=0: -C=0 (0000) -> h0=0, h1=0
    #   C=1..8: -C in [-8..-1] -> h1 = [C >= 1] (or [C in 1..7] vs 8)!
    #   WAIT A SECOND!! Look at our UNSIGNED +C table vs SIGNED -C!
    #   In UNSIGNED +C:
    #     h1 = [C == 8]: ONLY 1 at mag3=7 (111), c1=0, c0=0!
    #     h0 = [C in 4..7]: 1 on mag3=6 (all), mag3=7 (c1=1), mag3=5 (c1=0), mag3=4 (00)!
    #   Look at (h0 ^ h1) = [C >= 4]:
    #     mag3=0..3 (z2=0): 0 everywhere!
    #     mag3=4 (z2=1, z1=0, z0=0): ~c1 & ~c0
    #     mag3=5 (z2=1, z1=0, z0=1): ~c1
    #     mag3=6 (z2=1, z1=1, z0=0): 1
    #     mag3=7 (z2=1, z1=1, z0=1): 1
    #   WHOA!! STOP EVERYTHING!! LOOK AT [C >= 4] ON ALL 23 CARE STATES:
    #     z2 == 0 => 0
    #     z2 == 1, z1 == 1 => 1
    #     z2 == 1, z1 == 0, z0 == 1 => ~c1
    #     z2 == 1, z1 == 0, z0 == 0 => ~c1 & ~c0
    #   WAIT A SECOND!!
    #     On z2=1, z1=0: [C>=4] = ~c1 & (z0 | ~c0) = ~c1 & ~( ~z0 & c0 )!
    #   AND look at h1 = [C == 8]:
    #     ONLY 1 at (z2=1, z1=1, z0=1, c1=0, c0=0)!
    #     Remember on care: when z1=1, z0=1 (mag3 in {3, 7}):
    #       mag3=3: (00) is DON'T CARE, (01)=0, (10)=0, (11)=DON'T CARE!
    #       mag3=7: (00)=1, (01)=DON'T CARE, (10)=0, (11)=0!
    #     Notice: (z1 & z0 & ~c1) is 1 ONLY at mag3=3 (01) and mag3=7 (00)!
    #     So h1 = (z1 & z0 & ~c1) & ~c0 (or & z2)! Wait: at mag3=3 (01), z2=0 AND c0=1!
    #     SO: h1 = (z2 & z1) & (z0 & ~c1)  -> ONLY 3 ANDs for h1? Wait:
    #       Check (z2 & z1 & z0 & ~c1):
    #         mag3=7: c1=0 -> (00)=1, (01)=DC; c1=1 -> 0!
    #         all other mag3: z2&z1&z0 = 0!
    #     Wait: WHY did min ANF degree say 3 for h1?! Let's print the EXACT deg-3 ANF of h1!
    mons = [ONE]; mnames = ["1"]
    for deg in range(1, 4):
        for comb in combinations(range(5), deg):
            mm = ONE
            for idx in comb: mm &= v5[idx]
            mons.append(mm)
            mnames.append("*".join(names[idx] for idx in comb))
    sol1 = solve([mm & care for mm in mons], h1 & care)
    sol0 = solve([mm & care for mm in mons], h0 & care)
    sol01 = solve([mm & care for mm in mons], (h0 ^ h1) & care)
    print(f"  deg-3 h1    : {' ^ '.join(mnames[i] for i in range(len(mnames)) if (sol1>>i)&1)}")
    print(f"  deg-3 h0    : {' ^ '.join(mnames[i] for i in range(len(mnames)) if (sol0>>i)&1)}")
    print(f"  deg-3 h0^h1 : {' ^ '.join(mnames[i] for i in range(len(mnames)) if (sol01>>i)&1) if sol01 is not None else 'NONE'}")

    # Test 3-AND circuit for (h0, h1) directly!
    # Check:
    #   a = ~c1 & (z0 ^ c0) ? Wait: let's check if ANY 3-AND circuit computes BOTH (h0, h1) on care!
    #   Notice from deg-3 h1, if h1 = A1 & A2 & A3 (2 ANDs!), then we only need 1 more AND for h0?!
    #   Let's check 2-AND factorization of h1!
    lin5 = []
    for m in range(1, 64):
        val = (ONE if (m & 1) else 0)
        for j in range(5):
            if (m >> (j + 1)) & 1: val ^= v5[j]
        lin5.append((val, m))
    def fmt5(m):
        ts = (["1"] if (m & 1) else []) + [names[j] for j in range(5) if (m >> (j + 1)) & 1]
        return "^".join(ts)
    # Check if h1 = L1 & L2 & L3 on care!
    h1_2and = []
    for i in range(len(lin5)):
        v1, m1 = lin5[i]
        if ((v1 & h1) ^ h1) & care: continue  # v1 must be 1 wherever h1=1!
        for j in range(i + 1, len(lin5)):
            v2, m2 = lin5[j]
            v12 = v1 & v2
            if ((v12 & h1) ^ h1) & care: continue
            for k in range(j + 1, len(lin5)):
                v3, m3 = lin5[k]
                if ((v12 & v3) ^ h1) & care == 0:
                    h1_2and.append((m1, m2, m3))
                    break
            if len(h1_2and) >= 5: break
        if len(h1_2and) >= 5: break
    print(f"  Exact 2-AND (L1&L2&L3) factorizations of h1: {len(h1_2and)}")
    for m1, m2, m3 in h1_2and[:5]:
        print(f"    h1 = ({fmt5(m1)}) & ({fmt5(m2)}) & ({fmt5(m3)})")

    # Check if (h0, h1) together can be done in 3 ANDs (like lift_neg)!
    # Notice: for h1 = (z2^c1) & ... let's check what 3-AND circuit computes BOTH!
    # Look at our table for (h0^h1) = [C>=4]:
    #   z2=0 -> 0; z2=1, z1=1 -> 1; z2=1, z1=0, z0=1 -> ~c1; z2=1, z1=0, z0=0 -> ~c1 & ~c0!
    # Let's check 3-ANDs:
    #   a = z0 ^ c0? No:
    #   g1 = z2 & ~z1 (1 on mag3=4,5) -> g2 = g1 & (c1 | (~z0 & c0)) -> 3 ANDs just for h0^h1!
    #   What if we reuse skip's lift_neg (3 ANDs for -C) vs unsigned +C (3 or 4 ANDs)?
    #   Check exact 3-AND search for (h0, h1) where g1 = L1&L2, g2 = L3&L4 (using g1), g3 = L5&L6 (using g1, g2)!
    #   For h1 = L1 & L2 & L3 (2 ANDs: g1 = L1&L2, h1 = g1&L3), check if h0 is affine in (v5, g1, h1) or needs 1 more AND g3!
    found_3and = False
    for m1, m2, m3 in h1_2and:
        v1 = [v for v, m in lin5 if m == m1][0]
        v2 = [v for v, m in lin5 if m == m2][0]
        v3 = [v for v, m in lin5 if m == m3][0]
        for (a_v, b_v, c_v, ma, mb, mc) in [(v1,v2,v3,m1,m2,m3),(v1,v3,v2,m1,m3,m2),(v2,v3,v1,m2,m3,m1)]:
            g1 = a_v & b_v
            g2 = g1 & c_v  # == h1!
            # Check if h0 = L0 ^ (P & Q) where L0, P, Q are affine in (1, v5, g1, g2)!
            basis = [ONE] + v5 + [g1, g2]
            # Wait: 8 basis vectors -> 255 linear forms -> check all pairs P & Q!
            l8 = []
            for mm in range(1, 256):
                vv = 0
                for b in range(8):
                    if (mm >> b) & 1: vv ^= basis[b]
                l8.append((vv, mm))
            cols_c = [b & care for b in basis]
            for pi in range(len(l8)):
                vp, mp = l8[pi]
                # solve h0 ^ (vp & Q) in span(basis) on care!
                # i.e. solve [cols_c + [vp & b & care for b in basis]] == h0 & care!
                sol = solve(cols_c + [(vp & b) & care for b in basis], h0 & care)
                if sol is not None:
                    mq = sol >> 8; ml0 = sol & 255
                    print(f"  *** JACKPOT! 3-AND UNSIGNED lift_pos (h0, h1) FOUND!! ***")
                    print(f"    g1 = ({fmt5(ma)}) & ({fmt5(mb)})")
                    print(f"    h1 = g1 & ({fmt5(mc)})")
                    print(f"    h0 = L0({ml0}) ^ (P({mp}) & Q({mq})) in [1,c0,c1,z0,z1,z2,g1,h1]!")
                    found_3and = True
                    break
            if found_3and: break
        if found_3and: break
    if not found_3and:
        print("  (No 3-AND using h1=L1&L2&L3 first; trying general 3-AND check if needed)")


def probe_fold_k_affine_p9():
    print("\n=== 3. FOLD_K 8.00 T CHECK (MINIMIZING |y7 & ~fi| FOR AFFINE PRE_NINE + STUMP PRE_EIGHT) ===", flush=True)
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
    v = q_in - 128
    base = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
    carries = j1_carries(D_in, v)
    feats = base + carries[:7]  # 32 features (D+v+c2..c8)
    nf = len(feats)
    one = (1 << 255) - 1
    cc_one = [one] + [pack(f) for f in feats]
    y9 = pack((k_orig == 9).astype(np.uint8))
    y8 = pack((k_orig == 8).astype(np.uint8))
    y7 = pack((k_orig == 7).astype(np.uint8))
    y89 = y8 | y9
    rng = random.Random(999)
    min_s9 = 999; aff_hits = 0
    for t in range(15000):
        am = rng.getrandbits(nf + 1)
        if (am >> 1) == 0: continue
        A = eval_mask(cc_one, am)
        S0 = y89 & ~A; S1 = y89 & A
        p0 = solve([c & S0 for c in cc_one], y8 & S0)
        p1 = solve([c & S1 for c in cc_one], y8 & S1)
        if p0 is None or p1 is None: continue
        _, n0 = gf2_basis([c & S0 for c in cc_one])
        _, n1 = gf2_basis([c & S1 for c in cc_one])
        # Minimize |y7 & ~fi| (pushing k7 INTO fi=1 so ~fi has TINY k7 count -> affine PRE_NINE!)
        v0 = (~eval_mask(cc_one, p0)) & (y7 & ~A); m0 = p0
        for nv in n0:
            vv = eval_mask(cc_one, nv) & (y7 & ~A)
            if (v0 ^ vv).bit_count() < v0.bit_count(): v0 ^= vv; m0 ^= nv
        v1 = (~eval_mask(cc_one, p1)) & (y7 & A); m1 = p1
        for nv in n1:
            vv = eval_mask(cc_one, nv) & (y7 & A)
            if (v1 ^ vv).bit_count() < v1.bit_count(): v1 ^= vv; m1 ^= nv
        s9 = v0 | v1
        sc = s9.bit_count()
        if sc < min_s9:
            min_s9 = sc
            sub9 = y9 | s9
            l9 = solve([c & sub9 for c in cc_one], y9)
            print(f"    new min |y7 & ~fi|={sc} (|sub9|={12+sc}), AFFINE PRE_NINE={l9 is not None}!", flush=True)
            if l9 is not None: aff_hits += 1
    print(f"  Min |y7 & ~fi| = {min_s9}, affine PRE_NINE hits = {aff_hits}")


if __name__ == "__main__":
    locate_2_hits()
    synth_l7_lift_pos()
    probe_fold_k_affine_p9()
