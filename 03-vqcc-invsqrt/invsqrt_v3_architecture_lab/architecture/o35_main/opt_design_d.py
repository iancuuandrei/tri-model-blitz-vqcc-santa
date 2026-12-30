# SPDX-License-Identifier: Apache-2.0
"""Exhaustively optimize the 17 free 2-choice bits of h_cut(u) (2^17 = 131,072 choices!)
and measure the exact shared-AND + quadratic-rank cost of Design D (1-row HEAD: S = Xhi + C(v) + t=14)
under bounded clean-wire workspace (2-3 held intermediates + 1 HMR-CZ transient wire, NO LUT)."""
import sys
import time
import random
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fast_synth import load_cache, min_quad_rank, eval_aff, gf2_solve_all


def bits_to_int(arr):
    w = 0
    for i, b in enumerate(arr):
        if b:
            w |= 1 << i
    return w


def anf_walsh_32(vec32):
    """Fast Mobius transform on 5 variables (length 32 array of ints/uints)."""
    a = vec32.copy()
    for b in range(5):
        step = 1 << b
        a = a.reshape(-1, 2, step)
        a[:, 1, :] ^= a[:, 0, :]
        a = a.reshape(-1)
    return a


def anf_walsh_64(vec64):
    """Fast Mobius transform on 6 variables (length 64)."""
    a = vec64.copy()
    for b in range(6):
        step = 1 << b
        a = a.reshape(-1, 2, step)
        a[:, 1, :] ^= a[:, 0, :]
        a = a.reshape(-1)
    return a


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1
    Xhi = Xs >> 1
    d = 129 + 2 * v
    h = (4096 + Xhi) // d
    h_sets = [sorted(set(h[v == vv].tolist())) for vv in range(64)]
    h_lo = np.array([hs[1] if len(hs) == 2 else hs[0] for hs in h_sets], dtype=np.int64)
    h_hi = np.array([hs[1] if len(hs) == 2 else hs[0] + 1 for hs in h_sets], dtype=np.int64)

    # 5-bit u = v >> 1
    u32 = np.arange(32, dtype=np.int64)
    h_u_lo = np.array([max(h_lo[2 * u : 2 * u + 2]) for u in range(32)], dtype=np.int64)
    h_u_hi = np.array([min(h_hi[2 * u : 2 * u + 2]) for u in range(32)], dtype=np.int64)
    free_idx = np.flatnonzero(h_u_lo < h_u_hi)
    n_free = len(free_idx)
    print(f"5-bit h_cut(u): {n_free} free bits -> {1 << n_free} total valid functions!", flush=True)

    # Vectorized search over all 2^17 choices of h_cut(u) to minimize degree / high-degree ANF terms of:
    #   1) C_even(u) = (4096 - h_u * (129 + 4*u)) & 511
    #   2) C_full(v) = (4096 - h_u[v>>1] * (129 + 2*v)) & 511
    #   3) h4(u) = h_u - 16
    # Precompute popcount of 0..31 and 0..63
    wt5 = np.array([i.bit_count() for i in range(32)], dtype=np.int64)
    wt6 = np.array([i.bit_count() for i in range(64)], dtype=np.int64)
    hi5 = wt5 >= 3  # degree >= 3 monomials on 5 vars (16 monomials)
    hi5_4 = wt5 >= 4  # degree >= 4 monomials (6 monomials)
    hi6 = wt6 >= 3  # degree >= 3 monomials on 6 vars

    # Evaluate in chunks of 4096 masks!
    t0 = time.time()
    d_even = 129 + 4 * u32
    d_odd = 131 + 4 * u32

    best_even = (10**9, None)
    best_full = (10**9, None)
    best_h4 = (10**9, None)
    best_full_deg4 = (10**9, None)

    masks_all = np.arange(1 << n_free, dtype=np.int64)
    for start in range(0, 1 << n_free, 4096):
        ms = masks_all[start : start + 4096]
        B = len(ms)
        hu = np.broadcast_to(h_u_lo, (B, 32)).copy()
        for bi, ui in enumerate(free_idx):
            hu[:, ui] += (ms >> bi) & 1

        # Compute C_even [B, 32] and C_odd [B, 32]
        ce = (4096 - hu * d_even[None, :]) & 511
        co = (4096 - hu * d_odd[None, :]) & 511
        # Mobius transform along axis 1 (5 vars) on packed 9-bit integers!
        # Since XOR is bitwise on integers, Mobius transform transforms ALL 9 BITS AT ONCE!
        a_ce = ce.copy()
        a_co = co.copy()
        a_h4 = (hu - 16).copy()
        for b in range(5):
            step = 1 << b
            a_ce = a_ce.reshape(B, -1, 2, step); a_ce[:, :, 1, :] ^= a_ce[:, :, 0, :]; a_ce = a_ce.reshape(B, 32)
            a_co = a_co.reshape(B, -1, 2, step); a_co[:, :, 1, :] ^= a_co[:, :, 0, :]; a_co = a_co.reshape(B, 32)
            a_h4 = a_h4.reshape(B, -1, 2, step); a_h4[:, :, 1, :] ^= a_h4[:, :, 0, :]; a_h4 = a_h4.reshape(B, 32)
        # For 6-bit C_full(v0, u): ANF(v0=0) is a_ce, ANF(v0=1 term) is a_ce ^ a_co!
        a_diff = a_ce ^ a_co

        # Score 1: count of (bit, deg>=3 monomial) in C_even (plus heavy weight on deg>=4)
        # Use bit_count via lookup table for 0..511!
        bc = np.array([i.bit_count() for i in range(512)], dtype=np.int32)
        sc_ce = bc[a_ce[:, hi5]].sum(1) + 4 * bc[a_ce[:, hi5_4]].sum(1)
        idx = int(np.argmin(sc_ce))
        if int(sc_ce[idx]) < best_even[0]:
            best_even = (int(sc_ce[idx]), int(ms[idx]))

        # Score 2: count of deg>=3 terms in C_full (a_ce on wt5>=3, and a_diff on wt5>=2 since v0 adds +1 deg!)
        sc_full = (bc[a_ce[:, wt5 >= 3]].sum(1) + bc[a_diff[:, wt5 >= 2]].sum(1)
                   + 4 * (bc[a_ce[:, wt5 >= 4]].sum(1) + bc[a_diff[:, wt5 >= 3]].sum(1)))
        idx = int(np.argmin(sc_full))
        if int(sc_full[idx]) < best_full[0]:
            best_full = (int(sc_full[idx]), int(ms[idx]))

        # Score 3: minimize max degree / deg>=4 terms in C_full!
        sc_d4 = (bc[a_ce[:, wt5 >= 4]].sum(1) + bc[a_diff[:, wt5 >= 3]].sum(1)
                 + 10 * (bc[a_ce[:, wt5 >= 5]].sum(1) + bc[a_diff[:, wt5 >= 4]].sum(1)))
        idx = int(np.argmin(sc_d4))
        if int(sc_d4[idx]) < best_full_deg4[0]:
            best_full_deg4 = (int(sc_d4[idx]), int(ms[idx]))

        # Score 4: h4(u) deg>=3 terms
        sc_h4 = bc[a_h4[:, hi5]].sum(1) + 4 * bc[a_h4[:, hi5_4]].sum(1)
        idx = int(np.argmin(sc_h4))
        if int(sc_h4[idx]) < best_h4[0]:
            best_h4 = (int(sc_h4[idx]), int(ms[idx]))

    print(f"Exhaustive 2^17 scan done in {time.time()-t0:.2f}s!", flush=True)
    print(f"  best_even={best_even}, best_full={best_full}, best_full_deg4={best_full_deg4}, best_h4={best_h4}", flush=True)

    # Inspect the winning h_cut(u) choices in detail!
    v64 = np.arange(64, dtype=np.int64)
    d64 = 129 + 2 * v64
    xs5 = [bits_to_int((u32 >> i) & 1) for i in range(5)]
    xs6 = [bits_to_int((v64 >> i) & 1) for i in range(6)]
    ones5 = (1 << 32) - 1
    ones6 = (1 << 64) - 1

    def decode_hu(m):
        hu = h_u_lo.copy()
        for bi, ui in enumerate(free_idx):
            hu[ui] += (m >> bi) & 1
        return hu

    for label, (_, m) in [("best_h4", best_h4), ("best_even", best_even), ("best_full", best_full), ("best_full_deg4", best_full_deg4)]:
        hu = decode_hu(m)
        h4 = hu - 16
        ce = (4096 - hu * d_even) & 511
        cf = (4096 - hu[v64 >> 1] * d64) & 511
        # Compute bit degrees of h4, ce, cf!
        def bit_degs_5(arr, nbits):
            a = anf_walsh_32(arr)
            return [max((int(wt5[i]) for i in range(32) if (a[i] >> b) & 1), default=0) for b in range(nbits)]
        def bit_degs_6(arr, nbits):
            a = anf_walsh_64(arr)
            return [max((int(wt6[i]) for i in range(64) if (a[i] >> b) & 1), default=0) for b in range(nbits)]
        print(f"\n--- {label} (mask={m}) ---")
        print(f"  hu = {hu.tolist()}")
        print(f"  h4[0..3] degs (5b): {bit_degs_5(h4, 4)}")
        print(f"  ce[0..8] degs (5b): {bit_degs_5(ce, 9)}")
        print(f"  cf[0..8] degs (6b): {bit_degs_6(cf, 9)}")

    # NOW: Test how many shared ANDs (m_0, m_1, m_2) on 5-bit u make ALL 9 bits of ce[0..8] QUADRATIC (rank r_i)!
    # Remember: with 3 held wires (m_0, m_1, m_2) on 5-bit u:
    #   Cost of computing C_even[0..8] via quadratic-rank evaluation on 1 transient wire = 3 + sum(r_i)!!
    #Wait: let's check BOTH 2 held wires and 3 held wires on best_h4 and best_even!
    print("\n=== Test 2-3 shared hidden ANDs + quadratic rank for C_even(u) & h4(u) ===")
    for label, (_, m) in [("best_h4", best_h4), ("best_even", best_even), ("best_full_deg4", best_full_deg4)]:
        hu = decode_hu(m)
        h4 = hu - 16
        ce = (4096 - hu * d_even) & 511
        # Check rank of h4[0..3] with 0, 1, 2 hidden ANDs!
        h4_vecs = [bits_to_int((h4 >> b) & 1) for b in range(4)]
        ce_vecs = [bits_to_int((ce >> b) & 1) for b in range(9)]
        # Find 2 or 3 hidden ANDs of u[0..4] that jointly make as many of h4_vecs / ce_vecs quadratic as possible!
        # Since n=5, there are only 2^6 = 64 affine forms! Let's build ALL distinct quadratic products g = L1 & L2!
        affs = []
        for am in range(2, 64):
            affs.append((am, eval_aff(ones5, xs5, am)))
        prods = []
        seen_p = set()
        for i in range(len(affs)):
            for j in range(i + 1, len(affs)):
                if (affs[i][0] & ~1) == (affs[j][0] & ~1): continue
                g = affs[i][1] & affs[j][1]
                if g and g != ones5 and g not in seen_p:
                    seen_p.add(g); prods.append((affs[i][0], affs[j][0], g))
        print(f"  [{label}] 5-bit distinct quadratic products: {len(prods)}")

        def count_quad_solved(ws, vecs):
            # Build quadratic span of ws
            d = len(ws)
            cols = [ones5] + ws + [ws[i] & ws[j] for i in range(d) for j in range(i + 1, d)]
            b = {}
            for w in cols:
                while w:
                    p = w.bit_length() - 1
                    if p not in b: b[p] = w; break
                    w ^= b[p]
            solved = 0
            for v0 in vecs:
                z = v0
                while z:
                    p = z.bit_length() - 1
                    if p not in b: break
                    z ^= b[p]
                if z == 0: solved += 1
            return solved, len(b)

        print(f"    0 hidden: h4 quad={count_quad_solved(xs5, h4_vecs)[0]}/4, ce quad={count_quad_solved(xs5, ce_vecs)[0]}/9 (quad span dim={count_quad_solved(xs5, ce_vecs)[1]}/32)")
        # Greedy pick 3 hidden ANDs to maximize quad span of ce_vecs!
        ws = list(xs5)
        for step in range(4):
            best_g = None
            best_sc = (-1, -1)
            # Include chained products using current ws!
            dim = len(ws)
            rng = random.Random(step + 10)
            cand_g = list(prods) if step == 0 else []
            if step > 0:
                for _ in range(800):
                    ma = rng.randrange(2, 1 << (dim + 1))
                    mb = rng.randrange(2, 1 << (dim + 1))
                    if (ma & ~1) == (mb & ~1): continue
                    g = eval_aff(ones5, ws, ma) & eval_aff(ones5, ws, mb)
                    if g and g != ones5:
                        cand_g.append((ma, mb, g))
            for ma, mb, g in cand_g:
                s_ce, dim_q = count_quad_solved(ws + [g], ce_vecs)
                s_h4, _ = count_quad_solved(ws + [g], h4_vecs)
                sc = (s_ce + s_h4, dim_q)
                if sc > best_sc:
                    best_sc = sc
                    best_g = (ma, mb, g, s_ce, s_h4, dim_q)
            ws.append(best_g[2])
            print(f"    +{step+1} hidden: h4 quad={best_g[4]}/4, ce quad={best_g[3]}/9 (quad span dim={best_g[5]}/32)")
            if best_g[3] == 9 and best_g[4] == 4:
                # Compute exact symplectic ranks of all 9 ce bits and 4 h4 bits!
                rks_ce = [min_quad_rank(ones5, ws, tv, max_null_enum=10)[0] for tv in ce_vecs]
                rks_h4 = [min_quad_rank(ones5, ws, tv, max_null_enum=10)[0] for tv in h4_vecs]
                print(f"    ALL SOLVED at {step+1} hidden! ce ranks={rks_ce} (sum={sum(rks_ce)}), h4 ranks={rks_h4} (sum={sum(rks_h4)})")
                break

if __name__ == "__main__":
    main()
