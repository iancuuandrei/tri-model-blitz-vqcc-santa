# SPDX-License-Identifier: Apache-2.0
"""Slice-coverage guided XOR-AND synthesis for:
  1. Full w21 (n=8, care=191) at depth 3 and 4!
  2. w22 (n=7, care=95) - can we beat fusion36's 6.0 T?
  3. SPEC[13] (n=6, care=56) - can we beat fusion36's 5.0 T?
  4. Q00 (n=6, care=57) and H0 (n=7, care=106) and 22b_t13 (n=7, care=111).
Saves best found circuits to JSON for immediate gate emission & verification!"""
import sys, itertools, time, random, json
import numpy as np
sys.path.insert(0, str(__file__.rsplit("exp", 1)[0]))
from exp.synth_w21 import get_expanded_prefix, truth_table, bitvecs, gf2_quad_check, minimize_symp_rank
from exp.synth_w21_fast import eval_aff

def slice_search(name, spts, sy, n, n_hidden=3, budget_s=12.0, beam_w=12, seed=42, target_tot=None):
    t0 = time.time()
    rng = random.Random(seed)
    ones, xs, yt = bitvecs(spts, sy, n)

    # Build informative slices (1-var, 2-var, and 3-var MSB slices for n>=7)
    slices = []
    for i in range(n):
        for b in (0, 1):
            sm = 0
            for r, z in enumerate(spts):
                if ((int(z) >> i) & 1) == b: sm |= 1 << r
            if sm.bit_count() >= 6: slices.append(sm)
    if n >= 6:
        for i in range(max(0, n - 4), n):
            for j in range(i + 1, n):
                for bi in (0, 1):
                    for bj in (0, 1):
                        sm = 0
                        for r, z in enumerate(spts):
                            if (((int(z) >> i) & 1) == bi) and (((int(z) >> j) & 1) == bj):
                                sm |= 1 << r
                        if sm.bit_count() >= 8: slices.append(sm)
    if n >= 8:
        # Add 3-var octant slices on top v bits (v6, v5, v4 -> indices 6, 5, 4)
        for o in range(8):
            sm = 0
            for r, z in enumerate(spts):
                if ((int(z) >> 4) & 7) == o: sm |= 1 << r
            if sm.bit_count() >= 6: slices.append(sm)

    def in_quad_span(ws, mask=ones):
        basis = {}
        def ins(w):
            w &= mask
            while w:
                p = w.bit_length() - 1
                if p not in basis: basis[p] = w; return
                w ^= basis[p]
        ins(ones)
        for w in ws: ins(w)
        d = len(ws)
        for i in range(d):
            wi = ws[i] & mask
            if not wi: continue
            for j in range(i + 1, d):
                ins(wi & ws[j])
        z = yt & mask
        while z:
            p = z.bit_length() - 1
            if p not in basis: return False
            z ^= basis[p]
        return True

    def score_ws(ws):
        if in_quad_span(ws, ones):
            return 100000
        sc = 0
        for sm in slices:
            if in_quad_span(ws, sm):
                sc += sm.bit_count()
        return sc

    beam = [(score_ws(xs), list(xs), [])]
    best = None

    for depth in range(1, n_hidden + 1):
        next_cands = []
        for sc0, ws, gates in beam:
            if time.time() - t0 > budget_s: break
            d = len(ws)
            base = {}
            def ins_b(w):
                while w:
                    p = w.bit_length() - 1
                    if p not in base: base[p] = w; return
                    w ^= base[p]
            ins_b(ones)
            for w in ws: ins_b(w)
            for i in range(d):
                for j in range(i + 1, d): ins_b(ws[i] & ws[j])
            base_z = yt
            for p in sorted(base.keys(), reverse=True):
                if (base_z >> p) & 1: base_z ^= base[p]

            ntry = 150 if depth < n_hidden else 1200
            seen_g = set()
            for t in range(ntry):
                if time.time() - t0 > budget_s: break
                ma = rng.randrange(2, 1 << (d + 1))
                mb = rng.randrange(2, 1 << (d + 1))
                if (ma & ~1) == (mb & ~1): continue
                g = eval_aff(ones, ws, ma) & eval_aff(ones, ws, mb)
                if not g or g == ones or g in seen_g: continue
                seen_g.add(g)
                extra = {}
                for col in [g] + [g & w for w in ws]:
                    w = col
                    while w:
                        p = w.bit_length() - 1
                        if p in base: w ^= base[p]
                        elif p in extra: w ^= extra[p]
                        else: extra[p] = w; break
                z = base_z
                while z:
                    p = z.bit_length() - 1
                    if p in base: z ^= base[p]
                    elif p in extra: z ^= extra[p]
                    else: break
                if z == 0:
                    ok, sol, _ = gf2_quad_check(ones, ws + [g], yt)
                    rk, bsol, dd, pairs = minimize_symp_rank(sol, 11)
                    tot = depth + rk
                    if best is None or tot < best[0]:
                        best = (tot, depth, rk, gates + [(ma, mb)], int(bsol), dd, pairs)
                        print(f"  [{name}] NEW BEST depth={depth}, rank={rk} => {tot} T! ({time.time()-t0:.2f}s)", flush=True)
                        if target_tot is not None and tot <= target_tot:
                            return best
                elif depth < n_hidden:
                    sc = score_ws(ws + [g])
                    next_cands.append((sc, ws + [g], gates + [(ma, mb)]))
        if time.time() - t0 > budget_s: break
        next_cands.sort(key=lambda x: -x[0])
        beam = []
        seen_f = set()
        for item in next_cands:
            fk = frozenset(item[1])
            if fk not in seen_f:
                seen_f.add(fk); beam.append(item)
            if len(beam) >= beam_w: break
        if beam:
            print(f"  [{name}] depth={depth} ({time.time()-t0:.2f}s), top_sc={beam[0][0]}, best={best[0] if best else None}", flush=True)
    return best

if __name__ == "__main__":
    v, u, R, S = get_expanded_prefix()
    vbits = [(v >> i) & 1 for i in range(7)]
    results = {}

    # 1. SPEC[13]: current = 5 T (3 hidden + rank 2). Try to hit 4 T!
    p13, y13 = truth_table(vbits[2:] + [(R[13]>>22)&1], S[13]^S[14])
    print("=== 1. SPEC[13] (n=6, care=56, current=5.0 T) ===")
    r13 = slice_search("SPEC13", p13, y13, 6, n_hidden=3, budget_s=6.0, beam_w=12, seed=11, target_tot=4)
    results["SPEC13"] = r13[0] if r13 else None

    # 2. w22: current = 6 T. Try to hit 4 or 5 T!
    pw22, yw22 = truth_table(vbits[1:] + [S[12]], S[13])
    print("\n=== 2. w22 (n=7, care=95, current=6.0 T) ===")
    rw22 = slice_search("w22", pw22, yw22, 7, n_hidden=3, budget_s=8.0, beam_w=12, seed=11, target_tot=4)
    results["w22"] = rw22[0] if rw22 else None

    # 3. 22b_t13 (n=7, care=111) - quick check for 22-bit reduced adjoint
    p22_13, y22_13 = truth_table(vbits[1:] + [(R[13]>>21)&1], S[13]^S[14])
    print("\n=== 3. 22b_t13 (n=7, care=111) ===")
    r22_13 = slice_search("22b_t13", p22_13, y22_13, 7, n_hidden=3, budget_s=6.0, beam_w=12, seed=11, target_tot=5)
    results["22b_t13"] = r22_13[0] if r22_13 else None

    # 4. H0 = w21 on v6=0 (n=7, care=106)
    pw21, yw21 = truth_table(vbits + [S[11]], S[12])
    h0_m = ((pw21 >> 6) & 1) == 0
    ph0 = (pw21[h0_m] & 63) | (((pw21[h0_m] >> 7) & 1) << 6)
    yh0 = yw21[h0_m]
    print("\n=== 4. H0 (v6=0 of w21, n=7, care=106) ===")
    rh0 = slice_search("H0", ph0, yh0, 7, n_hidden=3, budget_s=8.0, beam_w=12, seed=11, target_tot=5)
    results["H0"] = rh0[0] if rh0 else None

    # 5. FULL w21 (n=8, care=191) at depth 3 AND depth 4!
    print("\n=== 5. FULL w21 (n=8, care=191) at depth=4 ===")
    rw21 = slice_search("w21_d4", pw21, yw21, 8, n_hidden=4, budget_s=15.0, beam_w=10, seed=11, target_tot=6)
    results["w21_d4"] = rw21[0] if rw21 else None

    print("\nSUMMARY:", results)
    # Save any winners to json!
    saved = {}
    for k, r in [("SPEC13", r13), ("w22", rw22), ("22b_t13", r22_13), ("H0", rh0), ("w21_d4", rw21)]:
        if r is not None:
            saved[k] = dict(tot=r[0], depth=r[1], rank=r[2], gates=r[3], bsol=hex(r[4]), dd=r[5])
    open("architecture/neon58_main/exp/synth_winners.json", "w").write(json.dumps(saved, indent=2))
