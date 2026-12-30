#!/usr/bin/env python3
"""1. Find 29-bit POST_Q2_STUMP (without q17) starting from original L0_b (already 29-bit with |err|=30!)
   and/or searching fresh 29-bit POST_Q1 with smaller false-positive count!
2. Synthesize ultra-compact 2-clean-ancilla circuits for BOTH w21 (=q26) and q17 (=v[2])!
   Tests:
   - Half-split: H1 (85 cares) + (~top) & Q01_diff (49 cares) + (~top & ~mid) & Q00_diff (57 cares)
   - Also direct D0 = H0 ^ H1 (106 cares) with 2-3 hidden ANDs
   - Also H0 (106 cares) + top & D1 (85 cares)!
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, time, random, json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "src"
C58 = Path(__file__).resolve().parents[1] / "council58"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neon58_main" / "exp"))

import core, scale, idle, folded, exception as E
from prefix import solve
from rare import cols
from find_w21_circuit import bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic, verify_factored, search_func, eval_poly_from_best

# ==================== PART 1: 29-bit POST_Q1 + POST_Q2_STUMP ====================
print("=== PART 1: Find 29-bit POST_Q2_STUMP (without q17) ===", flush=True)
x255 = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
h_cor = folded.correction()
u255 = 2 * P + h_cor[(P >> 7) + 2048]
y255, r255 = idle.adjusted(q_in, u255, k_route)
v255 = q_in - 128
post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)
X29 = np.column_stack([np.ones(255, dtype=np.int64)] + post29)

def map30_to_29(m):
    assert ((m >> 28) & 1) == 0
    return (m & ((1 << 28) - 1)) | ((m >> 29) << 28)

Q1_29_orig = tuple(map30_to_29(m) for m in scale.POST_Q1)
L0_bo_29 = map30_to_29(scale.POST_Q2_STUMP[0])
L0_mo_29 = map30_to_29(scale.POST_Q2_STUMP[2])
La_mo_29 = map30_to_29(scale.POST_Q2_STUMP[3])

def find_stump_for_q1(q1_masks, seed_l0b=None, tries=300):
    q1_v = scale._mask_eval(X29, q1_masks[0]) ^ (scale._mask_eval(X29, q1_masks[1]) & scale._mask_eval(X29, q1_masks[2]))
    surv = np.flatnonzero(q1_v == 1)
    tgt = (k_orig[surv] >= 8).astype(np.uint8)
    Xs = X29[surv].astype(np.uint8)
    M = len(surv)
    row_ints = [sum(int(Xs[i, j]) << j for j in range(30)) for i in range(M)]
    col_ints = [sum(int(Xs[i, j]) << i for i in range(M)) for j in range(30)]
    tgt_int = sum(int(tgt[i]) << i for i in range(M))

    def ev(m):
        r = 0
        while m:
            lsb = m & -m
            r ^= col_ints[lsb.bit_length() - 1]
            m ^= lsb
        return r

    def ns(mask_rows):
        basis = {}
        for i in range(M):
            if not ((mask_rows >> i) & 1): continue
            r = row_ints[i]
            while r:
                p = r.bit_length() - 1
                if p not in basis: basis[p] = r; break
                r ^= basis[p]
        pivs = sorted(basis.keys())
        for p in pivs:
            for q in pivs:
                if q > p and ((basis[q] >> p) & 1): basis[q] ^= basis[p]
        free = [j for j in range(30) if j not in basis]
        vecs = []
        for f in free:
            v = 1 << f
            for p, r in basis.items():
                if (r >> f) & 1: v |= 1 << p
            vecs.append(v)
        return vecs

    # Notice: for ANY affine form w2, we need:
    #  1) on ~w2 (all rows with w2==0): tgt is AFFINE -> L0_b exists!
    #  2) on w2 (all rows with w2==1): tgt ^ L0_b is RANK-1 -> La exists such that (w2 & ~La) and (w2 & La) are affine!
    # Wait: how to find w2 so that (~w2) is affine?!
    # PICK A RANDOM HYPERPLANE w2? No, (~w2) has size M/2!
    # PICK A RANDOM L0_b THAT AGREES ON 29 ROWS, OR USE seed_l0b!
    # Wait: if seed_l0b is given, check its err first!
    rng = random.Random(2026)
    if seed_l0b is not None:
        err = ev(seed_l0b) ^ tgt_int
        print(f"  seed_l0b on M={M}: |err|={err.bit_count()}, nullspace dim={len(ns(err))}", flush=True)
        # Try 1-bit & 2-bit perturbations around seed_l0b or check its nullspace!
        cands_m0 = [seed_l0b]
        for j in range(30):
            cands_m0.append(seed_l0b ^ (1 << j))
    else:
        cands_m0 = []

    # ALSO: how do you get a stump with |~w2| <= 30?
    # Pick ANY 29 rows of surv -> solve w2 = 0 on those 29 rows (with w2 != 0)!
    # Wait: if M = 115..132, a random w2 = 0 on 29 rows ALSO happens to be 0 on ~29..35 more rows!
    # No! Pick 29 rows of surv -> solve L0_b = tgt on those 29 rows -> THEN check if |err| <= 29?
    # No, let's check BOTH: (A) cands_m0 from seed_l0b, AND (B) random SA/k-opt to get |err| <= 29,
    # AND (C) directly test whether ANY (w2, La) with w2 == 0 on 29 rows? No, solve L0_b on (w2==0) ONLY works if |w2==0| <= 30 (rare for random w2!).
    # Wait: WHY did Original POST_Q2_STUMP have |err_o| = 30 AND rank(X30s[err_o]) = 29?!
    # Because in 30 variables (31 columns including const!), 30 rows ALWAYS have rank <= 30 (actually <= 30 < 31, so nullspace dim >= 1 ALWAYS!!)!
    # WAIT A SECOND!! IN 29 VARIABLES (30 COLUMNS INCLUDING CONST!), **29 ROWS ALWAYS HAVE RANK <= 29 < 30, SO NULLSPACE DIM >= 1 ALWAYS!!**
    # Look at seed_l0b: |err| = 30 on 30 columns -> might have rank 29 (nullspace dim 1) OR rank 30!
    # Let's check seed_l0b AND let's check if we can search a fresh Q1_29 with M <= 115 (so |err| <= 29 is EASY!!)!
    for m0 in cands_m0:
        err = ev(m0) ^ tgt_int
        vecs = ns(err)
        if not vecs:
            continue
        print(f"  m0={hex(m0)}: |err|={err.bit_count()}, ns_dim={len(vecs)}!", flush=True)
        for v in vecs:
            if v <= 1: continue
            w2_m = v ^ 1
            w2_val = ev(w2_m)
            # Now on w2_val, we want err to be rank-1 quadratic: L0_m ^ (La & Lb)!
            # Use class_opt.one_product logic directly on (Xs[w2_val==1], err[w2_val==1])!!
            w1_idx = [i for i in range(M) if (w2_val >> i) & 1]
            sub_cols = [c & w2_val for c in col_ints]
            e_sub = err & w2_val
            # Try original La_mo_29 first, then 20000 random La!
            test_las = [La_mo_29] + [rng.getrandbits(30) for _ in range(25000)]
            for la_m in test_las:
                if (la_m >> 1) == 0: continue
                la_val = ev(la_m) & w2_val
                s0 = w2_val ^ la_val
                s1 = la_val
                if s0.bit_count() > 35 or s1.bit_count() > 35: continue
                b0 = solve([c & s0 for c in sub_cols], e_sub & s0)
                if b0 is None: continue
                b1 = solve([c & s1 for c in sub_cols], e_sub & s1)
                if b1 is None: continue
                lb_m = b0 ^ b1
                a0, a1, a2 = w2_m >> 1, la_m >> 1, lb_m >> 1
                if a0 and a1 and a2 and (a0 ^ a1) and (a0 ^ a2) and (a1 ^ a2) and (a0 ^ a1 ^ a2):
                    stump = (m0, w2_m, b0, la_m, lb_m)
                    q2_v = scale._mask_eval(X29, m0) ^ (
                        scale._mask_eval(X29, w2_m) & (
                            scale._mask_eval(X29, b0) ^ (
                                scale._mask_eval(X29, la_m) & scale._mask_eval(X29, lb_m)
                            )
                        )
                    )
                    assert np.array_equal(q1_v & q2_v, (k_orig >= 8).astype(np.int64))
                    return stump
    return None

stump29 = find_stump_for_q1(Q1_29_orig, seed_l0b=L0_bo_29)
print("Stump29 on Q1_29_orig:", stump29, flush=True)

# If not found on Q1_29_orig, search fresh 29-bit Q1 with low fp (so surv <= 115, making rank-1 Q2 or stump EASY)!
if stump29 is None:
    print("  Searching fresh 29-bit Q1 with small fp...", flush=True)
    one255 = (1 << 255) - 1
    mask63 = (1 << 63) - 1
    mask192 = one255 ^ mask63
    pk29 = [int.from_bytes(np.packbits(X29[:, j].astype(np.uint8), bitorder="little"), "little") for j in range(30)]
    def ev255(m):
        r = 0
        while m:
            lsb = m & -m
            r ^= pk29[lsb.bit_length() - 1]
            m ^= lsb
        return r
    rng = random.Random(999)
    best_q1s = []
    for trial in range(8000):
        am = rng.getrandbits(30)
        if (am >> 1) == 0: continue
        A = ev255(am)
        s0 = mask63 & ~A; s1 = mask63 & A
        if s0.bit_count() > 31 or s1.bit_count() > 31: continue
        b0 = solve([c & s0 for c in pk29], s0)
        if b0 is None: continue
        b1 = solve([c & s1 for c in pk29], s1)
        if b1 is None: continue
        q1_val = (ev255(b0) & ~A) | (ev255(b1) & A)
        fp = (q1_val & mask192).bit_count()
        if fp <= 62:
            best_q1s.append((fp, (b0, am, b0 ^ b1)))
    best_q1s.sort(key=lambda t: t[0])
    print(f"  Found {len(best_q1s)} 29-bit Q1 with fp<=62; top 10 fp: {[t[0] for t in best_q1s[:10]]}", flush=True)
    # On small surv (63 + fp <= 115), we can find a stump directly by testing random w2 with |~w2| <= 31 OR 1-product directly!
    for fp, q1m in best_q1s[:25]:
        q1_v = scale._mask_eval(X29, q1m[0]) ^ (scale._mask_eval(X29, q1m[1]) & scale._mask_eval(X29, q1m[2]))
        surv = np.flatnonzero(q1_v == 1)
        tgt = (k_orig[surv] >= 8).astype(np.uint8)
        Xs = X29[surv].astype(np.uint8)
        M = len(surv)
        col_ints = [sum(int(Xs[i, j]) << i for i in range(M)) for j in range(30)]
        tgt_int = sum(int(tgt[i]) << i for i in range(M))
        allM = (1 << M) - 1
        def evM(m):
            r = 0
            while m:
                lsb = m & -m
                r ^= col_ints[lsb.bit_length() - 1]
                m ^= lsb
            return r
        # Wait: on M <= 115, try random w2 such that |~w2| <= 32 AND tgt is affine on ~w2 (i.e. pick w2 == 0 on 29 rows? No, random w2 has ~M/2 zeros -> 55 rows!).
        # Better: solve L0_b on 29 random rows -> hill-climb to |err| <= 29!!
        # Wait: for M = 100..115, greedy 2-opt hits |err| <= 29 easily! Let's try!
        row_ints = [sum(int(Xs[i, j]) << j for j in range(30)) for i in range(M)]
        for _r in range(80):
            m0 = rng.getrandbits(30)
            err = evM(m0) ^ tgt_int
            w = err.bit_count()
            while True:
                bj = -1; bw = w
                for j in range(30):
                    nw = (err ^ col_ints[j]).bit_count()
                    if nw < bw: bw = nw; bj = j
                if bj < 0: break
                m0 ^= (1 << bj); err ^= col_ints[bj]; w = bw
            if w > 31: continue
            # 2-opt
            while w > 29:
                imp = False
                for j1 in range(30):
                    e1 = err ^ col_ints[j1]
                    for j2 in range(j1 + 1, 30):
                        nw = (e1 ^ col_ints[j2]).bit_count()
                        if nw < w:
                            m0 ^= (1 << j1) | (1 << j2); err = e1 ^ col_ints[j2]; w = nw; imp = True; break
                    if imp: break
                if not imp: break
            if w <= 29:
                print(f"  Hit |err|={w} on M={M} (fp={fp})!", flush=True)
                stump29 = find_stump_for_q1(q1m, seed_l0b=m0)
                if stump29 is not None:
                    Q1_29_best = q1m
                    print(f"  SUCCESS!! Q1_29={q1m}, POST_Q2_STUMP_29={stump29}", flush=True)
                    break
        if stump29 is not None:
            break

# ==================== PART 2: Compress w21 (=q26) AND q17 (=v[2]) ====================
print("\n=== PART 2: Compress w21 (=q26) and q17 (=v[2]) on 2 clean ancillas ===", flush=True)
base_db = np.load(C58 / "base.npy", mmap_mode="r")
w21_tab = {}; q17_tab = {}
for lo in range(0, len(base_db), 500000):
    sl = slice(lo, min(lo + 500000, len(base_db)))
    d0 = base_db[sl]
    q = d0["q"].astype(np.int64); v = q - 128
    u = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
    y, _ = idle.main(q, u)
    # w21(v0..v6, w20): bit 0..6 = v0..v6, bit 7 = w20
    k21 = v | (((y >> 19) & 1) << 7)
    for z in np.unique((k21 << 1) | ((y >> 20) & 1)).tolist():
        w21_tab[z >> 1] = z & 1
    # q17(w19..w25, q16): bit 0..6 = w19..w25, bit 7 = q16 (so bit 6=w25, bit 5=w24 match v6, v5!)
    k17 = ((y >> 18) & 0x7F) | (((v >> 1) & 1) << 7)
    for z in np.unique((k17 << 1) | ((v >> 2) & 1)).tolist():
        q17_tab[z >> 1] = z & 1

def synth_half_split(name, tab):
    pts = np.array(sorted(tab.keys()), dtype=np.int64)
    y = np.array([tab[p] for p in pts], dtype=np.int64)
    # Bit 6 is top bit (v6 for w21, w25 for q17), bit 5 is 2nd top bit (v5 for w21, w24 for q17).
    # Split 1: H1 (bit 6 == 1, 85 cares, 7 vars: bits 0..5 + bit 7)
    m1 = ((pts >> 6) & 1) == 1
    p1 = (pts[m1] & 63) | (((pts[m1] >> 7) & 1) << 6)
    y1 = y[m1]
    m0 = ~m1
    p0 = (pts[m0] & 63) | (((pts[m0] >> 7) & 1) << 6)
    y0 = y[m0]

    print(f"\n--- {name}: H1 (85 cares, n=7) ---", flush=True)
    # Search 2-hidden-AND (2 clean wires, 0 extra T!) for H1!
    best_h1 = None
    for sd in (1, 2, 3, 4):
        r = search_func(f"{name}_H1_s{sd}", p1, y1, 7, n_hidden=2, budget_s=3.0, beam_w=10, seed=sd, want_tot=4)
        if r and (best_h1 is None or r[0] < best_h1[0]):
            best_h1 = r
            if best_h1[0] <= 4: break
    if best_h1 is None:
        r = search_func(f"{name}_H1_d3", p1, y1, 7, n_hidden=3, budget_s=4.0, beam_w=10, seed=10, want_tot=4)
        best_h1 = r
    print(f"  {name} best H1: {best_h1[:3] if best_h1 else None}", flush=True)

    # Now evaluate H1 on p0 (bit 6 == 0) -> residual d0 = y0 ^ H1(p0)!
    # Split p0 by bit 5: Q01 (bit 5 == 1, 49 cares, 6 vars: bits 0..4 + bit 6(=orig bit 7))
    #                   Q00 (bit 5 == 0, 57 cares, 6 vars: bits 0..4 + bit 6(=orig bit 7))
    h1_on_p0, _ = eval_poly_from_best(best_h1, 7, p0)
    d0 = y0 ^ h1_on_p0
    m01 = ((p0 >> 5) & 1) == 1
    p01 = (p0[m01] & 31) | (((p0[m01] >> 6) & 1) << 5)
    y01 = d0[m01]
    m00 = ~m01
    p00 = (p0[m00] & 31) | (((p0[m00] >> 6) & 1) << 5)
    y00 = d0[m00]

    print(f"--- {name}: Q01_diff (49 cares, n=6) ---", flush=True)
    best_q01 = None
    for sd in (1, 2, 3):
        r = search_func(f"{name}_Q01_s{sd}", p01, y01, 6, n_hidden=2, budget_s=2.5, beam_w=10, seed=sd, want_tot=2)
        if r and (best_q01 is None or r[0] < best_q01[0]):
            best_q01 = r
            if best_q01[0] <= 2: break
    print(f"  {name} best Q01_diff: {best_q01[:3] if best_q01 else None}", flush=True)

    # Evaluate Q01_diff on p00 -> Q00_rem = y00 ^ Q01_diff(p00) (57 cares, n=6)!
    # Because (~bit6) & (Q01_diff ^ (~bit5) & Q00_rem) masks Q01_diff by ONLY (~bit6) (1 wire!)
    # and masks Q00_rem by (~bit6 & ~bit5)!
    q01_on_p00, _ = eval_poly_from_best(best_q01, 6, p00)
    y00_rem = y00 ^ q01_on_p00
    print(f"--- {name}: Q00_rem (57 cares, n=6) ---", flush=True)
    best_q00 = None
    for sd in (1, 2, 3, 4):
        r = search_func(f"{name}_Q00_s{sd}", p00, y00_rem, 6, n_hidden=2, budget_s=3.5, beam_w=12, seed=sd, want_tot=3)
        if r and (best_q00 is None or r[0] < best_q00[0]):
            best_q00 = r
            if best_q00[0] <= 3: break
    if best_q00 is None:
        for sd in (10, 11):
            r = search_func(f"{name}_Q00_d3_s{sd}", p00, y00_rem, 6, n_hidden=3, budget_s=4.0, beam_w=12, seed=sd, want_tot=4)
            if r and (best_q00 is None or r[0] < best_q00[0]):
                best_q00 = r
                if best_q00[0] <= 4: break
    print(f"  {name} best Q00_rem: {best_q00[:3] if best_q00 else None}", flush=True)

    # Also test Q00_raw (y00 directly, without Q01_diff XORed in) just in case!
    def pack(r, n):
        if r is None: return None
        tot, depth, rk, gates, bsol, dd, pairs = r
        const, lin, prods = factor_quadratic(bsol, dd, pairs)
        return dict(tot=tot, depth=depth, rank=rk, gates=gates, const=const, lin=lin, prods=prods, n=n)
    return dict(H1=pack(best_h1, 7), Q01_diff=pack(best_q01, 6), Q00_rem=pack(best_q00, 6))

res_w21 = synth_half_split("w21", w21_tab)
res_q17 = synth_half_split("q17", q17_tab)
out = dict(w21=res_w21, q17=res_q17, stump29=list(stump29) if stump29 else None)
if stump29 and 'Q1_29_best' in globals():
    out['Q1_29'] = list(Q1_29_best)
else:
    out['Q1_29'] = list(Q1_29_orig)
(OUT / "synth_w21_q17_stump.json").write_text(json.dumps(out, indent=2) + "\n")
print("\nDONE! Saved synth_w21_q17_stump.json", flush=True)
