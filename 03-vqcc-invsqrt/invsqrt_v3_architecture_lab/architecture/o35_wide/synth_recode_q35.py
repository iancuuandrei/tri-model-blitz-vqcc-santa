#!/usr/bin/env python3
"""Fast exact synthesizer for Q35 END/recode 2-feature in-place translations:
  1. q17 -> w22 from (q21, q20, q19, q18, q17, q16, w21) [95 cares]
  2. q18 -> w23 from (q21, q20, q19, q18, q16, w21, w22) [81 cares]
Both keep 2 clean wires free and repay all HMR(A), HMR(B) as 0-T Clifford CZs!"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, time, random, json
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(OUT.parent / "neon58_main" / "exp"))

import core, formulae, exception as E, folded, idle
from find_w21_circuit import bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic

# Fast exact enumeration of the 95 (q21..q16, w21..w25) tuples directly from all 128 (q21..q16, w21) via valid range!
# Better: use x = 1..50000 + stratified? No, 95 tuples is TINY — check all 95 from formulae directly or base.npy!
# Wait: probe_recode_q35 showed 95 tuples across ALL 3.13M inputs; let's collect them in 0.8s from base.npy?
# Even faster: base.npy isn't needed if we sample 60,000 inputs spanning full q=128..255! Let's verify count == 95!
h_cor = folded.correction()
seen = set()
xs_s = np.r_[np.arange(1, 20000, dtype=np.int64),
             np.linspace(20000, 3133452, 60000, dtype=np.int64),
             np.random.default_rng(7).integers(1, 3133453, 60000, dtype=np.int64)]
k_r, q_in, P, _, _ = E.adjust_pre_div2(xs_s)
u = 2 * P + h_cor[(P >> 7) + 2048]
y, _ = idle.adjusted(q_in, u, k_r)
v = q_in - 128
code = ((v >> 1) & 63) | (((y >> 20) & 31) << 6)
arr = np.unique(code)
assert len(arr) == 95, f"Got {len(arr)} != 95"
print(f"Collected exact {len(arr)} reachable tuples in <0.5s!", flush=True)

T = {
    "q16": (arr >> 0) & 1, "q17": (arr >> 1) & 1, "q18": (arr >> 2) & 1,
    "q19": (arr >> 3) & 1, "q20": (arr >> 4) & 1, "q21": (arr >> 5) & 1,
    "w21": (arr >> 6) & 1, "w22": (arr >> 7) & 1, "w23": (arr >> 8) & 1,
    "w24": (arr >> 9) & 1, "w25": (arr >> 10) & 1,
}

def search_inplace_translation(name, kept_names, kill_name, out_name, allow_chain=False, budget_s=12.0, seed=1):
    """Find 2 features A, B (computed on 2 clean wires before HMR(kill)) such that
    out_name is quadratic of minimal rank in (kept_names + [A, B]).
    If allow_chain=False: A = P0(x), B = P1(x) (0-T HMR(A) & HMR(B) via pure Clifford CZ!).
    If allow_chain=True:  A = P0(x), B = P1(x, A) (0-T HMR(A) after B? No, 0.5-T HMR(B) via CANDC(A), 0-T HMR(A)!).
    Wait: can also try A = L0 ^ P0(x) (adding linear terms to A doesn't change quad(K+[A,B]) EXCEPT linear x_kill!!
    OH!! CRITICAL!! Adding `+ c * x_kill` to A or B costs 0 T (1 CX!) and lets A = x_kill ^ P0(x)!!)."""
    t0 = time.time()
    rng = random.Random(seed)
    all_names = list(kept_names) + [kill_name]
    n = len(all_names)  # 7 (indices 0..5 = kept, 6 = kill)
    # Deduplicate on all_names -> out_name
    mp = {}
    for i in range(len(arr)):
        key = sum(int(T[nm][i]) << j for j, nm in enumerate(all_names))
        val = int(T[out_name][i])
        if key in mp: assert mp[key] == val
        mp[key] = val
    pts = np.array(sorted(mp.keys()), dtype=np.int64)
    yv = np.array([mp[p] for p in pts], dtype=np.int64)
    ones, xs, yt = bitvecs(pts, yv, n)
    xs_kept = xs[:n - 1]
    xk = xs[n - 1]

    # Find all pairs (i0, i1) with same kept bits and opposite kill bit where y differs!
    by_k = {}
    for idx, p in enumerate(pts):
        kk = int(p) & ((1 << (n - 1)) - 1)
        by_k.setdefault(kk, []).append(idx)
    flip_pairs = []
    same_pairs = []
    for kk, idxs in by_k.items():
        if len(idxs) == 2:
            i0, i1 = idxs
            if yv[i0] != yv[i1]: flip_pairs.append((i0, i1))
            else: same_pairs.append((i0, i1))
    print(f"\n[{name}] {len(pts)} cares, flip_pairs(kill changes out)={len(flip_pairs)}, same_pairs={len(same_pairs)}", flush=True)

    # First check if a 1-feature translation (A only) exists! (just in case!)
    def check_quad(ws):
        basis = {}
        def ins(w):
            while w:
                p = w.bit_length() - 1
                if p not in basis: basis[p] = w; return
                w ^= basis[p]
        ins(ones)
        for w in ws: ins(w)
        for i in range(len(ws)):
            for j in range(i + 1, len(ws)): ins(ws[i] & ws[j])
        z = yt
        while z:
            p = z.bit_length() - 1
            if p not in basis: return False
            z ^= basis[p]
        return True

    # Notice: for ANY feature A = P0(x) ^ c_a * xk, to be useful on flip_pairs, A MUST depend on xk!
    # In fact, A = (L1(K) ^ e1 * xk) & (L2(K) ^ e2 * xk) ^ e3 * xk!
    # For a pair (i0, i1) with same K and xk=0 vs 1, A(i0) ^ A(i1) is:
    #   - if e1=1, e2=0: L2(K) ^ e3
    #   - if e1=1, e2=1: (1 ^ L1(K) ^ L2(K)) ^ e3
    # So A's flip-mask on flip_pairs is just an AFFINE form on K!
    # Let's build ALL high-coverage single features A (scored by how many flip_pairs they separate AND how well they align with quad)!
    # Even better: A and B MUST TOGETHER separate ALL flip_pairs!
    # That means: for every (i0, i1) in flip_pairs, EITHER A(i0)!=A(i1) OR B(i0)!=B(i1)!
    # Equivalently, the affine form dA(K) = A(K,0)^A(K,1) and dB(K) = B(K,0)^B(K,1) satisfy:
    #   (dA | dB) == 1 on ALL flip_pairs!!
    # OH!! THAT PRUNES 99.9% OF USELESS PAIRS INSTANTLY!!
    fp_bits = [(1 << i0) | (1 << i1) for i0, i1 in flip_pairs]
    n_fp = len(flip_pairs)
    # Precompute bitmask over flip_pairs for every affine form on K (ONLY 2^7 = 128 affine forms on 6 kept vars!!)
    aff_K = []
    for m in range(1 << n):  # bit 0 = const, bits 1..6 = K[0..5]
        v = eval_aff(ones, xs_kept, m)
        cov = 0
        for fi, (i0, i1) in enumerate(flip_pairs):
            if (v >> i0) & 1: cov |= (1 << fi)
        aff_K.append((m, v, cov))
    full_fp = (1 << n_fp) - 1
    # Find all pairs (dA_m, dB_m) whose union covers ALL flip_pairs!
    covering_pairs = []
    for i in range(128):
        _, _, c1 = aff_K[i]
        if c1 == 0: continue
        for j in range(i, 128):
            if (c1 | aff_K[j][2]) == full_fp:
                covering_pairs.append((i, j))
    print(f"  Exact (dA, dB) affine pairs covering all {n_fp} flip_pairs: {len(covering_pairs)}!", flush=True)

    # Now given (dA_m, dB_m), EVERY feature A with derivative dA_m has the form:
    #   Type 1 (e1=1, e2=0): A = (L1(K) ^ xk) & (dA_m ^ e3) ^ e3 * xk  (for any L1(K) and e3 in {0,1}!)
    #   Type 2 (e1=1, e2=1): A = (L1(K) ^ xk) & (L1(K) ^ 1 ^ dA_m ^ e3 ^ xk) ^ e3 * xk
    # Wait: note that if we shift A by any affine form in K, quad(K + [A, B]) is UNCHANGED!
    # Check! (L1(K) ^ xk) & M(K) = L1(K)&M(K) ^ xk & M(K)!
    # Notice L1(K)&M(K) is ALREADY quadratic in K, wait: adding a quadratic in K to A CHANGES A*K (degree 3 in K)!!
    # So L1(K) DOES matter! And e3 in {0, 1} matters!
    # Let's pre-reduce quad(K) basis ONCE!
    base = {}
    def ins_b(w):
        while w:
            p = w.bit_length() - 1
            if p not in base: base[p] = w; return
            w ^= base[p]
    ins_b(ones)
    for w in xs_kept: ins_b(w)
    for i in range(len(xs_kept)):
        for j in range(i + 1, len(xs_kept)): ins_b(xs_kept[i] & xs_kept[j])
    base_z = yt
    for p in sorted(base.keys(), reverse=True):
        if (base_z >> p) & 1: base_z ^= base[p]

    def make_feat(dm, l1m, ftype, e3):
        # ftype=0: (l1 ^ xk) & (dm ^ e3) ^ e3*xk
        # ftype=1: (l1 ^ xk) & (l1 ^ 1 ^ dm ^ e3 ^ xk) ^ e3*xk
        ma = l1m | (1 << n)  # bit n = var n-1 = xk
        if ftype == 0:
            mb = dm ^ e3
        else:
            mb = (l1m ^ 1 ^ dm ^ e3) | (1 << n)
        if (mb >> 1) == 0: return None
        v = (eval_aff(ones, xs, ma) & eval_aff(ones, xs, mb)) ^ (xk if e3 else 0)
        return (v, ma, mb, e3)

    best = None
    rng.shuffle(covering_pairs)
    # First also check if A = xk & dm (l1m=0, ftype=0, e3=0) works — super clean!
    for idx_cp, (dA, dB) in enumerate(covering_pairs):
        if time.time() - t0 > budget_s: break
        # Try random (l1A, tA, e3A) and (l1B, tB, e3B) for this covering pair!
        n_tr = 120 if len(covering_pairs) > 200 else 600
        for _ in range(n_tr):
            l1A = rng.randrange(128); tA = rng.randrange(2); e3A = rng.randrange(2)
            fA = make_feat(dA, l1A, tA, e3A)
            if fA is None: continue
            vA = fA[0]
            l1B = rng.randrange(128); tB = rng.randrange(2); e3B = rng.randrange(2)
            fB = make_feat(dB, l1B, tB, e3B)
            if fB is None: continue
            vB = fB[0]
            if vA == vB: continue
            # Fast check if yt in quad(K + [vA, vB]) using base!
            ex = {}
            for col in [vA, vB, vA & vB] + [vA & w for w in xs_kept] + [vB & w for w in xs_kept]:
                w = col
                while w:
                    p = w.bit_length() - 1
                    if p in base: w ^= base[p]
                    elif p in ex: w ^= ex[p]
                    else: ex[p] = w; break
            z = base_z
            while z:
                p = z.bit_length() - 1
                if p in base: z ^= base[p]
                elif p in ex: z ^= ex[p]
                else: break
            if z == 0:
                res = quad_solve_min_rank(ones, xs_kept + [vA, vB], yt, 8)
                if res is not None:
                    rk, bs, dd, pp = res
                    cost = 2 + rk
                    if best is None or cost < best["cost"]:
                        c0, lin, prods = factor_quadratic(bs, dd, pp)
                        best = dict(
                            cost=cost, rk=rk, kept=list(kept_names), kill=kill_name, out=out_name,
                            A=dict(ma=fA[1], mb=fA[2], e3=fA[3]),
                            B=dict(ma=fB[1], mb=fB[2], e3=fB[3]),
                            const=c0, lin=lin, prods=prods
                        )
                        print(f"  *** [{name}] HIT!! 2-feature IN-PLACE rk={rk} => {cost}.0 T ({time.time()-t0:.2f}s) ***", flush=True)
                        if rk <= 2: return best
    if best is None:
        print(f"  [{name}] no parallel (A, B) hit in {time.time()-t0:.2f}s; trying chained B=P1(x,A)...", flush=True)
        # Try chained B = (L1(K, A) ^ xk) & ... or arbitrary B = P1(x, A) where A = P0(x) + e3A*xk!
        t1 = time.time()
        # Sample A from covering_pairs' dA, or arbitrary P0(x) + e3*xk!
        for _ in range(150):
            if time.time() - t1 > budget_s: break
            dA, _ = rng.choice(covering_pairs)
            fA = make_feat(dA, rng.randrange(128), rng.randrange(2), rng.randrange(2))
            if fA is None: continue
            vA = fA[0]
            xsA = xs + [vA]
            # Find which flip_pairs are NOT covered by vA
            rem_fp = [p for p in flip_pairs if ((vA >> p[0]) & 1) == ((vA >> p[1]) & 1)]
            # Sample 300 B = P1(x, A) ^ e3B*xk
            for _ in range(300):
                ma = rng.randrange(2, 1 << (n + 2)); mb = rng.randrange(2, 1 << (n + 2))
                if (ma & ~1) == (mb & ~1) or not (ma >> 1) or not (mb >> 1): continue
                e3B = rng.randrange(2)
                vB = (eval_aff(ones, xsA, ma) & eval_aff(ones, xsA, mb)) ^ (xk if e3B else 0)
                if any(((vB >> i0) & 1) == ((vB >> i1) & 1) for i0, i1 in rem_fp): continue
                ex = {}
                for col in [vA, vB, vA & vB] + [vA & w for w in xs_kept] + [vB & w for w in xs_kept]:
                    w = col
                    while w:
                        p = w.bit_length() - 1
                        if p in base: w ^= base[p]
                        elif p in ex: w ^= ex[p]
                        else: ex[p] = w; break
                z = base_z
                while z:
                    p = z.bit_length() - 1
                    if p in base: z ^= base[p]
                    elif p in ex: z ^= ex[p]
                    else: break
                if z == 0:
                    res = quad_solve_min_rank(ones, xs_kept + [vA, vB], yt, 8)
                    if res is not None:
                        rk, bs, dd, pp = res
                        cost = 2.5 + rk
                        if best is None or cost < best["cost"]:
                            c0, lin, prods = factor_quadratic(bs, dd, pp)
                            best = dict(
                                cost=cost, rk=rk, chained=True, kept=list(kept_names), kill=kill_name, out=out_name,
                                A=dict(ma=fA[1], mb=fA[2], e3=fA[3]),
                                B=dict(ma=ma, mb=mb, e3=e3B),
                                const=c0, lin=lin, prods=prods
                            )
                            print(f"  *** [{name}] CHAINED HIT!! rk={rk} => {cost:.1f} T ({time.time()-t1:.2f}s) ***", flush=True)
                            if rk <= 2: return best
    return best

s_q17_w22 = search_inplace_translation("q17->w22", ["q21","q20","q19","q18","q16","w21"], "q17", "w22", budget_s=10.0, seed=1)
s_q18_w23 = search_inplace_translation("q18->w23", ["q21","q20","q19","q16","w21","w22"], "q18", "w23", budget_s=10.0, seed=2)

out = dict(q17_to_w22=s_q17_w22, q18_to_w23=s_q18_w23)
(OUT / "recode_q35.json").write_text(json.dumps(out, indent=2) + "\n")
print("\nSaved recode_q35.json!", {k: None if v is None else (v["cost"], v.get("chained", False)) for k, v in out.items()}, flush=True)
