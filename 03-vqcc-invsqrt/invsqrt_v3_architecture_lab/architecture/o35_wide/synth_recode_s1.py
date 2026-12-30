#!/usr/bin/env python3
"""10-second exact 3-gate 2-clean-wire in-place shear synthesizer for Q35 END/recode:
  1. q17 -> w22: a = m0(K, q17), b = e0*a ^ e1*q17 ^ m1(K, q17, a), a' = a ^ m2(K, b) -> w22 = Q(K, b, a')
  2. q18 -> w23: a = m0(K_no_w22, q18), b = e0*a ^ e1*q18 ^ m1(K_no_w22, q18, a), a' = a ^ m2(K, b) -> w23 = Q(K, b, a')
Also checks reverse constraint for q18->w23: (m0, m1) use NO w22, OR (m0, m1) use NO (q19,q20,q21)!"""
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

h_cor = folded.correction()
xs_s = np.r_[np.arange(1, 20000, dtype=np.int64),
             np.linspace(20000, 3133452, 60000, dtype=np.int64),
             np.random.default_rng(7).integers(1, 3133453, 60000, dtype=np.int64)]
k_r, q_in, P, _, _ = E.adjust_pre_div2(xs_s)
u = 2 * P + h_cor[(P >> 7) + 2048]
y, _ = idle.adjusted(q_in, u, k_r)
v = q_in - 128
arr = np.unique(((v >> 1) & 63) | (((y >> 20) & 31) << 6))
assert len(arr) == 95
T = {
    "q16": (arr >> 0) & 1, "q17": (arr >> 1) & 1, "q18": (arr >> 2) & 1,
    "q19": (arr >> 3) & 1, "q20": (arr >> 4) & 1, "q21": (arr >> 5) & 1,
    "w21": (arr >> 6) & 1, "w22": (arr >> 7) & 1, "w23": (arr >> 8) & 1,
}

def synth_3gate_inplace(name, kept_names, kill_name, out_name, forbid_in_m01=(), budget_s=10.0, seed=1):
    t0 = time.time()
    rng = random.Random(seed)
    all_names = list(kept_names) + [kill_name]
    n = len(all_names)  # 7: 0..5 = kept, 6 = kill
    forbid_idx = {all_names.index(nm) for nm in forbid_in_m01}
    allow_m0 = [j for j in range(n) if j not in forbid_idx]
    allow_m1 = allow_m0 + [n]  # + a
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

    by_k = {}
    for idx, p in enumerate(pts):
        by_k.setdefault(int(p) & ((1 << (n - 1)) - 1), []).append(idx)
    flip_pairs = [(idxs[0], idxs[1]) for idxs in by_k.values() if len(idxs) == 2 and yv[idxs[0]] != yv[idxs[1]]]

    # Check if (a, b) using ONLY allow_m0 variables can even separate all flip_pairs!
    def rand_mask(allowed_vars):
        while True:
            m = rng.randrange(2)
            for v_i in allowed_vars:
                if rng.randrange(2): m |= (1 << (v_i + 1))
            if (m >> 1) != 0: return m

    def rand_pair(allowed_vars):
        while True:
            ma = rand_mask(allowed_vars); mb = rand_mask(allowed_vars)
            if (ma & ~1) != (mb & ~1): return ma, mb

    # Build slices on kept vars for scoring (a, b)
    slices = []
    for i in range(n - 1):
        for bit in (0, 1):
            sm = sum((1 << r) for r, p in enumerate(pts) if ((int(p) >> i) & 1) == bit)
            if sm.bit_count() >= 6: slices.append(sm)
    for i in range(n - 1):
        for j in range(i + 1, n - 1):
            for bi in (0, 1):
                for bj in (0, 1):
                    sm = sum((1 << r) for r, p in enumerate(pts) if (((int(p)>>i)&1)==bi) and (((int(p)>>j)&1)==bj))
                    if sm.bit_count() >= 6: slices.append(sm)

    def in_q(ws, mask):
        basis = {}
        def ins(w):
            w &= mask
            while w:
                p = w.bit_length() - 1
                if p not in basis: basis[p] = w; return
                w ^= basis[p]
        ins(ones)
        for w in ws: ins(w)
        for i in range(len(ws)):
            wi = ws[i] & mask
            if not wi: continue
            for j in range(i + 1, len(ws)): ins(wi & ws[j])
        z = yt & mask
        while z:
            p = z.bit_length() - 1
            if p not in basis: return False
            z ^= basis[p]
        return True
    def sc(ws): return sum(sm.bit_count() for sm in slices if in_q(ws, sm))

    # First collect valid (a, b) that separate ALL flip_pairs!
    # Wait: if a separates half and b separates the rest, random (a, b) separates all 14-19 flip_pairs with prob (3/4)^19 ~ 0.004!
    # Even better: pick a with high flip_pair coverage first, then pick b covering the remaining flip_pairs!
    a_pool = []
    for _ in range(400):
        ma, mb = rand_pair(allow_m0)
        e0_k = rng.randrange(2)  # optional linear xk in a? No, keep a = P0(x) pure! Wait: a = P0(x) ^ e_ak*xk is ALSO 0-T CZ!
        a = (eval_aff(ones, xs, ma) & eval_aff(ones, xs, mb)) ^ (xk if e0_k else 0)
        if not a or a == ones: continue
        cov = sum(1 for i0, i1 in flip_pairs if ((a >> i0) & 1) != ((a >> i1) & 1))
        if cov >= len(flip_pairs) // 2:
            a_pool.append((cov, sc(xs_kept + [a]), a, (ma, mb, e0_k)))
    a_pool.sort(key=lambda z: (-z[0], -z[1]))
    print(f"\n[{name}] forbid={forbid_in_m01}: flip_pairs={len(flip_pairs)}, top a cov={[z[0] for z in a_pool[:8]]}", flush=True)

    ab_pool = []
    for _, _, a, g0 in a_pool[:35]:
        xsa = xs + [a]
        rem_fp = [(i0, i1) for i0, i1 in flip_pairs if ((a >> i0) & 1) == ((a >> i1) & 1)]
        for _ in range(250):
            ma1, mb1 = rand_pair(allow_m1)
            e_ba = rng.randrange(2)
            e_bk = rng.randrange(2)
            b = (eval_aff(ones, xsa, ma1) & eval_aff(ones, xsa, mb1)) ^ (a if e_ba else 0) ^ (xk if e_bk else 0)
            if not b or b == ones or b == a: continue
            if any(((b >> i0) & 1) == ((b >> i1) & 1) for i0, i1 in rem_fp): continue
            # Check that a and b together separate ALL flip_pairs (guaranteed!)
            score = sc(xs_kept + [b]) * 2 + sc(xs_kept + [a, b])
            ab_pool.append((score, a, b, g0, (ma1, mb1, e_ba, e_bk)))
            if len(ab_pool) >= 400: break
        if len(ab_pool) >= 400: break
    ab_pool.sort(key=lambda z: -z[0])
    print(f"  Found {len(ab_pool)} flip-separating (a, b) pairs (top score={ab_pool[0][0] if ab_pool else -1}) in {time.time()-t0:.2f}s", flush=True)

    best = None
    m2_vars = list(range(n - 1)) + [n - 1]  # xs_kept (0..5) + [b] (index 6 in xsb!)
    for _, a, b, g0, g1 in ab_pool[:40]:
        if time.time() - t0 > budget_s and best is not None: break
        if time.time() - t0 > budget_s * 1.4: break
        xsb = xs_kept + [b]
        # Pre-reduce quad(xsb)
        base = {}
        def ins_b(w):
            while w:
                p = w.bit_length() - 1
                if p not in base: base[p] = w; return
                w ^= base[p]
        ins_b(ones)
        for w in xsb: ins_b(w)
        for i in range(len(xsb)):
            for j in range(i + 1, len(xsb)): ins_b(xsb[i] & xsb[j])
        base_z = yt
        for p in sorted(base.keys(), reverse=True):
            if (base_z >> p) & 1: base_z ^= base[p]
        # First check if a itself (no m2!) works!
        for tr in range(1500):
            if tr == 0:
                g2 = None; ap = a
            else:
                ma2, mb2 = rand_pair(m2_vars)
                g2 = (ma2, mb2)
                ap = a ^ (eval_aff(ones, xsb, ma2) & eval_aff(ones, xsb, mb2))
            ex = {}
            for col in [ap] + [ap & w for w in xsb]:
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
                res = quad_solve_min_rank(ones, xsb + [ap], yt, 8)
                if res is not None:
                    rk, bs, dd, pp = res
                    # Cost: m0(1) + m1(1) + m2(0 or 1) + rk + HMR(b)(0.5 if m1 uses a else 0.0)!
                    m1_uses_a = bool(((g1[0] >> (n + 1)) & 1) or ((g1[1] >> (n + 1)) & 1))
                    cost = 2.0 + (0.0 if g2 is None else 1.0) + (0.5 if m1_uses_a else 0.0) + rk
                    if best is None or cost < best["cost"]:
                        c0, lin, prods = factor_quadratic(bs, dd, pp)
                        best = dict(
                            cost=cost, rk=rk, m1_uses_a=m1_uses_a,
                            kept=list(kept_names), kill=kill_name, out=out_name,
                            forbid=list(forbid_in_m01),
                            g0=list(g0), g1=list(g1), g2=list(g2) if g2 else None,
                            const=c0, lin=lin, prods=prods
                        )
                        print(f"  *** [{name}] HIT!! rk={rk}, m2={g2 is not None}, chain={m1_uses_a} => {cost:.1f} T ({time.time()-t0:.2f}s) ***", flush=True)
                        if cost <= 5.5: return best
    return best

s1 = synth_3gate_inplace("q17->w22", ["q21","q20","q19","q18","q16","w21"], "q17", "w22", forbid_in_m01=(), budget_s=10.0, seed=11)
s2 = synth_3gate_inplace("q18->w23(no_w22)", ["q21","q20","q19","q16","w21","w22"], "q18", "w23", forbid_in_m01=("w22",), budget_s=10.0, seed=22)
if s2 is None:
    s2 = synth_3gate_inplace("q18->w23(any)", ["q21","q20","q19","q16","w21","w22"], "q18", "w23", forbid_in_m01=(), budget_s=10.0, seed=33)

out = dict(q17_to_w22=s1, q18_to_w23=s2)
(OUT / "recode_q35.json").write_text(json.dumps(out, indent=2) + "\n")
print("\nDone! Summary:", {k: None if v is None else v["cost"] for k, v in out.items()}, flush=True)
