#!/usr/bin/env python3
"""Round 2 targeted optimization synthesis (~25s):
1. SPEC[15] (4.5 T), SPEC[14] (<=5.5 T), SPEC[13] (<=6.5 T) on TRUE rpol=0 reachable cares (S0 & S1!).
2. w23_no17 (81 cares, NO q17) 2-wire S1/S0 circuit -> cuts END/digits w23 from 14.0 T -> ~8.5-9.5 T!
3. Check if any DIV1 / DIV2 row saves T with o35_div1's pay2 game_add_opt!
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, time, random, json
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT / "src"
C58 = OUT.parent / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(OUT.parent / "neon58_main" / "exp"))

import core, reduced, exception as E, folded, idle, formulae
from find_w21_circuit import bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic

t0 = time.time()

def synth_s01_strong(name, pts, yv, n, want_cost=4.5, budget_s=7.0, seed=1):
    """Strong S0 (3.0+rk T) & S1 (3.5+rk T) search with multi-restart beam."""
    ts = time.time(); rr = random.Random(seed)
    ones, xs, yt = bitvecs(pts, yv, n)
    slices = []
    for i in range(n):
        for bit in (0, 1):
            sm = sum((1 << r) for r, p in enumerate(pts) if ((int(p) >> i) & 1) == bit)
            if sm.bit_count() >= 5: slices.append(sm)
    for i in range(n):
        for j in range(i + 1, n):
            for bi in (0, 1):
                for bj in (0, 1):
                    sm = sum((1 << r) for r, p in enumerate(pts) if (((int(p)>>i)&1)==bi) and (((int(p)>>j)&1)==bj))
                    if sm.bit_count() >= 5: slices.append(sm)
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
    def rpair(d):
        while True:
            ma = rr.randrange(2, 1 << (d + 1)); mb = rr.randrange(2, 1 << (d + 1))
            if (ma & ~1) != (mb & ~1) and (ma >> 1) and (mb >> 1): return ma, mb

    best = None
    # Try multiple restarts with BOTH S0 (b=P1(x), ap=a^P2(x,b)) and S1 (b=a^P1(x,a), ap=a^P2(x,b))
    restart = 0
    while time.time() - ts < budget_s:
        restart += 1
        mode = "S1" if (restart % 3 != 0) else "S0"
        base_c = 3.5 if mode == "S1" else 3.0
        a_c = []
        for _ in range(90):
            g0 = rpair(n); a = eval_aff(ones, xs, g0[0]) & eval_aff(ones, xs, g0[1])
            if a and a != ones: a_c.append((sc(xs + [a]), a, g0))
        a_c.sort(key=lambda z: -z[0])
        ab_c = []
        for _, a, g0 in a_c[:8]:
            xsa = xs + [a]
            for _ in range(70):
                if mode == "S1":
                    g1 = rpair(n + 1); b = a ^ (eval_aff(ones, xsa, g1[0]) & eval_aff(ones, xsa, g1[1]))
                else:
                    g1 = rpair(n); b = eval_aff(ones, xs, g1[0]) & eval_aff(ones, xs, g1[1])
                if b and b != ones and b != a:
                    ab_c.append((sc(xs + [b])*2 + sc(xs + [a, b]), a, b, g0, g1))
        ab_c.sort(key=lambda z: -z[0])
        for _, a, b, g0, g1 in ab_c[:12]:
            if time.time() - ts > budget_s: break
            xsb = xs + [b]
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
            for _ in range(1000):
                g2 = rpair(n + 1); ap = a ^ (eval_aff(ones, xsb, g2[0]) & eval_aff(ones, xsb, g2[1]))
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
                        cost = base_c + rk
                        if best is None or cost < best["cost"]:
                            c0, lin, prods = factor_quadratic(bs, dd, pp)
                            # Check how many output prods touch ap (bit n+2)!
                            ap_bit = 1 << (n + 2)
                            ap_prods = sum(1 for ma, mb in prods if (ma | mb) & ap_bit)
                            best = dict(cost=cost, mode=mode, rk=rk, n=n, ap_prods=ap_prods,
                                        gates=[list(g0), list(g1), list(g2)], const=c0, lin=lin, prods=prods)
                            print(f"  [{name}] HIT {mode} rk={rk} (ap_prods={ap_prods}) => {cost:.1f} T ({time.time()-ts:.2f}s, r={restart})!", flush=True)
                            if cost <= want_cost: return best
    return best

# ==================== 1. SPEC[15], SPEC[14], SPEC[13] on TRUE rpol=0 cares ====================
print("=== 1. Synthesizing SPEC[15], SPEC[14], SPEC[13] on TRUE rpol=0 cares ===", flush=True)
base_db = np.load(C58 / "base.npy", mmap_mode="r")
tts = {}
for t in (15, 14, 13):
    g = reduced.SPEC[t]; n = g[1]
    ct = core.Tape(15); ct.free = [10, 11, 12]
    reduced.rotate(ct, list(range(n)), n, g)
    st = core.K.Sim(1 << n, 15); st.set_word(range(n), np.arange(1 << n, dtype=np.int64)); st.run(ct.ops)
    tts[t] = st.q[n].astype(np.int64)

cares = {t: set() for t in (15, 14, 13)}
for lo in range(0, len(base_db), 600000):
    sl = slice(lo, min(lo + 600000, len(base_db)))
    d0 = base_db[sl]
    q0 = d0["q"].astype(np.int64); v0 = q0 - 128; d_0 = 2 * q0 + 1
    u0 = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
    rem0 = (1 << 27) + u0 - 3 * d_0 * (1 << 17)
    for t in (16, 15, 14, 13):
        s_t = (rem0 >= 0).astype(np.int64)
        if t in cares:
            n = reduced.SPEC[t][1]
            r22 = (rem0 >> 22) & 1
            cares[t].update(np.unique((v0 >> (8 - n)) | (r22 << (n - 1))).tolist())
        rem0 = rem0 - (2 * s_t - 1) * (d_0 << t)

specs_out = {}
for t, want, bud in [(15, 4.5, 6.0), (14, 5.5, 5.0), (13, 6.5, 5.0)]:
    pts_t = np.array(sorted(cares[t]), dtype=np.int64)
    specs_out[f"SPEC_{t}"] = synth_s01_strong(f"SPEC[{t}]", pts_t, tts[t][pts_t], 6, want_cost=want, budget_s=bud, seed=700+t)

# ==================== 2. w23_no17 (81 cares) S0/S1 ====================
print("\n=== 2. Synthesizing w23_no17 (81 cares) S0/S1 ===", flush=True)
h_cor = folded.correction()
xs_s = np.r_[np.arange(1, 20000, dtype=np.int64),
             np.linspace(20000, 3133452, 60000, dtype=np.int64),
             np.random.default_rng(7).integers(1, 3133453, 60000, dtype=np.int64)]
k_r, q_in, P, _, _ = E.adjust_pre_div2(xs_s)
u = 2 * P + h_cor[(P >> 7) + 2048]
y_r, _ = idle.adjusted(q_in, u, k_r)
v_r = q_in - 128
arr = np.unique(((v_r >> 1) & 63) | (((y_r >> 20) & 31) << 6))
T = {
    "q16": (arr >> 0) & 1, "q17": (arr >> 1) & 1, "q18": (arr >> 2) & 1,
    "q19": (arr >> 3) & 1, "q20": (arr >> 4) & 1, "q21": (arr >> 5) & 1,
    "w21": (arr >> 6) & 1, "w22": (arr >> 7) & 1, "w23": (arr >> 8) & 1,
}
in_w23 = ["q21", "q20", "q19", "q18", "q16", "w21", "w22"]
mp23 = {}
for i in range(len(arr)):
    k = sum(int(T[nm][i]) << j for j, nm in enumerate(in_w23))
    mp23[k] = int(T["w23"][i])
pts23 = np.array(sorted(mp23.keys()), dtype=np.int64)
y23 = np.array([mp23[p] for p in pts23], dtype=np.int64)
w23_s1 = synth_s01_strong("w23_no17", pts23, y23, 7, want_cost=5.5, budget_s=8.0, seed=2323)

# ==================== 3. Check pay2 savings across DIV1/DIV2 (L, C) pairs! ====================
print("\n=== 3. Checking pay2 savings on DIV1 & DIV2 (L, C) pairs ===", flush=True)
sys.path.insert(0, str(OUT.parent / "o35_div1"))
import div1_opt
for C in (4, 5, 6):
    for L in range(C + 1, min(13, 2 * C + 4)):
        mv_old, cst_old = core.NW.plan(L, C)
        mv_new = div1_opt._plan_opt(L, C)
        if mv_old is None or mv_new is None: continue
        # Price mv_new with pay2 via small dummy Tape!
        # Wait: NW.game_add ALREADY uses pay2? Check!
        c1 = core.Tape(35); c1.free = list(range(35 - C, 35)); c1.live = 35 - C
        src = list(range(L + 2)); tgt = list(range(L + 2, 2 * (L + 2)))
        core.NW.game_add(c1, src, tgt, None, {}, C)
        c2 = core.Tape(35); c2.free = list(range(35 - C, 35)); c2.live = 35 - C
        div1_opt.game_add_opt(c2, src, tgt, None, {}, C, use_pay2=True)
        e1, e2 = c1.toffolis_exp(), c2.toffolis_exp()
        if abs(e1 - e2) > 1e-6:
            print(f"  L={L:2d}, C={C}: NW.game_add={e1:.3f} T vs game_add_opt(pay2)={e2:.3f} T (delta={e2-e1:+.3f} T)!")

out = dict(specs=specs_out, w23_no17_s1=w23_s1)
(OUT / "opt_round2.json").write_text(json.dumps(out, indent=2) + "\n")
print(f"\nDone in {time.time()-t0:.2f}s! Saved opt_round2.json!", flush=True)
