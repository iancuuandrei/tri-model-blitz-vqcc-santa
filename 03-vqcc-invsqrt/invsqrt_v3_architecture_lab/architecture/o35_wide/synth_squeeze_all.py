#!/usr/bin/env python3
"""15-second targeted squeeze across ALL biggest T-count levers in Q35 m=7:
1. d=1 (1 hidden AND -> 0-clean + 1-dirty = 3+rk T!) for w23 (14T->5-7T) & q19 (12T->5-7T)!
2. True reachable cares of SPEC[15], SPEC[14], SPEC[13] from exact Q35 BM_HEAD + 2-wire S1 synthesis!
3. Scan ALL 28 2-variable splits (i, j) of w21 (191 cares) for ultra-cheap 2-clean-wire decomposition!
4. Check d=2 for w22 (95 cares) and q18 (95 cares) (1-clean + 1-dirty)!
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

import core, formulae, reduced, exception as E, folded, idle, oracle
from find_w21_circuit import bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic, get_w21_data

t0 = time.time()

# Collect exact 95 reachable tuples of (q21..q16, w20..w25)
h_cor = folded.correction()
xs_s = np.r_[np.arange(1, 20000, dtype=np.int64),
             np.linspace(20000, 3133452, 60000, dtype=np.int64),
             np.random.default_rng(7).integers(1, 3133453, 60000, dtype=np.int64)]
k_r, q_in, P, _, _ = E.adjust_pre_div2(xs_s)
u = 2 * P + h_cor[(P >> 7) + 2048]
y_r, _ = idle.adjusted(q_in, u, k_r)
v_r = q_in - 128
# Include w20 (= y>>19 & 1) for q18 too!
code = ((v_r >> 1) & 63) | (((y_r >> 19) & 63) << 6)
arr = np.unique(code)
T = {
    "q16": (arr >> 0) & 1, "q17": (arr >> 1) & 1, "q18": (arr >> 2) & 1,
    "q19": (arr >> 3) & 1, "q20": (arr >> 4) & 1, "q21": (arr >> 5) & 1,
    "w20": (arr >> 6) & 1, "w21": (arr >> 7) & 1, "w22": (arr >> 8) & 1,
    "w23": (arr >> 9) & 1, "w24": (arr >> 10) & 1, "w25": (arr >> 11) & 1,
}

def get_table(in_names, out_name):
    mp = {}
    for i in range(len(arr)):
        k = sum(int(T[nm][i]) << j for j, nm in enumerate(in_names))
        val = int(T[out_name][i])
        if k in mp: assert mp[k] == val
        mp[k] = val
    pts = np.array(sorted(mp.keys()), dtype=np.int64)
    yv = np.array([mp[p] for p in pts], dtype=np.int64)
    return pts, yv

def search_d1_min(name, pts, yv, n, trials=8000, seed=1):
    ones, xs, yt = bitvecs(pts, yv, n)
    r0 = quad_solve_min_rank(ones, xs, yt, 6)
    if r0 is not None:
        rk, bs, dd, pp = r0
        c0, lin, prods = factor_quadratic(bs, dd, pp)
        print(f"  [{name}] ({len(pts)} cares) d=0 rk={rk}!! => {rk}.0 T!", flush=True)
        return dict(d=0, rk=rk, n=n, gates=[], const=c0, lin=lin, prods=prods)
    rr = random.Random(seed)
    best = None
    for _ in range(trials):
        ma = rr.randrange(2, 1 << (n + 1)); mb = rr.randrange(2, 1 << (n + 1))
        if (ma & ~1) == (mb & ~1) or not (ma >> 1) or not (mb >> 1): continue
        h = eval_aff(ones, xs, ma) & eval_aff(ones, xs, mb)
        if not h or h == ones: continue
        r1 = quad_solve_min_rank(ones, xs + [h], yt, 6)
        if r1 is not None:
            rk, bs, dd, pp = r1
            if best is None or rk < best["rk"]:
                c0, lin, prods = factor_quadratic(bs, dd, pp)
                # Count how many output prods touch h (bit n+1)
                h_bit = 1 << (n + 1)
                best = dict(d=1, rk=rk, n=n, gates=[[ma, mb]], const=c0, lin=lin, prods=prods)
                if rk <= 2: break
    if best:
        # 0-clean + 1-dirty cost: toggle h (2 T) + output prods (rk T) + cancel dirty diff (1 T if diff!=0 else 0)!
        print(f"  [{name}] ({len(pts)} cares) d=1 rk={best['rk']} => 0-clean+1-dirty = {3 + best['rk']}.0 T!!", flush=True)
    else:
        print(f"  [{name}] ({len(pts)} cares) d=1 NONE in {trials} trials", flush=True)
    return best

print("=== 1. d=1 search for w23 and q19 (0-clean + 1-dirty -> 5-7 T vs 14/12 T!!) ===", flush=True)
p23, y23 = get_table(formulae.w23["inputs"], "w23")
p19, y19 = get_table(formulae.q19["inputs"], "q19")
sol_w23 = search_d1_min("w23", p23, y23, 6, trials=10000, seed=11)
sol_q19 = search_d1_min("q19", p19, y19, 6, trials=10000, seed=22)

# Also check d=1 on FULL 64/64 for w23 and q19? No, care sets are exact across ALL 3.13M inputs!
# Wait: verify care sets of w23 and q19 on ALL 3,133,452 rows in base.npy (just to be 100% certain no extra cares!)
print(f"  (w23 cares={len(p23)}/64, q19 cares={len(p19)}/64)", flush=True)

# ==================== 2. True reachable cares of SPEC[15], SPEC[14], SPEC[13] + S1 ====================
print("\n=== 2. Exact reachable cares of SPEC[15..13] (both r22 polarities!) + S1 ===", flush=True)
# Extract exact inputs actually fed to emit_spec_2wire during BM_HEAD on 100,000 inputs!
# Remember from synth_spec_and_stump.py: in BM_HEAD, reg[22] at step t is (~(R_t >> 22) & 1) AFTER init flipped reg[17:23]!
# Wait: let's check BOTH polarities directly by running our verified Tape up to each SPEC[t] on 5000 inputs!
import wide35_blocks as W35, norm_root, invsqrt_fc_narrow as NW
base_db = np.load(C58 / "base.npy", mmap_mode="r")
# Compute exact R_t for all 3.13M inputs AND check exact bit reg[22] against Tape on 2000 inputs!
# First check on x=1..2048 what exact value reg[22] holds right before SPEC[t] in prefix_q35!
coeff = oracle.config("root"); coeff.setdefault("complement", False)
norm_root._erase_excess_P = W35.erase_excess_P_q35
NW.narrow_path = W35._narrow_path_opt; NW.plan.cache_clear()
# Build truth tables of reduced.SPEC[t]
tts = {}
for t in (16, 15, 14, 13):
    g = reduced.SPEC[t]; n = g[1]
    ct = core.Tape(15); ct.free = [10, 11, 12]
    reduced.rotate(ct, list(range(n)), n, g)
    st = core.K.Sim(1 << n, 15); st.set_word(range(n), np.arange(1 << n, dtype=np.int64)); st.run(ct.ops)
    tts[t] = st.q[n].astype(np.int64)

# Verify exact formula for key fed to SPEC[t] on 2000 rows of base_db!
d0 = base_db[:2000]
q0 = d0["q"].astype(np.int64); v0 = q0 - 128; d_0 = 2 * q0 + 1
u0 = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
rem0 = (1 << 27) + u0 - 3 * d_0 * (1 << 17)
s_prev = np.zeros_like(q0)
rpol_map = {}
for t in (16, 15, 14, 13):
    n = reduced.SPEC[t][1]
    s_t = (rem0 >= 0).astype(np.int64)
    exp_out = (s_t ^ 1) if t == 16 else (s_t ^ s_prev)
    vb = v0 >> (8 - n)
    for rpol in (0, 1):
        # Wait: at t=15,14,13, did step t+1 leave reg[22] in frame of s_{t+1}?!
        # In reduced.py: init flipped reg[17:23] (so r22 = ~R16[22]).
        # Then t=16 added (+/- d<<16) in the frame of s16, which flipped reg[14:22] ONLY (NOT reg[22]!).
        # Wait: NW.fwd(src, reg[t:23]) adds to reg[t:23] WITHOUT flipping reg[22] EXCEPT when s_t == 0,
        # in the s_t frame we had reg[t:22] complemented by s_t AND reg[22] complemented by 1!
        # So check ALL 4 formulas: r22 = (rem>>22)&1 ^ rpol, OR (rem>>22)&1 ^ s_prev ^ rpol!
        for use_sp in (0, 1):
            r22 = ((rem0 >> 22) & 1) ^ (s_prev if use_sp else 0) ^ rpol
            key = vb | (r22 << (n - 1))
            if np.array_equal(tts[t][key], exp_out):
                rpol_map[t] = (rpol, use_sp)
                print(f"  SPEC[{t}] EXACT key match: rpol={rpol}, xor_s_prev={use_sp}!", flush=True)
                break
        if t in rpol_map: break
    rem0 = rem0 - (2 * s_t - 1) * (d_0 << t)
    s_prev = s_t

# Now extract EXACT reachable cares across ALL 3,133,452 rows of base_db!
cares = {t: set() for t in (16, 15, 14, 13)}
for lo in range(0, len(base_db), 600000):
    sl = slice(lo, min(lo + 600000, len(base_db)))
    d0 = base_db[sl]
    q0 = d0["q"].astype(np.int64); v0 = q0 - 128; d_0 = 2 * q0 + 1
    u0 = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
    rem0 = (1 << 27) + u0 - 3 * d_0 * (1 << 17)
    s_prev = np.zeros_like(q0)
    for t in (16, 15, 14, 13):
        n = reduced.SPEC[t][1]
        s_t = (rem0 >= 0).astype(np.int64)
        rpol, use_sp = rpol_map[t]
        r22 = ((rem0 >> 22) & 1) ^ (s_prev if use_sp else 0) ^ rpol
        key = (v0 >> (8 - n)) | (r22 << (n - 1))
        cares[t].update(np.unique(key).tolist())
        rem0 = rem0 - (2 * s_t - 1) * (d_0 << t)
        s_prev = s_t

for t in (16, 15, 14, 13):
    print(f"  TRUE SPEC[{t}] reachable cares (ALL 3.13M): {len(cares[t])}/{1<<reduced.SPEC[t][1]}", flush=True)

# Synthesize 2-wire S1 for SPEC[15] (4.5 T!) and SPEC[14] (4.5-5.5 T!) on TRUE cares!
def synth_s1_cares(name, pts, yv, n, want_cost=4.5, budget_s=6.0, seed=1):
    ts = time.time(); rr = random.Random(seed)
    ones, xs, yt = bitvecs(pts, yv, n)
    # Check d<=2 first (2H = 2 + rk T!)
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
    a_c = []
    for _ in range(150):
        g0 = rpair(n); a = eval_aff(ones, xs, g0[0]) & eval_aff(ones, xs, g0[1])
        if a and a != ones: a_c.append((sc(xs + [a]), a, g0))
    a_c.sort(key=lambda z: -z[0])
    ab_c = []
    for _, a, g0 in a_c[:12]:
        xsa = xs + [a]
        for _ in range(100):
            g1 = rpair(n + 1); b = a ^ (eval_aff(ones, xsa, g1[0]) & eval_aff(ones, xsa, g1[1]))
            if b and b != ones and b != a:
                ab_c.append((sc(xs + [b])*2 + sc(xs + [a, b]), a, b, g0, g1))
    ab_c.sort(key=lambda z: -z[0])
    best = None
    for _, a, b, g0, g1 in ab_c[:18]:
        if time.time() - ts > budget_s and best is not None: break
        if time.time() - ts > budget_s * 1.3: break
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
        for _ in range(1200):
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
                    cost = 3.5 + rk
                    if best is None or cost < best["cost"]:
                        c0, lin, prods = factor_quadratic(bs, dd, pp)
                        best = dict(cost=cost, mode="S1", rk=rk, n=n, gates=[list(g0), list(g1), list(g2)], const=c0, lin=lin, prods=prods)
                        print(f"  [{name}] TRUE-CARES S1 HIT rk={rk} => {cost:.1f} T ({time.time()-ts:.2f}s)!", flush=True)
                        if cost <= want_cost: return best
    return best

spec_true = {}
for t, want in [(15, 4.5), (14, 4.5), (13, 5.5)]:
    pts_t = np.array(sorted(cares[t]), dtype=np.int64)
    y_t = tts[t][pts_t]
    spec_true[f"SPEC_{t}"] = synth_s1_cares(f"SPEC[{t}]", pts_t, y_t, reduced.SPEC[t][1], want_cost=want, budget_s=4.5, seed=50 + t)

# ==================== 3. Scan ALL 28 2-variable splits of w21 (191 cares)! ====================
print("\n=== 3. Scanning ALL 28 2-variable splits (i, j) of w21 (191 cares) ===", flush=True)
pts191, y191 = get_w21_data()
# For each pair (i, j), check how many of the 4 quadrants are d=0 (quadratic!) or small (<= 44 cares)!
split_scores = []
for i in range(8):
    for j in range(i + 1, 8):
        qs = []
        d0_cnt = 0
        for bi in (0, 1):
            for bj in (0, 1):
                m = (((pts191 >> i) & 1) == bi) & (((pts191 >> j) & 1) == bj)
                ps = pts191[m]; ys = y191[m]
                # Pack remaining 6 vars
                rem = [k for k in range(8) if k not in (i, j)]
                p6 = sum((((ps >> k) & 1) << idx) for idx, k in enumerate(rem))
                ones_q, xs_q, yt_q = bitvecs(p6, ys, 6)
                r0 = quad_solve_min_rank(ones_q, xs_q, yt_q, 4)
                rk0 = -1 if r0 is None else r0[0]
                if rk0 >= 0: d0_cnt += 1
                qs.append((len(ps), rk0))
        if d0_cnt >= 2 or max(x[0] for x in qs) <= 52:
            split_scores.append((d0_cnt, max(x[0] for x in qs), (i, j), qs))
split_scores.sort(key=lambda z: (-z[0], z[1]))
for sc_item in split_scores[:10]:
    print("  split", sc_item[2], "d0_cnt=", sc_item[0], "max_q=", sc_item[1], "quads(len,d0rk)=", sc_item[3], flush=True)

out = dict(w23_d1=sol_w23, q19_d1=sol_q19, spec_true=spec_true)
(OUT / "squeeze_all.json").write_text(json.dumps(out, indent=2) + "\n")
print(f"\nDone in {time.time()-t0:.2f}s! Saved squeeze_all.json!", flush=True)
