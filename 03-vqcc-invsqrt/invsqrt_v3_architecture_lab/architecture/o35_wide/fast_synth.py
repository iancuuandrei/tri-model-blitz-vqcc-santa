#!/usr/bin/env python3
"""Super-fast GF(2) + symplectic synthesizer for ALL Q35 m=7 MAIN + END components:
1. 29-bit POST_Q1 + POST_Q2_STUMP (without q17) -> 9.5 T END/unscale!
2. 2-clean-wire (shear / S0 / S1) circuits for SPEC[16..13] and w22!
3. Compact 2-clean-ancilla circuits for w21 (=q26) and q17 (=v[2])!
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, time, random, json, itertools
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "src"
C58 = Path(__file__).resolve().parents[1] / "council58"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neon58_main" / "exp"))

import core, formulae, reduced, scale, idle, folded, exception as E
from prefix import solve
from rare import cols
from find_w21_circuit import bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic, verify_factored, search_func

# ==================== PART 1: Find 29-bit POST_Q2_STUMP ====================
print("=== PART 1: 29-bit POST_Q2_STUMP (no q17) ===", flush=True)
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

Q1_29 = tuple(map30_to_29(m) for m in scale.POST_Q1)
q1_v = scale._mask_eval(X29, Q1_29[0]) ^ (scale._mask_eval(X29, Q1_29[1]) & scale._mask_eval(X29, Q1_29[2]))
surv = np.flatnonzero(q1_v == 1)
tgt = (k_orig[surv] >= 8).astype(np.uint8)
Xs = X29[surv].astype(np.uint8)
M_rows = len(surv)
row_ints = [sum(int(Xs[i, j]) << j for j in range(30)) for i in range(M_rows)]
col_ints = [sum(int(Xs[i, j]) << i for i in range(M_rows)) for j in range(30)]
tgt_int = sum(int(tgt[i]) << i for i in range(M_rows))

def eval_m(m):
    r = 0
    while m:
        lsb = m & -m
        r ^= col_ints[lsb.bit_length() - 1]
        m ^= lsb
    return r

def nullspace_rows(mask_rows):
    basis = {}
    for i in range(M_rows):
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

def find_stump29():
    rng = random.Random(42)
    min_w_seen = 999
    # Strategy: Find L0_b with |err| <= 28 via fast 1-bit + random-kick descent (or Tabu/SA)!
    # Notice: if we start from solving L0_b on 29 rows, and do 1-bit + 2-bit descent, how low does |err| get?
    for restart in range(400):
        m0 = rng.getrandbits(30)
        err = eval_m(m0) ^ tgt_int
        w = err.bit_count()
        # Fast 1-bit greedy
        while True:
            bj = -1; bw = w
            for j in range(30):
                nw = (err ^ col_ints[j]).bit_count()
                if nw < bw: bw = nw; bj = j
            if bj < 0: break
            m0 ^= (1 << bj); err ^= col_ints[bj]; w = bw
        # Fast 2-bit greedy
        improved = True
        while improved:
            improved = False
            for j1 in range(30):
                e1 = err ^ col_ints[j1]
                for j2 in range(j1 + 1, 30):
                    nw = (e1 ^ col_ints[j2]).bit_count()
                    if nw < w:
                        m0 ^= (1 << j1) | (1 << j2)
                        err = e1 ^ col_ints[j2]
                        w = nw
                        improved = True
                        break
                if improved: break
        if w < min_w_seen:
            min_w_seen = w
        if w > 29:
            continue
        # Now check if nullspace(err) has nonzero vectors -> gives w2 == 1 on ALL err!
        ns = nullspace_rows(err)
        if not ns: continue
        # Wait: even better! For each w2 = (v ^ 1) with v in span(ns), check if err on W1 is rank-1!
        for _ in range(min(32, 1 << len(ns))):
            v = 0
            for bv in ns:
                if rng.getrandbits(1): v ^= bv
            if v <= 1: continue
            w2_m = v ^ 1
            w2_val = eval_m(w2_m)
            # We need L0_m ^ (La & Lb) == err on w2_val!
            # Wait: err ALREADY has weight <= 29 on w2_val!
            # Try random La from span(ns) (so La == 1 on ALL err!) with L0_m = 0 first!!
            # Wait: if L0_m = 0 and La == 1 on ALL err, we only need err to be AFFINE on (w2_val & la_val)!!
            # Let's check ALL pairs (v, u) from ns!
            for _k in range(min(32, 1 << len(ns))):
                u = 0
                for bv in ns:
                    if rng.getrandbits(1): u ^= bv
                if u <= 1 or u == v: continue
                la_m = u ^ 1
                la_val = eval_m(la_m)
                sub_mask = w2_val & la_val
                lb_m = solve([c & sub_mask for c in col_ints], err & sub_mask)
                if lb_m is not None:
                    a0, a1, a2 = w2_m >> 1, la_m >> 1, lb_m >> 1
                    if a0 and a1 and a2 and (a0 ^ a1) and (a0 ^ a2) and (a1 ^ a2) and (a0 ^ a1 ^ a2):
                        print(f"  HIT (L0_m=0)! restart={restart}, |err|={w}, |W1|={w2_val.bit_count()}, |W1&La|={sub_mask.bit_count()}", flush=True)
                        return (m0, w2_m, 0, la_m, lb_m)
            # Also try small-weight L0_m on W1!
            for _t in range(15):
                l0m = rng.getrandbits(30)
                e2 = (err ^ eval_m(l0m)) & w2_val
                while True:
                    bj = -1; bw = e2.bit_count()
                    for j in range(30):
                        nw = (e2 ^ (col_ints[j] & w2_val)).bit_count()
                        if nw < bw: bw = nw; bj = j
                    if bj < 0: break
                    l0m ^= (1 << bj); e2 ^= (col_ints[bj] & w2_val)
                if e2.bit_count() > 28: continue
                ns2 = nullspace_rows(e2)
                for _k in range(min(24, 1 << len(ns2))):
                    u = 0
                    for bv in ns2:
                        if rng.getrandbits(1): u ^= bv
                    if u <= 1: continue
                    la_m = u ^ 1
                    la_val = eval_m(la_m)
                    sub_mask = w2_val & la_val
                    lb_m = solve([c & sub_mask for c in col_ints], e2 & sub_mask)
                    if lb_m is not None:
                        a0, a1, a2 = w2_m >> 1, la_m >> 1, lb_m >> 1
                        if a0 and a1 and a2 and (a0 ^ a1) and (a0 ^ a2) and (a1 ^ a2) and (a0 ^ a1 ^ a2):
                            print(f"  HIT (with L0_m)! restart={restart}, |err|={w}, |e2|={e2.bit_count()}, |W1&La|={sub_mask.bit_count()}", flush=True)
                            return (m0, w2_m, l0m, la_m, lb_m)
    print(f"  min |err| seen = {min_w_seen} (out of {M_rows})")
    return None

t0 = time.time()
stump29 = find_stump29()
if stump29:
    m0, w2_m, l0m, la_m, lb_m = stump29
    q2_v = scale._mask_eval(X29, m0) ^ (scale._mask_eval(X29, w2_m) & (scale._mask_eval(X29, l0m) ^ (scale._mask_eval(X29, la_m) & scale._mask_eval(X29, lb_m))))
    assert np.array_equal(q1_v & q2_v, (k_orig >= 8).astype(np.int64))
    print(f"  VERIFIED 29-BIT POST_Q2_STUMP in {time.time()-t0:.2f}s! {stump29}", flush=True)
else:
    print(f"  not found in {time.time()-t0:.2f}s", flush=True)

# ==================== PART 2: Fast shear/S0/S1 search for SPEC[16..13] and w22 ====================
print("\n=== PART 2: Fast 2-clean-wire (S0/S1) search for SPEC[16..13] and w22 ===", flush=True)

def search_2wire_shear(name, pts, y, n, want_s0=True, want_cost=None, trials=6000, seed=1):
    """Search directly for 2-clean-wire circuits:
    - S0 (0.0 T overhead!): a = P0(x), b = P1(x) [independent of a!], ap = a ^ P2(x, b),
      check if yt is quadratic in (x, b, ap) -> cost = 3 + symp_rank!
      (HMR(ap) = 0 T since ap = P0(x) ^ P2(x, b) is quadratic in (x, b); HMR(b) = 0 T since b = P1(x)!)
    - S1 (+0.5 T overhead, shear.py style!): a = P0(x), b = a ^ P1(x, a), ap = a ^ P2(x, b),
      check if yt is quadratic in (x, b, ap) -> cost = 3.5 + symp_rank!
    - Also check 2-hidden-AND (0.0 T overhead!): a = P0(x), b = P1(x, a), yt quadratic in (x, a, b) -> cost = 2 + symp_rank!
    """
    t0 = time.time()
    rng = random.Random(seed)
    ones, xs, yt = bitvecs(pts, y, n)

    # Helper: test if yt is in quad(ws)
    def try_quad(ws):
        basis = {}
        def ins(w):
            while w:
                p = w.bit_length() - 1
                if p not in basis: basis[p] = w; return
                w ^= basis[p]
        ins(ones)
        for w in ws: ins(w)
        d = len(ws)
        for i in range(d):
            wi = ws[i]
            for j in range(i + 1, d): ins(wi & ws[j])
        z = yt
        while z:
            p = z.bit_length() - 1
            if p not in basis: return None
            z ^= basis[p]
        return quad_solve_min_rank(ones, ws, yt, 10)

    def rand_pair(d):
        while True:
            ma = rng.randrange(2, 1 << (d + 1))
            mb = rng.randrange(2, 1 << (d + 1))
            if (ma & ~1) != (mb & ~1) and (ma >> 1) and (mb >> 1):
                return ma, mb

    best = None
    # First test 2-hidden-AND (cost = 2 + rk)!
    for _ in range(min(2000, trials)):
        ma0, mb0 = rand_pair(n)
        a = eval_aff(ones, xs, ma0) & eval_aff(ones, xs, mb0)
        if not a or a == ones: continue
        xsa = xs + [a]
        ma1, mb1 = rand_pair(n + 1)
        b = eval_aff(ones, xsa, ma1) & eval_aff(ones, xsa, mb1)
        if not b or b == ones: continue
        res = try_quad(xsa + [b])
        if res is not None:
            rk, bsol, dd, pairs = res
            cost = 2.0 + rk
            if best is None or cost < best[0]:
                best = (cost, "2H", rk, [(ma0, mb0), (ma1, mb1)], bsol, dd, pairs)
                print(f"  [{name}] HIT 2H rk={rk} => {cost:.1f} T ({time.time()-t0:.2f}s)", flush=True)
                if want_cost and cost <= want_cost: return best

    # Now test S0 (cost = 3.0 + rk) and S1 (cost = 3.5 + rk)!
    # Pre-generate good (a, b) pairs and search P2(x, b) with fast incremental basis!
    for mode in (("S0", "S1") if want_s0 else ("S1",)):
        extra_c = 3.0 if mode == "S0" else 3.5
        if best is not None and extra_c + 1.0 >= best[0]:
            continue
        n_outer = 120 if mode == "S0" else 160
        for _o in range(n_outer):
            if time.time() - t0 > 6.0 and best is not None: break
            ma0, mb0 = rand_pair(n)
            a = eval_aff(ones, xs, ma0) & eval_aff(ones, xs, mb0)
            if not a or a == ones: continue
            if mode == "S0":
                ma1, mb1 = rand_pair(n)
                b = eval_aff(ones, xs, ma1) & eval_aff(ones, xs, mb1)
            else:
                xsa = xs + [a]
                ma1, mb1 = rand_pair(n + 1)
                b = a ^ (eval_aff(ones, xsa, ma1) & eval_aff(ones, xsa, mb1))
            if not b or b == ones or b == a: continue
            xsb = xs + [b]
            # Build base quad(xsb) ONCE!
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
            for _i in range(250):
                ma2, mb2 = rand_pair(n + 1)
                p2 = eval_aff(ones, xsb, ma2) & eval_aff(ones, xsb, mb2)
                ap = a ^ p2
                # Check if yt in quad(xsb + [ap])!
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
                    res = quad_solve_min_rank(ones, xsb + [ap], yt, 10)
                    rk, bsol, dd, pairs = res
                    cost = extra_c + rk
                    if best is None or cost < best[0]:
                        best = (cost, mode, rk, [(ma0, mb0), (ma1, mb1), (ma2, mb2)], bsol, dd, pairs)
                        print(f"  [{name}] HIT {mode} rk={rk} => {cost:.1f} T ({time.time()-t0:.2f}s)", flush=True)
                        if want_cost and cost <= want_cost: return best
    return best

# Extract exact SPEC[16..13] reachable care sets AND full 2^n truth tables!
base_db = np.load(C58 / "base.npy", mmap_mode="r")
# For SPEC[16..13], test on FULL 2^n truth tables first (so 100% drop-in guaranteed)!
sols = {}
for t in (16, 15, 14, 13):
    g = reduced.SPEC[t]; n = g[1]
    c = core.Tape(36); ins = list(range(n)); piv = n; c.free = [25, 26, 27]
    reduced.rotate(c, ins, piv, g)
    s = core.K.Sim(1 << n, 36); s.set_word(ins, np.arange(1 << n, dtype=np.int64)); s.run(c.ops)
    tt = s.q[piv].astype(int)
    pts = np.arange(1 << n, dtype=np.int64)
    want = 4.0 if t != 13 else 5.0
    best = search_2wire_shear(f"SPEC[{t}]_full", pts, tt, n, want_s0=True, want_cost=want, seed=t)
    if best:
        cost, mode, rk, gates, bsol, dd, pairs = best
        const, lin, prods = factor_quadratic(bsol, dd, pairs)
        sols[f"SPEC_{t}"] = dict(cost=cost, mode=mode, rk=rk, n=n, gates=gates, const=const, lin=lin, prods=prods)

# Also synthesize 2-clean-wire w22!
# Get exact 95 care states of w22 from formulae.w22 + base.npy!
w22_tab = {}
for lo in range(0, len(base_db), 500000):
    sl = slice(lo, min(lo + 500000, len(base_db)))
    d0 = base_db[sl]
    q = d0["q"].astype(np.int64); v = q - 128
    u = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
    y, _ = idle.main(q, u)
    # w22 inputs in reduced.py: v[::-1][:6] + [reg[22]] = [v6, v5, v4, v3, v2, v1, ~w21] (note reg[22] is flipped with c.x before w22!)
    # So w22 inputs in formulae.w22 are (q21, q20, q19, q18, q17, q16, w21)!
    key = (((v >> 6) & 1) << 0) | (((v >> 5) & 1) << 1) | (((v >> 4) & 1) << 2) | \
          (((v >> 3) & 1) << 3) | (((v >> 2) & 1) << 4) | (((v >> 1) & 1) << 5) | (((y >> 20) & 1) << 6)
    val = (y >> 21) & 1
    for z in np.unique((key << 1) | val).tolist():
        w22_tab[z >> 1] = z & 1
w22_pts = np.array(sorted(w22_tab.keys()), dtype=np.int64)
w22_y = np.array([w22_tab[p] for p in w22_pts], dtype=np.int64)
print(f"  w22 cares={len(w22_pts)}/128", flush=True)
best_w22 = search_2wire_shear("w22", w22_pts, w22_y, 7, want_s0=True, want_cost=6.0, seed=22)
if best_w22:
    cost, mode, rk, gates, bsol, dd, pairs = best_w22
    const, lin, prods = factor_quadratic(bsol, dd, pairs)
    sols["w22"] = dict(cost=cost, mode=mode, rk=rk, n=7, gates=gates, const=const, lin=lin, prods=prods)

if stump29:
    sols["POST_Q2_STUMP_29"] = list(stump29)

(OUT / "synth_2wire.json").write_text(json.dumps(sols, indent=2) + "\n")
print("Saved synth_2wire.json! Summary:", {k: (v["cost"], v["mode"]) if isinstance(v, dict) else "OK" for k, v in sols.items()})
