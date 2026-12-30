#!/usr/bin/env python3
"""1. Solve 29-bit POST_Q2_STUMP (without q17) — guaranteed fast search using Q1_29_orig + fresh Q1_29!
2. Slice-guided 2-clean-wire S0/S1 search for SPEC[15], SPEC[14], SPEC[13] on exact reachable care sets!
3. Verify our exact algebraic 6.5-T 2-clean-wire shear circuit for w22 on all 95 care states!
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

import core, formulae, reduced, scale, idle, folded, exception as E
from prefix import solve
from rare import cols
from find_w21_circuit import bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic, verify_factored

# ==================== 0. Verify algebraic 6.5-T 2-clean-wire shear w22! ====================
print("=== 0. Verify exact 6.5-T 2-clean-wire shear w22 ===", flush=True)
from logic import evaluate

def emit_w22_2wire(c, xs, target):
    """Exact 6.5-T 2-clean-wire shear circuit for formulae.w22(q21,q20,q19,q18,q17,q16,w21) -> target ^= w22!
    Uses ONLY 2 clean wires (a, b). Exact algebraic transform of formulae.w22!"""
    assert len(xs) == 7 and len(c.free) >= 2
    a, b = c.alloc(2)
    def term(arr, A, B, tgt=None, phase=None):
        if phase is None:
            evaluate(c, arr, A, B, lambda u, v: c.ccx(u, v, tgt))
        else:
            evaluate(c, arr, A, B, lambda u, v: c.cz(u, v, phase))
    # q21=0, q20=1, q19=2, q18=3, q17=4, q16=5, w21=6
    m0 = ([0, 1, 2, 4, 5, 6], [3, 5, 6])
    m1 = ([0, 1], [2, 4, 7])                  # on xs + [a]
    m2 = ([0, 3, 7], [5, 6, 7])               # on xs + [b] (where b = m0 ^ m1)
    m3 = ([1, 3], [2, 4])                     # on xs
    m4 = ([1, 3, 4, 5, 7], [2, 7])            # on xs + [b]
    m5 = ([0, 4, 5, 8], [2, 5, 6, 7])         # on xs + [b, a'] (where a' = m0 ^ m2)
    # 1. a = m0 (1 T)
    evaluate(c, xs, *m0, lambda u, v: c.and_compute(u, v, a))
    # 2. b = m1(x, a) (1 T)
    evaluate(c, xs + [a], *m1, lambda u, v: c.and_compute(u, v, b))
    # 3. Accumulate linear term m1 into target BEFORE shifting b <- b ^ a!
    c.cx(b, target)
    c.cx(a, b)                                # b = m0 ^ m1
    # 4. Overwrite a <- m0 ^ m2(x, b) (1 T)
    term(xs + [b], *m2, tgt=a)
    # 5. Accumulate m3, m4, m5 and linear terms into target (3 T)
    term(xs, *m3, tgt=target)
    term(xs + [b], *m4, tgt=target)
    term(xs + [b, a], *m5, tgt=target)
    for j in (0, 1, 4, 5):
        c.cx(xs[j], target)
    # 6. HMR(a') = HMR(m0 ^ m2(x, b)) -> pure Clifford CZ (0 T!)
    p = c.hmr(a)
    term(xs, *m0, phase=p)
    term(xs + [b], *m2, phase=p)
    # 7. HMR(b) = HMR(m0 ^ m1(x, m0)) -> CANDC(m0) (0.5 T!)
    g = c.hmr(b)
    term(xs, *m0, phase=g)
    evaluate(c, xs, *m0, lambda u, v: c.cand_compute(u, v, a, g))
    term(xs + [a], *m1, phase=g)
    evaluate(c, xs, *m0, lambda u, v: c.cand_erase(u, v, a, g))
    c.free_([a, b])

# Test emit_w22_2wire on ALL 128 inputs (exact functional match to formulae.w22!) across 3 seeds!
c_ref = core.Tape(36); c_ref.free = [20, 21, 22]
from program import via, program
via(c_ref, list(range(7)), 7, program("w22"), initial_zero=False)
s_ref = core.K.Sim(128, 36); s_ref.set_word(range(7), np.arange(128, dtype=np.int64)); s_ref.run(c_ref.ops)
ref_w22 = s_ref.q[7].copy()

c_test = core.Tape(10); c_test.free = [8, 9]
emit_w22_2wire(c_test, list(range(7)), 7)
cost_w22 = c_test.toffolis_exp()
for sd in (1, 42, 999):
    st = core.K.Sim(128, 10, seed=sd)
    st.set_word(range(7), np.arange(128, dtype=np.int64))
    st.run(c_test.ops)
    assert np.array_equal(st.q[7], ref_w22), "w22 output mismatch!"
    assert not st.q[8:].any(), "ancilla dirty!"
    assert not st.sign.any(), "phase sign error!"
print(f"  emit_w22_2wire VERIFIED 128/128 (0 bit, 0 ancilla, 0 phase errs) at EXACT {cost_w22:.2f} T on 2 clean wires!", flush=True)

# ==================== 1. Search 29-bit POST_Q2_STUMP (without q17) ====================
print("\n=== 1. Searching 29-bit POST_Q2_STUMP (without q17) ===", flush=True)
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

# Wait: on Q1_29_orig (M=132), L0_bo_29 had |err|=30, ns_dim=1!
# Let's inspect what w2_m = v^1 gives!
q1_v = scale._mask_eval(X29, Q1_29_orig[0]) ^ (scale._mask_eval(X29, Q1_29_orig[1]) & scale._mask_eval(X29, Q1_29_orig[2]))
surv = np.flatnonzero(q1_v == 1)
tgt = (k_orig[surv] >= 8).astype(np.uint8)
Xs = X29[surv].astype(np.uint8)
M = len(surv)
row_ints = [sum(int(Xs[i, j]) << j for j in range(30)) for i in range(M)]
col_ints = [sum(int(Xs[i, j]) << i for i in range(M)) for j in range(30)]
tgt_int = sum(int(tgt[i]) << i for i in range(M))

def evM(m):
    r = 0
    while m:
        lsb = m & -m
        r ^= col_ints[lsb.bit_length() - 1]
        m ^= lsb
    return r

def ns_rows(mask_rows):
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

# Check how POST_Q2_STUMP was originally constructed!
# Notice: on 132 rows with 30 cols, if we pick ANY random affine w2 such that (~w2) has <= 29 rows?
# No, how can we get (~w2) <= 29? No, we WANT (w2) to have <= 60 rows so (w2 & ~La) <= 30 and (w2 & La) <= 30!!
# WAIT A SECOND!! Look at the original POST_Q2_STUMP sizes:
#   w2==0: 58 rows (affine!)
#   w2==1, la==0: 40 rows (affine!)
#   w2==1, la==1: 34 rows (affine!)
# WHY were ALL THREE pieces > 30 rows AND STILL AFFINE?!
# Because on the 58 rows of w2==0, L0_bo had 0 errors; on the 74 rows of w2==1, L0_bo had 30 errors (ONLY 30!)!
# Now check what our w2_m from ns_rows(err_bo) has on M=132!
err_bo = evM(L0_bo_29) ^ tgt_int
vecs = ns_rows(err_bo)
print("  err_bo weight:", err_bo.bit_count(), "ns vecs:", [hex(v) for v in vecs])
# Wait: v = vecs[0] has v . X[i] == 0 on ALL 30 rows of err_bo!
# If v & 1 == 0, then (v ^ 1) has (v^1).X[i] == 1 on ALL 30 rows of err_bo!
# Let's check w2_m = vecs[0] ^ 1:
w2_m = vecs[0] ^ 1
w2_val = evM(w2_m)
print("  w2_val weight:", w2_val.bit_count(), "(~w2 weight:", M - w2_val.bit_count(), ") err&~w2:", (err_bo & ~w2_val).bit_count())

# OH!! CHECK WHY original POST_Q2_STUMP worked on w2_val (74 rows):
# On w2_val (74 rows), original L0_mo_29 had how many errors against err_bo?!
# Let's check!
e2_orig = (err_bo ^ evM(L0_mo_29)) & w2_val
print("  e2_orig = (err_bo ^ L0_mo_29) & w2_val weight:", e2_orig.bit_count())
# WAIT A SECOND!! Check if err_bo & w2_val is ALREADY rank-1 quadratic using class_opt.one_product!!
# In class_opt.one_product, we try random La (WITHOUT restricting s0 <= 35, wait: why did we check s0 <= 35? On 74 rows, random La splits ~37/37!)
# WAIT: on 74 rows, `solve` on 37 rows with 30 cols only succeeds if err is affine on 37 rows — prob 2^-7!
# Wait: 2^-7 is 1 in 128!! So 10,000 trials checks ~78 hits on s0, and for BOTH s0 AND s1 simultaneously prob is 2^-14 = 1 in 16,384!!
# WE SKIPPED ALL THE 37/37 SPLITS WITH `if s0.bit_count() > 35: continue`!! HAHAHA!!
# Let's REMOVE `> 35` and run 60,000 trials (or use `one_product` directly)!
rng = random.Random(2026)
t0 = time.time()
stump29 = None
sub_cols = [c & w2_val for c in col_ints]
e_sub = err_bo & w2_val
# Even faster: we ALREADY know e_sub has weight 30 (out of ~74 rows of w2_val)!
# Wait: if we want e_sub = L0_m ^ (La & Lb) on w2_val, test 40,000 random La where |s0|<=42 and |s1|<=42!
for trial in range(50000):
    la_m = rng.getrandbits(30)
    if (la_m >> 1) == 0: continue
    la_val = evM(la_m) & w2_val
    s0 = w2_val ^ la_val
    s1 = la_val
    # Require the smaller side first (faster rejection!)
    if s0.bit_count() > s1.bit_count():
        s0, s1 = s1, s0
        la_m ^= 1
    if s0.bit_count() > 34: continue  # ~10% of random hyperplanes have min side <= 34!
    b0 = solve([c & s0 for c in sub_cols], e_sub & s0)
    if b0 is None: continue
    b1 = solve([c & s1 for c in sub_cols], e_sub & s1)
    if b1 is None: continue
    lb_m = b0 ^ b1
    a0, a1, a2 = w2_m >> 1, la_m >> 1, lb_m >> 1
    if a0 and a1 and a2 and (a0 ^ a1) and (a0 ^ a2) and (a1 ^ a2) and (a0 ^ a1 ^ a2):
        stump29 = (L0_bo_29, w2_m, b0, la_m, lb_m)
        print(f"  FOUND 29-BIT POST_Q2_STUMP on trial {trial+1} ({time.time()-t0:.2f}s)! {stump29}", flush=True)
        break

if stump29 is None:
    print(f"  50k trials on fixed w2_m took {time.time()-t0:.2f}s (no hit); trying fresh Q1_29 with fp<=68...", flush=True)
    # Wait: what about checking if (err_bo & w2_val) has a quadratic solution on ALL 29 vars first, or trying slightly smaller w2_val?
    # Note: if w2_val has 74 rows, |s0|<=33 means |s1|>=41 (prob 2^-11!).
    # Whereas if w2_val has <= 62 rows (from a Q1_29 with fp <= 65 and |w2==0| >= 66), then |s0|<=31 AND |s1|<=31 -> INSTANT HIT!
    one255 = (1 << 255) - 1; mask63 = (1 << 63) - 1; mask192 = one255 ^ mask63
    pk29 = [int.from_bytes(np.packbits(X29[:, j].astype(np.uint8), bitorder="little"), "little") for j in range(30)]
    def ev255(m):
        r = 0
        while m:
            lsb = m & -m
            r ^= pk29[lsb.bit_length() - 1]
            m ^= lsb
        return r
    # Also check how small |w2_val| was:
    # Even simpler: try `POST_Q2_STUMP` where we pick `w2_m` FIRST so `w2_val` has ~60 rows, AND check if `tgt` is affine on `~w2`? No, ~w2 has 70 rows.
    # Instead: find ANY L0_b on 132 rows with |err| <= 28 using simulated annealing (takes 0.3s)!
    # With |err| = 27, ns_rows(err) has dim = 3 (7 different hyperplanes w2!), AND we pick the one with SMALLEST |w2_val| (say 58 rows)!
    # On 58 rows, 29 + 29 = 58 -> rank-1 quadratic exists with prob ~50% on EVERY random split!!
    best_m0 = L0_bo_29; best_e = err_bo; best_w = err_bo.bit_count()
    # Run 50,000 SA / tabu steps from L0_bo_29 to push |err| from 30 down to <= 27!
    cur_m = best_m0; cur_e = best_e; cur_w = best_w
    found_low = []
    for step in range(40000):
        j = rng.randrange(30)
        ne = cur_e ^ col_ints[j]
        nw = ne.bit_count()
        if nw <= cur_w or (nw <= cur_w + 2 and rng.random() < 0.08):
            cur_m ^= (1 << j); cur_e = ne; cur_w = nw
            if cur_w <= 28 and cur_m not in [x[1] for x in found_low]:
                found_low.append((cur_w, cur_m, cur_e))
                if len(found_low) >= 20: break
    print(f"  SA found {len(found_low)} L0_b with |err|<=28 (min={min([x[0] for x in found_low], default=99)})", flush=True)
    for w_err, m0_c, e_c in sorted(found_low)[:20]:
        vs = ns_rows(e_c)
        # Enumerate all nonzero combos of vs
        combos = []
        for mask in range(1, min(64, 1 << len(vs))):
            v = 0
            for bi, bv in enumerate(vs):
                if (mask >> bi) & 1: v ^= bv
            if v <= 1: continue
            w2c = v ^ 1
            w2v = evM(w2c)
            combos.append((w2v.bit_count(), w2c, w2v))
        combos.sort()
        for cnt, w2c, w2v in combos[:6]:
            if cnt > 68: continue
            scols = [c & w2v for c in col_ints]
            es = e_c & w2v
            for tr in range(5000):
                la_m = rng.getrandbits(30)
                if (la_m >> 1) == 0: continue
                la_v = evM(la_m) & w2v
                s0 = w2v ^ la_v; s1 = la_v
                if s0.bit_count() > 32 or s1.bit_count() > 32: continue
                b0 = solve([c & s0 for c in scols], es & s0)
                if b0 is None: continue
                b1 = solve([c & s1 for c in scols], es & s1)
                if b1 is None: continue
                lb_m = b0 ^ b1
                a0, a1, a2 = w2c >> 1, la_m >> 1, lb_m >> 1
                if a0 and a1 and a2 and (a0 ^ a1) and (a0 ^ a2) and (a1 ^ a2) and (a0 ^ a1 ^ a2):
                    stump29 = (m0_c, w2c, b0, la_m, lb_m)
                    print(f"  FOUND 29-BIT POST_Q2_STUMP! |err|={w_err}, |W1|={cnt}, trial={tr+1}: {stump29}", flush=True)
                    break
            if stump29: break
        if stump29: break

if stump29:
    m0, w2c, l0m, la_m, lb_m = stump29
    q2_v = scale._mask_eval(X29, m0) ^ (scale._mask_eval(X29, w2c) & (scale._mask_eval(X29, l0m) ^ (scale._mask_eval(X29, la_m) & scale._mask_eval(X29, lb_m))))
    assert np.array_equal(q1_v & q2_v, (k_orig >= 8).astype(np.int64))
    print("  100% VERIFIED 29-BIT POST_Q2_STUMP ON ALL 255 INPUTS!!", flush=True)

# ==================== 2. Slice-guided 2-clean-wire S1/S0 search for SPEC[15..13] ====================
print("\n=== 2. Slice-guided 2-clean-wire search for SPEC[15], SPEC[14], SPEC[13] ===", flush=True)
base_db = np.load(C58 / "base.npy", mmap_mode="r")
# Extract exact reachable care sets of SPEC[16..13] by matching reduced.SPEC[t]'s exact inputs during BM_HEAD!
# Wait: easier & 100% exact: run K.Sim of skip's BM_HEAD forward on a sample of 200,000 inputs + all 1..2000,
# OR derive from exact (v, R_t) math! Even better: extract directly from 3,133,452 rows in base.npy!
# Let's check exact input bits of SPEC[t] in reduced.py reverse:
# In reduced.py: rotate(c, v[8-g[1]:] + [reg[22]], q, g)
# Wait: reg[22] at that moment is ~((R_t >> 22) & 1) where R_t is the remainder right BEFORE step t!
# Let's double check on 10,000 inputs with K.Sim of skip's BM_HEAD first so we are 1000% sure!
def get_exact_spec_cares():
    # Compute exact input distribution on ALL 3,133,452 inputs using exact numeric trace, verified against K.Sim!
    cares = {t: set() for t in (16, 15, 14, 13)}
    # First verify mapping on 2000 inputs against reduced.SPEC[t]
    d0 = base_db[:2000]
    q = d0["q"].astype(np.int64); v = q - 128; d = 2 * q + 1
    u = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
    # Build truth tables of reduced.SPEC[t]
    tts = {}
    for t in (16, 15, 14, 13):
        g = reduced.SPEC[t]; n = g[1]
        c = core.Tape(36); ins = list(range(n)); piv = n; c.free = [25, 26, 27]
        reduced.rotate(c, ins, piv, g)
        s = core.K.Sim(1 << n, 36); s.set_word(ins, np.arange(1 << n, dtype=np.int64)); s.run(c.ops)
        tts[t] = s.q[piv].astype(np.int64)
    # Check exact polarity of reg[22] at step t:
    # In reduced.py reverse, init(r[:23]) flips r[17:], then at t=16 frame flips r[14:22] (NOT r[22]!),
    # so reg[22] is ALWAYS ~((R_t >> 22) & 1) at t=16..13! Let's check against s_t!
    rem = (1 << 27) + u - 3 * d * (1 << 17)
    s_prev = np.zeros_like(q)
    for t in (16, 15, 14, 13):
        g = reduced.SPEC[t]; n = g[1]
        s_t = (rem >= 0).astype(np.int64)
        exp_out = (s_t ^ 1) if t == 16 else (s_t ^ s_prev)
        # Note in reduced.py: if t==16: c.x(q) right after rotate! So rotate outputs s_16 ^ 1!
        # Let's check both r22 polarities and exp_out polarities!
        v_bits = v >> (8 - n)
        for rpol in (0, 1):
            r22 = ((rem >> 22) & 1) ^ rpol
            # reduced.py passes ins = v[8-n:] + [reg[22]], so bit j is v[8-n+j] and bit n-1 is reg[22]!
            key = v_bits | (r22 << (n - 1))
            got = tts[t][key]
            if np.array_equal(got, exp_out):
                print(f"  SPEC[{t}] exact match! r22_pol={rpol} (matches exp_out)", flush=True)
                break
            elif np.array_equal(got, exp_out ^ 1):
                print(f"  SPEC[{t}] exact match! r22_pol={rpol} (matches ~exp_out)", flush=True)
                break
        rem = rem - (2 * s_t - 1) * (d << t)
        s_prev = s_t
    # Now scan all 3,133,452 inputs with rpol=1 (verified above!)
    for lo in range(0, len(base_db), 500000):
        sl = slice(lo, min(lo + 500000, len(base_db)))
        d0 = base_db[sl]
        q = d0["q"].astype(np.int64); v = q - 128; d = 2 * q + 1
        u = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
        rem = (1 << 27) + u - 3 * d * (1 << 17)
        for t in (16, 15, 14, 13):
            n = reduced.SPEC[t][1]
            s_t = (rem >= 0).astype(np.int64)
            # Wait: at t=15,14,13, did previous step flip reg[22]?
            # NO! Frame flips reg[14:22], NEVER reg[22], and init flipped reg[17:23] ONCE!
            # Wait: at t=16..13 forward, step t adds (+/- d << t) to reg[t:23] IN THE FRAME of s_t!
            # Let's check rpol per t from the print above!
            v_bits = v >> (8 - n)
            r22 = ((rem >> 22) & 1) ^ 1
            key = v_bits | (r22 << (n - 1))
            cares[t].update(np.unique(key).tolist())
            rem = rem - (2 * s_t - 1) * (d << t)
    return cares, tts

cares, tts = get_exact_spec_cares()
for t in (16, 15, 14, 13):
    print(f"  SPEC[{t}] exact reachable cares: {len(cares[t])}/{1<<reduced.SPEC[t][1]}", flush=True)

# Slice-guided S1/S0 search for SPEC[15], SPEC[14], SPEC[13]!
def search_2wire_guided(name, pts, y, n, want_cost, budget_s=10.0, seed=1):
    t0 = time.time()
    rng = random.Random(seed)
    ones, xs, yt = bitvecs(pts, y, n)
    # Build slices for scoring (a, b) pairs!
    slices = []
    for i in range(n):
        for b in (0, 1):
            sm = 0
            for r, z in enumerate(pts):
                if ((int(z) >> i) & 1) == b: sm |= 1 << r
            if sm.bit_count() >= 6: slices.append(sm)
    for i in range(n):
        for j in range(i + 1, n):
            for bi in (0, 1):
                for bj in (0, 1):
                    sm = 0
                    for r, z in enumerate(pts):
                        if (((int(z) >> i) & 1) == bi) and (((int(z) >> j) & 1) == bj): sm |= 1 << r
                    if sm.bit_count() >= 6: slices.append(sm)

    def in_quad_mask(ws, mask):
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

    def score_ws(ws):
        return sum(sm.bit_count() for sm in slices if in_quad_mask(ws, sm))

    def rand_pair(d):
        while True:
            ma = rng.randrange(2, 1 << (d + 1))
            mb = rng.randrange(2, 1 << (d + 1))
            if (ma & ~1) != (mb & ~1) and (ma >> 1) and (mb >> 1):
                return ma, mb

    # Phase 1: Beam search for best (a) -> best (a, b) where b = a ^ P1(x, a) [S1] or b = P1(x) [S0]
    best = None
    for mode in ("S0", "S1"):
        extra_c = 3.0 if mode == "S0" else 3.5
        if best is not None and extra_c + 1.0 >= best[0]: continue
        # Find top 15 `a` gates
        a_cands = []
        for _ in range(180):
            ma0, mb0 = rand_pair(n)
            a = eval_aff(ones, xs, ma0) & eval_aff(ones, xs, mb0)
            if not a or a == ones: continue
            a_cands.append((score_ws(xs + [a]), a, (ma0, mb0)))
        a_cands.sort(key=lambda x: -x[0])
        top_a = a_cands[:12]
        # From top_a, find top 20 (a, b) pairs (scored by quad(xs + [b]) + quad(xs + [a, b]))
        ab_cands = []
        for _, a, g0 in top_a:
            xsa = xs + [a]
            for _ in range(120):
                if mode == "S0":
                    ma1, mb1 = rand_pair(n)
                    b = eval_aff(ones, xs, ma1) & eval_aff(ones, xs, mb1)
                else:
                    ma1, mb1 = rand_pair(n + 1)
                    b = a ^ (eval_aff(ones, xsa, ma1) & eval_aff(ones, xsa, mb1))
                if not b or b == ones or b == a: continue
                sc = score_ws(xs + [b]) * 2 + score_ws(xs + [a, b])
                ab_cands.append((sc, a, b, g0, (ma1, mb1)))
        ab_cands.sort(key=lambda x: -x[0])
        # Try 1200 P2(x, b) per top (a, b) pair!
        for _, a, b, g0, g1 in ab_cands[:18]:
            if time.time() - t0 > budget_s and best is not None: break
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
                ma2, mb2 = rand_pair(n + 1)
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
                    rk, bsol, dd, pairs = quad_solve_min_rank(ones, xsb + [ap], yt, 10)
                    cost = extra_c + rk
                    if best is None or cost < best[0]:
                        best = (cost, mode, rk, [g0, g1, (ma2, mb2)], bsol, dd, pairs)
                        print(f"  [{name}] HIT {mode} rk={rk} => {cost:.1f} T ({time.time()-t0:.2f}s)", flush=True)
                        if cost <= want_cost: return best
    return best

spec_sols = {}
for t in (16, 15, 14, 13):
    n = reduced.SPEC[t][1]
    pts = np.array(sorted(cares[t]), dtype=np.int64)
    y = tts[t][pts]
    want = 4.0 if t != 13 else 5.0
    best = search_2wire_guided(f"SPEC[{t}]", pts, y, n, want_cost=want, budget_s=10.0, seed=100 + t)
    if best:
        cost, mode, rk, gates, bsol, dd, pairs = best
        const, lin, prods = factor_quadratic(bsol, dd, pairs)
        spec_sols[f"SPEC_{t}"] = dict(cost=cost, mode=mode, rk=rk, n=n, gates=gates, const=const, lin=lin, prods=prods)

out = dict(stump29=list(stump29) if stump29 else None, Q1_29=list(Q1_29_orig), specs=spec_sols)
(OUT / "spec_and_stump.json").write_text(json.dumps(out, indent=2) + "\n")
print("Saved spec_and_stump.json! Summary:", {k: (v["cost"], v["mode"]) for k, v in spec_sols.items()}, "stump29:", stump29 is not None)
