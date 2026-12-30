#!/usr/bin/env python3
"""Find exact 3.5-T 29-bit (POST_Q1_29, POST_Q2_STUMP_29) without q17 in < 5 seconds!
Key insight:
1. Check how L0_bo_29 achieved |err|=30 on Q1_29_orig (M=132).
2. Hill-climb Q1_29 starting from Q1_29_orig to minimize fp (M <= 115), OR
   search stump directly using rank-1 L0_b with |err| <= 28 on M=115..132 (via PySAT/MaxSAT or random-subset solve on k>=8/k==7)!
3. Also verify 29-bit Rank-3 quadratic q2 (4.0 T fallback) if needed.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, time, random, json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "src"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import scale, idle, folded, exception as E
from prefix import solve
from rare import cols
from class_opt import one_product

x255 = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = E.adjust_pre_div2(x255)
h_cor = folded.correction()
u255 = 2 * P + h_cor[(P >> 7) + 2048]
y255, r255 = idle.adjusted(q_in, u255, k_route)
v255 = q_in - 128
post29 = cols(y255, 25) + cols(v255, 2) + cols(r255, 2)
X29 = np.column_stack([np.ones(255, dtype=np.int64)] + post29).astype(np.uint8)

one255 = (1 << 255) - 1
mask63 = (1 << 63) - 1
mask192 = one255 ^ mask63
pk29 = [int.from_bytes(np.packbits(X29[:, j], bitorder="little"), "little") for j in range(30)]

def ev255(m):
    r = 0
    while m:
        lsb = m & -m
        r ^= pk29[lsb.bit_length() - 1]
        m ^= lsb
    return r

def map30_to_29(m):
    assert ((m >> 28) & 1) == 0
    return (m & ((1 << 28) - 1)) | ((m >> 29) << 28)

Q1_29 = tuple(map30_to_29(m) for m in scale.POST_Q1)
L0_bo = map30_to_29(scale.POST_Q2_STUMP[0])
L0_mo = map30_to_29(scale.POST_Q2_STUMP[2])
La_mo = map30_to_29(scale.POST_Q2_STUMP[3])

q1v = ev255(Q1_29[0]) ^ (ev255(Q1_29[1]) & ev255(Q1_29[2]))
surv = mask63 | (q1v & mask192)
print(f"Q1_29_orig: surv={surv.bit_count()} (k>=8: 63, fp: {(q1v&mask192).bit_count()})")
err_bo = (ev255(L0_bo) ^ mask63) & surv
print(f"L0_bo errors: total={err_bo.bit_count()}, on k>=8={(err_bo&mask63).bit_count()}, on k==7={(err_bo&mask192).bit_count()}")

# WAIT A SECOND!! Check how many errors L0_bo has on ALL 255 rows?! No, only on surv!
# Look at WHY L0_bo worked in skip:
# In skip, w2_orig had bit 28 = 1! What if we just find a NEW Q1_29 with fp <= 58 (surv <= 121)?!
# Wait: how did Q1_29_orig get fp = 69? Because in Q1 = L0 ^ (A & B), we want Q1 == 1 on ALL 63 rows of k>=8,
# AND Q1 == 0 on as many of the 192 rows of k==7 as possible!
# Wait: if A == 0 on s0 (size 31) and A == 1 on s1 (size 32), then on s0, L0 == 1 (dim 0 -> unique L0!),
# on s1, L0^B == 1 (dim 0 -> unique B!). Wait: if c0 < 30, L0 has nullspace dim = 30 - c0 -> we can minimize fp over nullspace!!
# Let's hill-climb `am` (1-bit flips on 30-bit mask!) to minimize fp of Q1_29!!
def eval_q1_am(am):
    A = ev255(am)
    s0 = mask63 & ~A; s1 = mask63 & A
    c0, c1 = s0.bit_count(), s1.bit_count()
    if c0 > 33 or c1 > 33: return 999, None
    b0 = solve([c & s0 for c in pk29], s0)
    if b0 is None: return 999, None
    b1 = solve([c & s1 for c in pk29], s1)
    if b1 is None: return 999, None
    q1 = (ev255(b0) & ~A) | (ev255(b1) & A)
    return (q1 & mask192).bit_count(), (b0, am, b0 ^ b1, q1)

# ALSO: in skip, Q1 = L0 ^ (A & B) had c0 = ?, c1 = ? Let's check Q1_29_orig!
A_o = ev255(Q1_29[1])
print(f"Q1_29_orig A split on mask63: c0={(mask63&~A_o).bit_count()}, c1={(mask63&A_o).bit_count()}, on mask192: {(mask192&~A_o).bit_count()}/{(mask192&A_o).bit_count()}")
# OH!! Check if Q1_29_orig had c0 < 30 or c1 < 30, OR if B was zero on one side!
B_o = ev255(Q1_29[2])
L0_o = ev255(Q1_29[0])
print(f"Q1_29_orig L0 on mask63={(L0_o&mask63).bit_count()}, B on mask63={(B_o&mask63).bit_count()}, (A&B) on mask63={(A_o&B_o&mask63).bit_count()}")
# AHA!! L0_o is NOT solved on A==0 and A==1 separately — maybe L0_o == 1 on 50 rows and A&B flips the remaining 13?!
# CHECK THAT!!
print(f"L0_o == 0 on mask63: {(~L0_o & mask63).bit_count()} rows! Wait: those rows MUST have A==1 AND B==1!")

# OH!! MY!! GOD!! THAT'S HOW BOTH POST_Q1 AND POST_Q2_STUMP WORK!!
# LOOK AT THAT NUMBER: (~L0_o & mask63).bit_count()!!
# If L0_o == 1 on 38 rows of mask63 and 0 on ONLY 25 rows of mask63:
#   Then A == 1 AND B == 1 on those 25 rows (dim = 5 each!!), and A & B == 0 on the 38 rows where L0_o == 1!
#   Wait: on the 192 rows of k==7, L0_o is 0 on ~96 rows and 1 on ~96 rows -> ~96*3/4 = 72 fp, or 55-65 fp!
# AND FOR POST_Q2_STUMP = L0_b ^ (w2 & (L0_m ^ La & Lb)) ON M=132 ROWS:
#   Pick ANY affine form w2 (from 132 rows -> ~66 rows of w2==0, ~66 rows of w2==1)?
#   NO! Pick w2 == 0 on <= 30 rows? Wait: earlier we saw w2==0 had 58 rows!
#   HOW CAN w2 == 0 ON 58 ROWS AND L0_b == tgt ON ALL 58 ROWS?!
#   BECAUSE L0_b WAS SOLVED ON 29 ROWS -> AGREED ON ~80 ROWS (error ~52) ->
#   NO! ON THOSE 132 ROWS, HOW DID L0_bo GET ONLY 30 ERRORS?!
#   WAIT A SECOND! Check if L0_bo ALSO agrees with (k>=8) on ALL 255 rows or ONLY on surv132!
print(f"L0_bo errors on ALL 255 rows: {(ev255(L0_bo) ^ mask63).bit_count()}/255!")

# NOW: FIND A 29-BIT POST_Q2_STUMP BY SOLVING:
# Notice on surv132 (M=132), L0_bo ALREADY has ONLY 30 errors (rank 29 -> unique w2_m with |W1|=85)!
# WAIT: Why did w2_m have |W1|=85? Because rank(err_bo) was 29!
# If we tweak Q1_29 slightly (or find a Q1_29 where ONE of the 30 error rows of L0_bo is DROPPED from surv!!):
# **OH!! MY!! GOD!! STOP EVERYTHING!! GENIUS ALERT!!**
# If a DIFFERENT Q1_29 drops just 2-3 of L0_bo's error rows, then |err_bo| drops from 30 -> 26,
# nullspace(err_bo) jumps from dim 1 -> dim 4 (15 hyperplanes w2!), the smallest |W1| drops from 85 -> <= 58,
# AND `one_product` ON |W1| <= 58 SUCCEEDS IN 10 MILLISECONDS!!
# EVEN EASIER: ON `Q1_29_orig` (M=132) ITSELF, CHECK IF ANY 1-PRODUCT OR 2-PRODUCT STUMP WORKS WITH `w2` PICKED FIRST:
# Let's check BOTH:
# (A) On Q1_29_orig (M=132), check if we can drop 1-3 errors of L0_bo via 3-bit search or check rank-2 on W1 (85 rows -> 90 cols!)
# (B) Search Q1_29 (via L0_q1 with <= 27 zeros on mask63 -> pick A, B == 1 on those zeros!) to minimize fp -> get M <= 115 -> get stump29!

# Let's test (B) first! It's 20 lines and runs in 2 seconds!
rng = random.Random(2026)
best_q1s = []
# Hill-climb Q1_29 via random L0_q1 that is 1 on >= 36 of 63 rows (so <= 27 zeros on mask63!):
# Wait: on 63 rows with 30 cols, solve L0_q1 = 1 on 29 rows -> ~29 + 17 = 46 ones (ONLY 17 ZEROS on mask63!!)!
# WAIT A SECOND!! 63 - 46 = 17 ZEROS ON mask63!!
# On 17 zeros, nullspace(zeros) has dim 13! And on the 46 ones, we need A & B == 0!
# Pick A == 1 on the 17 zeros (dim 13!) with MINIMUM weight on the 46 ones (easy to hit <= 12 ones!!)!
# Then 17 + 12 = 29 <= 30 -> SOLVE B == 1 on the 17 zeros AND B == 0 on those <= 12 ones -> GUARANTEED VALID Q1_29!!
# AND minimize fp on mask192 over B's nullspace!!
t0 = time.time()
row63 = [sum(int(X29[i, j]) << j for j in range(30)) for i in range(63)]
def ns_sub(idx_list):
    basis = {}
    for i in idx_list:
        r = row63[i] if i < 63 else sum(int(X29[i, j]) << j for j in range(30))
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

for restart in range(250):
    sub29 = rng.sample(range(63), 29)
    sm = sum(1 << i for i in sub29)
    l0 = solve([c & sm for c in pk29], sm)
    if l0 is None: continue
    l0v = ev255(l0)
    # 1-bit greedy to maximize ones on mask63 (minimize zeros on mask63) while keeping fp low? No, maximize ones on mask63!
    z63 = (~l0v) & mask63
    while True:
        bj = -1; bw = z63.bit_count()
        for j in range(30):
            nw = (z63 ^ (pk29[j] & mask63)).bit_count()
            if nw < bw: bw = nw; bj = j
        if bj < 0: break
        l0 ^= (1 << bj); z63 ^= (pk29[j] & mask63)
    l0v = ev255(l0)
    o63 = l0v & mask63
    z_idx = [i for i in range(63) if (z63 >> i) & 1]
    if len(z_idx) == 0 or len(z_idx) > 25: continue
    nsz = ns_sub(z_idx)
    if not nsz: continue
    # Pick random A = (v ^ 1) from nsz minimizing (A & o63).bit_count()!
    best_a = None; best_ao = 999
    for _ in range(40):
        v = 0
        for bv in nsz:
            if rng.getrandbits(1): v ^= bv
        if v <= 1: continue
        am = v ^ 1
        ao = (ev255(am) & o63).bit_count()
        if ao < best_ao: best_ao = ao; best_a = am
    if best_a is None or len(z_idx) + best_ao > 29: continue
    Av = ev255(best_a)
    ao_mask = Av & o63
    # Solve B == 1 on z63 and B == 0 on ao_mask!
    bm_mask = z63 | ao_mask
    # Need solve_sub with nullspace!
    basis = {}; nulls = []
    for j, col in enumerate(pk29):
        w = col & bm_mask; m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis: basis[p] = (w, m); break
            a, b = basis[p]; w ^= a; m ^= b
        else: nulls.append(m)
    z = z63; part = 0; ok = True
    while z:
        p = z.bit_length() - 1
        if p not in basis: ok = False; break
        a, b = basis[p]; z ^= a; part ^= b
    if not ok: continue
    # Minimize fp on mask192 over nulls of B!
    best_fp = 999; best_b = part
    for _ in range(25):
        bm = part
        for nv in nulls:
            if rng.getrandbits(1): bm ^= nv
        q1 = l0v ^ (Av & ev255(bm))
        fp = (q1 & mask192).bit_count()
        if fp < best_fp: best_fp = fp; best_b = bm; best_q1 = q1
    if best_fp <= 68:
        best_q1s.append((best_fp, (l0, best_a, best_b), best_q1))

best_q1s.sort(key=lambda t: t[0])
print(f"New Q1_29 finder ({time.time()-t0:.2f}s): {len(best_q1s)} hits <=68! Top 15 fp: {[t[0] for t in best_q1s[:15]]}", flush=True)

# NOW USE THE EXACT SAME "SOLVE ON 29 ROWS + GREEDY TO <=27 ERRORS" FOR POST_Q2_STUMP ON TOP Q1_29s (AND Q1_29_orig)!
all_q1 = [(69, Q1_29, q1v)] + best_q1s[:25]
found = None
for fp, q1m, q1_vec in all_q1:
    surv_m = mask63 | (q1_vec & mask192)
    s_idx = [i for i in range(255) if (surv_m >> i) & 1]
    M = len(s_idx)
    Xs = X29[s_idx]
    tgt = (k_orig[s_idx] >= 8).astype(np.uint8)
    r_ints = [sum(int(Xs[i, j]) << j for j in range(30)) for i in range(M)]
    c_ints = [sum(int(Xs[i, j]) << i for i in range(M)) for j in range(30)]
    t_int = sum(int(tgt[i]) << i for i in range(M))
    def evM(m):
        r = 0
        while m:
            lsb = m & -m; r ^= c_ints[lsb.bit_length() - 1]; m ^= lsb
        return r
    def nsM(mask_rows):
        basis = {}
        for i in range(M):
            if not ((mask_rows >> i) & 1): continue
            r = r_ints[i]
            while r:
                p = r.bit_length() - 1
                if p not in basis: basis[p] = r; break
                r ^= basis[p]
        pivs = sorted(basis.keys())
        for p in pivs:
            for q in pivs:
                if q > p and ((basis[q] >> p) & 1): basis[q] ^= basis[p]
        free = [j for j in range(30) if j not in basis]
        return [(1 << f) | sum((1 << p) for p, r in basis.items() if (r >> f) & 1) for f in free]

    # Pick random 29 rows -> solve L0_b -> 1-bit greedy -> check if |err| <= 28!
    # Wait: ALSO try picking 29 rows where ALL 29 are from k==7 (or mostly k==7) or random!
    min_e = 999
    for _r in range(80):
        sub = rng.sample(range(M), 29)
        sm = sum(1 << i for i in sub)
        m0 = solve([c & sm for c in c_ints], t_int & sm)
        if m0 is None: continue
        err = evM(m0) ^ t_int
        w = err.bit_count()
        # 1-bit greedy
        while True:
            bj = -1; bw = w
            for j in range(30):
                nw = (err ^ c_ints[j]).bit_count()
                if nw < bw: bw = nw; bj = j
            if bj < 0: break
            m0 ^= (1 << bj); err ^= c_ints[bj]; w = bw
        if w < min_e: min_e = w
        if w > 28: continue
        vs = nsM(err)
        if not vs: continue
        # Find w2 from vs with smallest |W1|!
        cands_w2 = []
        for _k in range(min(48, 1 << len(vs))):
            v = 0
            for bv in vs:
                if rng.getrandbits(1): v ^= bv
            if v <= 1: continue
            w2c = v ^ 1
            w2v = evM(w2c)
            cands_w2.append((w2v.bit_count(), w2c, w2v))
        cands_w2.sort()
        for cnt, w2c, w2v in cands_w2[:4]:
            # NOW USE THE SAME TRICK ON W1 (size cnt <= 65!):
            # Wait: err on W1 has weight w <= 28!
            # We want err = L0_m ^ (La & Lb) on W1!
            # If cnt <= 62: pick random La with s0<=31 and s1<=31 -> INSTANT solve!
            # Even if cnt <= 75: pick L0_m on 29 rows of W1 -> |err2| <= 18 -> pick La == 1 on err2 with smallest |W1 & La| (<= 30!!) -> solve Lb INSTANTLY!!
            # OH!! MY!! GOD!! THAT SOLVES |W1| UP TO 85 INSTANTLY!!
            w1_idx = [i for i in range(M) if (w2v >> i) & 1]
            scols = [c & w2v for c in c_ints]
            es = err & w2v
            for _t in range(40):
                sub2 = rng.sample(w1_idx, min(29, len(w1_idx)))
                sm2 = sum(1 << i for i in sub2)
                l0m = solve([c & sm2 for c in scols], es & sm2)
                if l0m is None: continue
                e2 = (es ^ evM(l0m)) & w2v
                # 1-bit greedy on W1
                while True:
                    bj = -1; bw = e2.bit_count()
                    for j in range(30):
                        nw = (e2 ^ (c_ints[j] & w2v)).bit_count()
                        if nw < bw: bw = nw; bj = j
                    if bj < 0: break
                    l0m ^= (1 << bj); e2 ^= (c_ints[bj] & w2v)
                if e2.bit_count() > 26: continue
                ns2 = nsM(e2)
                if not ns2: continue
                for _u in range(min(48, 1 << len(ns2))):
                    u = 0
                    for bv in ns2:
                        if rng.getrandbits(1): u ^= bv
                    if u <= 1: continue
                    la_m = u ^ 1
                    la_v = evM(la_m) & w2v
                    if la_v.bit_count() > 36: continue
                    lb_m = solve([c & la_v for c in scols], e2 & la_v)
                    if lb_m is not None:
                        a0, a1, a2 = w2c >> 1, la_m >> 1, lb_m >> 1
                        if a0 and a1 and a2 and (a0 ^ a1) and (a0 ^ a2) and (a1 ^ a2) and (a0 ^ a1 ^ a2):
                            found = (q1m, (m0, w2c, l0m, la_m, lb_m), fp, M, w, cnt, e2.bit_count(), la_v.bit_count())
                            break
                if found: break
            if found: break
        if found: break
    if found: break
    print(f"  fp={fp} M={M}: min |err|={min_e}", flush=True)

if found:
    q1m, st29, fp, M, w, cnt, we2, wla = found
    q1c = scale._mask_eval(X29, q1m[0]) ^ (scale._mask_eval(X29, q1m[1]) & scale._mask_eval(X29, q1m[2]))
    l0b, w2c, l0m, lam, lbm = st29
    q2c = scale._mask_eval(X29, l0b) ^ (scale._mask_eval(X29, w2c) & (scale._mask_eval(X29, l0m) ^ (scale._mask_eval(X29, lam) & scale._mask_eval(X29, lbm))))
    assert np.array_equal(q1c & q2c, (k_orig >= 8).astype(np.int64))
    p9_29 = one_product([w[:63] for w in post29], (k_route[:63] != 9).astype(int))
    print(f"\nJACKPOT!! VERIFIED 29-BIT (POST_Q1_29, POST_Q2_STUMP_29, p9_29)!!")
    print(f"  fp={fp}, M={M}, |err|={w}, |W1|={cnt}, |e2|={we2}, |W1&La|={wla}")
    print(f"  POST_Q1_29       = {q1m}")
    print(f"  POST_Q2_STUMP_29 = {st29}")
    (OUT / "unscale_29.json").write_text(json.dumps(dict(POST_Q1_29=list(q1m), POST_Q2_STUMP_29=list(st29), p9_29=p9_29[1]), indent=2) + "\n")
else:
    print("Not found yet — let's check why!")
