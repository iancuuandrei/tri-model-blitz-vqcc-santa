"""FAST FOLD_K HUNT (-1.00 T: Half0=2T + Half1=4T, OR Half0=3T + Half1=3T!)
Fixes exp93b's tries=30 bug and generates 500+ diverse PRE_FI witnesses across sz0 in [75, 130]!
"""
import sys, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from exception import adjust_pre_div2
from scale import cols, _mask_eval, _pack, PRE_FI, _fi_from_masks, projection
from prefix import solve

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
X = np.column_stack([np.ones(255, dtype=np.int64)] + pre)  # 255 x 26
y9 = (k_orig == 9).astype(np.int64); y8 = (k_orig == 8).astype(np.int64)
m9 = _pack(y9); m8 = _pack(y8); m63 = m9 | m8; all1 = (1 << 255) - 1
X_col = [_pack(X[:, j]) for j in range(26)]
idx63 = np.nonzero((y9 == 1) | (y8 == 1))[0]

def ev_mask(w):
    e = 0
    while w:
        lb = w & -w; e ^= X_col[lb.bit_length() - 1]; w ^= lb
    return e

def solve_aff(sel, ym):
    return solve([c & sel for c in X_col], ym & sel)

def gf2_nullspace_mask(sel):
    piv = {}; mm = sel
    while mm:
        lb = mm & -mm; i = lb.bit_length() - 1; mm ^= lb
        row = 0
        for j in range(26):
            if (X_col[j] >> i) & 1: row |= 1 << j
        while row:
            b = row.bit_length() - 1
            if b not in piv: piv[b] = row; break
            row ^= piv[b]
    pcols = sorted(piv.keys())
    for idx_i, c in enumerate(pcols):
        for c2 in pcols[idx_i + 1:]:
            if (piv[c2] >> c) & 1: piv[c2] ^= piv[c]
    fcols = [c for c in range(26) if c not in piv]
    basis = []
    for fc in fcols:
        w = 1 << fc
        for pc, row in piv.items():
            if (row >> fc) & 1: w |= 1 << pc
        basis.append(w)
    return basis

rng = np.random.default_rng(2026)

# Fast random hyperplane w3 for 1-AND split on `sel` (size <= 72):
# First check why Baseline Half 1 q0 (66 pts) solved!
# For a random hyperplane w3 on 66 pts, s0 ~ 33 pts (prob affine ~ 2^-7), s1 ~ 33 pts (prob affine ~ 2^-7) ->
# wait: prob BOTH affine is 2^-14 = 1/16384!
# BETTER WAY: Solve v0 on 25 pts of `sel` -> err has size ~ 20 (sometimes 12..15!).
# If |err| <= 16: nullspace of err has dim >= 10 (1024 hyperplanes == 1 on err!).
# Sampling 256 hyperplanes in nullspace of err finds surv <= 26 (100% affine!!) in 15ms!!
def turbo_1and(sel, ym, tries=300):
    a0 = solve_aff(sel, ym)
    if a0 is not None: return (0, a0, 0)
    pts = np.array([i for i in range(255) if (sel >> i) & 1], dtype=np.int64)
    M = len(pts)
    if M > 78: return None
    for _ in range(tries):
        sub = rng.choice(pts, size=25, replace=False)
        sm = 0
        for i in sub: sm |= 1 << int(i)
        v0 = solve_aff(sm, ym)
        if v0 is None: continue
        ev0 = ev_mask(v0)
        err = (ev0 ^ ym) & sel
        ne = err.bit_count()
        if ne == 0: return (0, v0, 0)
        if ne > 18: continue
        ns = gf2_nullspace_mask(err)
        ev_ns = [ev_mask(w) for w in ns]
        # Gray enumerate up to 256 hyperplanes == 1 on err
        n_lim = min(256, 1 << len(ns))
        ce = all1; cw = 1
        for si in range(n_lim):
            if si > 0:
                lb = (si & -si).bit_length() - 1
                ce ^= ev_ns[lb]; cw ^= ns[lb]
            surv = ce & sel
            if surv.bit_count() <= 30:
                dv = solve_aff(surv, err)
                if dv is not None:
                    assert ((ev0 ^ (ce & ev_mask(dv))) & sel) == (ym & sel)
                    return (cw, v0, dv)
    return None

# Benchmark on Baseline Half1 q0 (66 pts)!
fi0 = _fi_from_masks(25, PRE_FI)
hi0 = projection(pre, fi0)
mh1_base = _pack(hi0)
t0 = time.time()
r_bm = turbo_1and(mh1_base & (~ev_mask(5989531)), m8, tries=400)
print(f"Benchmark turbo_1and on Baseline Half1 q0 (66 pts): solved={r_bm is not None} in {(time.time()-t0)*1000:.1f}ms!", flush=True)

# Precompute ALL 16,384 hyperplanes == 1 on k==9!
ns9 = gf2_nullspace_mask(m9)
ev9 = [ev_mask(w) for w in ns9]
H9_w = [1]; H9_ev = [all1]
ce = all1; cw = 1
for idx in range(1, 1 << len(ns9)):
    lb = (idx & -idx).bit_length() - 1
    ce ^= ev9[lb]; cw ^= ns9[lb]
    H9_w.append(cw); H9_ev.append(ce)

def solve_half0_2T(mh0):
    a0 = solve_aff(mh0, m9)
    if a0 is not None: return (1, (0, a0, 0))
    for idx in range(1, len(H9_ev)):
        surv = H9_ev[idx] & mh0
        cnt = surv.bit_count()
        if cnt <= 30:
            ans = solve_aff(surv, m9)
            if ans is not None:
                return (2, (H9_w[idx], ans, cnt))
    return None

# Generate PRE_FI witnesses by sampling L0 with small err (<= 17!) and scanning ALL B in nullspace of con!
t0 = time.time()
cands = []
seen = set()
for trial in range(5000):
    sub = rng.choice(idx63, size=25, replace=False)
    sm = 0
    for i in sub: sm |= 1 << int(i)
    L0 = solve_aff(sm, m8)
    if L0 is None: continue
    evL0 = ev_mask(L0)
    err = (evL0 ^ m8) & m63
    ok = m63 ^ err
    ne = err.bit_count()
    if ne == 0 or ne > 18: continue
    nsA = gf2_nullspace_mask(err)
    ev_nsA = [ev_mask(w) for w in nsA]
    n_a = min(128, 1 << len(nsA))
    ce = all1; cw = 1
    for si in range(n_a):
        if si > 0:
            lb = (si & -si).bit_length() - 1
            ce ^= ev_nsA[lb]; cw ^= nsA[lb]
        hits_ok = ce & ok
        if ne + hits_ok.bit_count() > 24: continue
        con = err | hits_ok
        wB0 = solve_aff(con, err)
        if wB0 is None: continue
        nsB = gf2_nullspace_mask(con)
        evB0 = ev_mask(wB0)
        ev_nsB = [ev_mask(w) for w in nsB]
        cb_e = evB0; cb_w = wB0
        for sj in range(min(32, 1 << len(nsB))):
            if sj > 0:
                lb = (sj & -sj).bit_length() - 1
                cb_e ^= ev_nsB[lb]; cb_w ^= nsB[lb]
            hi = evL0 ^ (ce & cb_e)
            if hi in seen: continue
            seen.add(hi)
            mh0 = all1 ^ hi
            sz0 = mh0.bit_count(); sz1 = 255 - sz0
            if 95 <= sz0 <= 122:
                cands.append((sz0, sz1, L0, cw, cb_w, mh0, hi))
        if len(cands) >= 250: break
    if len(cands) >= 250 or time.time() - t0 > 15.0: break

print(f"Generated {len(cands)} PRE_FI with sz0 in [95..122] in {time.time()-t0:.1f}s!", flush=True)
cands.sort(key=lambda c: -c[0])  # largest sz0 = smallest Half 1 (easiest 4-T Half 1!)
hits_h0 = 0
for sz0, sz1, L0, wA, wB, mh0, mh1 in cands:
    r0 = solve_half0_2T(mh0)
    if r0 is None: continue
    hits_h0 += 1
    print(f"  [HIT #{hits_h0}: sz0={sz0}, sz1={sz1}] Half0=2T (surv={r0[1][2]}) -> testing Half1 (sz={sz1}) for 4-T...", flush=True)
    # Test 100 random balanced w2 splits of Half 1!
    solved_h1 = None
    for _ in range(100):
        w2 = int(rng.integers(1, 1 << 26))
        ev2 = ev_mask(w2)
        s0 = mh1 & (~ev2); s1 = mh1 & ev2
        if s0.bit_count() > 74 or s1.bit_count() > 74: continue
        r_a = turbo_1and(s0, m8, tries=250)
        if r_a is None: continue
        r_b = turbo_1and(s1, m8, tries=250)
        if r_b is not None:
            solved_h1 = (w2, r_a, r_b); break
    if solved_h1 is not None:
        print("\n  *** JACKPOT!! FOLD_K -1.00 T (Half0=2T + Half1=4T = 8.00 T vs 9.00 T)!! ***", flush=True)
        print(f"  PRE_FI = ({L0}, {wA}, {wB})", flush=True)
        print(f"  Half0 (2T): w2_0={r0[1][0]}, v0={r0[1][1]} (surv={r0[1][2]})", flush=True)
        print(f"  Half1 (4T): w2_1={solved_h1[0]}, q0={solved_h1[1]}, q1={solved_h1[2]}", flush=True)
        break
    if hits_h0 >= 8: break
print(f"Done (hits_h0={hits_h0})!", flush=True)
