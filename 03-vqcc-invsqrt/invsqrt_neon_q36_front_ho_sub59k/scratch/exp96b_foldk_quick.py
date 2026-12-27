"""Fast 25s FOLD_K -1.00 T hunt:
1) Half0=2T (relax surv <= 38!) + Half1=4T for sz0 in [82..125]
2) Half0=3T + Half1=3T (zero-leaf on Half 1!) for sz1 in [95..135]
"""
import sys, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from exception import adjust_pre_div2
from scale import cols, _pack
from prefix import solve

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
X = np.column_stack([np.ones(255, dtype=np.int64)] + pre)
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

rng = np.random.default_rng(777)

def turbo_1and(sel, ym, tries=300):
    a0 = solve_aff(sel, ym)
    if a0 is not None: return (0, a0, 0)
    pts = np.array([i for i in range(255) if (sel >> i) & 1], dtype=np.int64)
    if len(pts) > 80: return None
    for _ in range(tries):
        sub = rng.choice(pts, size=min(25, len(pts)), replace=False)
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
        ce = all1; cw = 1
        for si in range(min(256, 1 << len(ns))):
            if si > 0:
                lb = (si & -si).bit_length() - 1
                ce ^= ev_ns[lb]; cw ^= ns[lb]
            surv = ce & sel
            if surv.bit_count() <= 34:
                dv = solve_aff(surv, err)
                if dv is not None:
                    return (cw, v0, dv)
    return None

# Precompute ALL 16,384 hyperplanes == 1 on m9!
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
    if a0 is not None: return (0, a0, mh0.bit_count())
    for idx in range(1, len(H9_ev)):
        surv = H9_ev[idx] & mh0
        cnt = surv.bit_count()
        if cnt <= 36:
            ans = solve_aff(surv, m9)
            if ans is not None:
                return (H9_w[idx], ans, cnt)
    return None

# Also check if Half 1 (m8, 48 pts!) can EVER have a zero-leaf (3 T instead of 4 T):
# For a zero-leaf on Half 1, w2_1 MUST equal 1 on ALL 48 points of m8!
# Check dimension of nullspace of m8!
ns8 = gf2_nullspace_mask(m8)
print(f"Nullspace dim of m8 (48 pts): {len(ns8)} (only {1<<len(ns8)} hyperplanes == 1 on m8!)", flush=True)
if len(ns8) > 0:
    ev8 = [ev_mask(w) for w in ns8]
    print("  m8 has non-trivial hyperplanes!!", flush=True)

# Generate diverse PRE_FI with sz0 in [78..125]
t0 = time.time()
cands = []
seen = set()
for trial in range(8000):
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
    ce = all1; cw = 1
    for si in range(min(128, 1 << len(nsA))):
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
        for sj in range(min(64, 1 << len(nsB))):
            if sj > 0:
                lb = (sj & -sj).bit_length() - 1
                cb_e ^= ev_nsB[lb]; cb_w ^= nsB[lb]
            hi = evL0 ^ (ce & cb_e)
            if hi in seen: continue
            seen.add(hi)
            mh0 = all1 ^ hi
            sz0 = mh0.bit_count(); sz1 = 255 - sz0
            if 80 <= sz0 <= 125:
                cands.append((sz0, sz1, L0, cw, cb_w, mh0, hi))
        if len(cands) >= 600: break
    if len(cands) >= 600 or time.time() - t0 > 12.0: break

print(f"Generated {len(cands)} PRE_FI in [80..125] (min sz0={min(c[0] for c in cands)}, max sz0={max(c[0] for c in cands)}) in {time.time()-t0:.1f}s", flush=True)
cands.sort(key=lambda c: c[0])  # smallest sz0 first to check Half0=2T rate, and also test largest!
hits = 0
for sz0, sz1, L0, wA, wB, mh0, mh1 in cands:
    if time.time() - t0 > 24.0: break
    r0 = solve_half0_2T(mh0)
    if r0 is None: continue
    hits += 1
    print(f"  [HIT #{hits}: sz0={sz0}, sz1={sz1}] Half0=2T (surv={r0[2]}) -> checking Half1...", flush=True)
    if sz1 <= 156:
        for _ in range(80):
            w2 = int(rng.integers(1, 1 << 26))
            ev2 = ev_mask(w2)
            s0 = mh1 & (~ev2); s1 = mh1 & ev2
            if s0.bit_count() > 78 or s1.bit_count() > 78: continue
            r_a = turbo_1and(s0, m8, tries=200)
            if r_a is None: continue
            r_b = turbo_1and(s1, m8, tries=200)
            if r_b is not None:
                print(f"*** JACKPOT FOLD_K -1.00 T!! PRE_FI=({L0},{wA},{wB}) H0={r0} H1=({w2},{r_a},{r_b}) ***", flush=True)
                sys.exit(0)
print(f"Done in {time.time()-t0:.1f}s: hits_h0={hits} out of {len(cands)} cands.", flush=True)
