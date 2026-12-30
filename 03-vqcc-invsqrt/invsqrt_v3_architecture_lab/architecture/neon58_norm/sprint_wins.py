"""Sprint search for our highest-value concrete wins across NORM, FOLD_K, and END.class:
1. FOLD_K reverse (-1.0 T): PRE_FI with nullspace minimization -> affine PRE_NINE (or rank-1 PRE_EIGHT)!
2. END.class (-1.5 T): POST_Q1 (non-constant!) -> minimal k=7 hits -> rank-1 POST_Q2!
3. NORM Forward shift (-1.0 to -2.0 T): Test L=10, K=9 <= 14 with CaDiCaL195 seeded by sparse Stage 0!
4. NORM Reverse (-0.50 to -2.75 T): Search mod-2 splitters + L=6/L=5 routes in span(U) for extra zero-T HMR records!
"""
import sys, time, random, json
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')
import numpy as np
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from scale import low_carries, _pack, _mask_eval
from rare import cols
from prefix import solve

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = adjusted(q_in, u, k_route)
v = q_in - 128

pre_base = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
pre = pre_base + low_carries(pre_base)
post = cols(y, 25) + cols(v, 3) + cols(r, 2)
X_pre = np.column_stack([np.ones(255, dtype=np.int64)] + pre)    # 255 x 29
X_post = np.column_stack([np.ones(255, dtype=np.int64)] + post)  # 255 x 31

def eval_pk(vec, cols_pk):
    res = 0; mm = vec
    while mm:
        lsb = mm & -mm
        res ^= cols_pk[lsb.bit_length() - 1]
        mm ^= lsb
    return res

def solve_with_nulls(M_mat, rhs):
    R, C = M_mat.shape
    pivs = {}
    for r_i in range(R):
        vv = sum((1 << c) for c in range(C) if M_mat[r_i, c]) | (int(rhs[r_i]) << C)
        while vv & ((1 << C) - 1):
            p = (vv & ((1 << C) - 1)).bit_length() - 1
            if p not in pivs: pivs[p] = vv; break
            vv ^= pivs[p]
        else:
            if vv >> C: return None, []
    for p in sorted(pivs):
        for q in pivs:
            if q != p and (pivs[q] >> p) & 1: pivs[q] ^= pivs[p]
    free_c = [c for c in range(C) if c not in pivs]
    part = sum((1 << p) for p, vv in pivs.items() if (vv >> C) & 1)
    nulls = [(1 << fc) | sum((1 << p) for p, vv in pivs.items() if (vv >> fc) & 1) for fc in free_c]
    return part, nulls

# ==============================================================================
# PART 1: Check FOLD_K PRE_FI -> affine L_9 on fi==0 (and check PRE_EIGHT stump on fi==1!)
# ==============================================================================
print("=== PART 1: FOLD_K PRE_FI -> affine PRE_NINE check ===", flush=True)
pos_hi = np.flatnonzero(k_orig >= 8)
pos_7 = np.flatnonzero(k_orig == 7)
pos_9 = np.flatnonzero(k_orig == 9)
pos_8 = np.flatnonzero(k_orig == 8)
c_hi_pre = [_pack(X_pre[pos_hi, j]) for j in range(29)]
c_7_pre = [_pack(X_pre[pos_7, j]) for j in range(29)]
one_hi, xx_hi = c_hi_pre[0], c_hi_pre[1:]
one_7, xx_7 = c_7_pre[0], c_7_pre[1:]
z_hi = _pack((k_orig[pos_hi] == 8).astype(int))

rng = random.Random(1234)
best_fi0 = []
t0 = time.time()
for tr in range(50000):
    w = rng.getrandbits(28)
    if not w: continue
    L_hi = eval_pk(w, xx_hi)
    b0 = solve([one_hi ^ L_hi] + [vi & (one_hi ^ L_hi) for vi in xx_hi], z_hi & (one_hi ^ L_hi))
    if b0 is None: continue
    b1 = solve([L_hi] + [vi & L_hi for vi in xx_hi], z_hi & L_hi)
    if b1 is None: continue
    L_7 = eval_pk(w, xx_7)
    fi_7 = (eval_pk(b0, c_7_pre) & (one_7 ^ L_7)) | (eval_pk(b1, c_7_pre) & L_7)
    c0_7 = 192 - fi_7.bit_count()
    if c0_7 <= 42:
        # Check if k==9 is AFFINE on fi==0!
        fi_all = _mask_eval(X_pre, b0) ^ (_mask_eval(X_pre, w << 1) & _mask_eval(X_pre, b0 ^ b1))
        idx0 = np.flatnonzero(fi_all == 0)
        c_pk0 = [_pack(X_pre[idx0, j]) for j in range(29)]
        sol_L9 = solve(c_pk0, _pack((k_orig[idx0] == 9).astype(int)))
        best_fi0.append((c0_7, sol_L9 is not None, b0, w << 1, b0 ^ b1, sol_L9))
        if sol_L9 is not None:
            print(f"  *** FOUND AFFINE PRE_NINE! c0_7={c0_7} (total fi==0 rows={len(idx0)})! fi=({b0},{w<<1},{b0^b1}) L9={sol_L9} ***", flush=True)
            break
best_fi0.sort()
print(f"  Part 1 done in {time.time()-t0:.2f}s, best c0_7={[b[:2] for b in best_fi0[:5]]}", flush=True)

# ==============================================================================
# PART 2: END POST_Q1 (30 vars, non-constant!) minimizing k=7 hits on q1==1!
# ==============================================================================
print("\n=== PART 2: END POST_Q1 (non-constant) -> minimal k=7 hits ===", flush=True)
# Note: POST_Q1 = 1 on all 63 pos_hi rows means on {A==0}, L0 == 1 (non-trivial if L0 != 1, i.e., in nullspace of {pos_hi, A==0} + 1!)
# So we need {pos_hi, A==0} to have <= 29 rows (nullspace dim >= 2) AND {pos_hi, A==1} to have <= 34 rows (or vice versa)!
c_hi_p = [_pack(X_post[pos_hi, j]) for j in range(31)]
c_7_p = [_pack(X_post[pos_7, j]) for j in range(31)]
one_7p = c_7_p[0]
best_q1 = []
t0 = time.time()
for tr in range(15000):
    w = rng.getrandbits(30)
    if not w: continue
    L_hi = eval_pk(w << 1, c_hi_p)
    c1 = L_hi.bit_count(); c0 = 63 - c1
    if c0 > 29 and c1 > 29: continue
    idx0 = [pos_hi[i] for i in range(63) if not ((L_hi >> i) & 1)]
    idx1 = [pos_hi[i] for i in range(63) if (L_hi >> i) & 1]
    # Solve L0 == 1 on idx0 (note: part is 1, nulls are vectors == 0 on idx0!)
    _, n0 = solve_with_nulls(X_post[idx0], np.zeros(len(idx0), dtype=int))
    _, n1 = solve_with_nulls(X_post[idx1], np.zeros(len(idx1), dtype=int))
    if not n0 and not n1: continue
    L_7 = eval_pk(w << 1, c_7_p)
    notL_7 = one_7p ^ L_7
    # Best non-zero l0 = 1 ^ combo(n0) on notL_7
    l0 = 1; w0 = notL_7.bit_count()
    for nv in n0:
        cand = l0 ^ nv
        wt = (eval_pk(cand, c_7_p) & notL_7).bit_count()
        if wt < w0: l0 = cand; w0 = wt
    l1 = 1; w1 = L_7.bit_count()
    for nv in n1:
        cand = l1 ^ nv
        wt = (eval_pk(cand, c_7_p) & L_7).bit_count()
        if wt < w1: l1 = cand; w1 = wt
    tot7 = w0 + w1
    if tot7 <= 80:
        best_q1.append((tot7, l0, w << 1, l0 ^ l1))
best_q1.sort()
print(f"  Part 2 done in {time.time()-t0:.2f}s, found {len(best_q1)} with <=80 k7 hits; best={[b[0] for b in best_q1[:8]]}", flush=True)
if best_q1:
    # Check rank-1 POST_Q2 on top candidates!
    for tot7, l0, a, b in best_q1[:3]:
        q1v = _mask_eval(X_post, l0) ^ (_mask_eval(X_post, a) & _mask_eval(X_post, b))
        assert np.all(q1v[pos_hi] == 1)
        idx1 = np.flatnonzero(q1v == 1)
        c_pk = [_pack(X_post[idx1, j]) for j in range(31)]
        one_s, xx_s = c_pk[0], c_pk[1:]
        z_s = _pack((k_orig[idx1] >= 8).astype(int))
        found_q2 = None
        for tr2 in range(15000):
            w2 = rng.getrandbits(30)
            if not w2: continue
            L2 = eval_pk(w2, xx_s)
            b0 = solve([one_s ^ L2] + [vi & (one_s ^ L2) for vi in xx_s], z_s & (one_s ^ L2))
            if b0 is None: continue
            b1 = solve([L2] + [vi & L2 for vi in xx_s], z_s & L2)
            if b1 is None: continue
            found_q2 = (tr2 + 1, b0, w2 << 1, b0 ^ b1)
            break
        print(f"    tot7={tot7} (rows={len(idx1)}): rank1 Q2 = {found_q2}", flush=True)
        if found_q2:
            print(f"    *** JACKPOT END.class (-1.5 T)!! ***", flush=True)
            with open('architecture/neon58_norm/end_win.json', 'w') as f:
                json.dump({'POST_Q1': [l0, a, b], 'POST_Q2_R1': list(found_q2), 'tot7': tot7}, f, indent=2)
            break

# ==============================================================================
# PART 3: NORM Forward Shift L=10, K=9 <= 14 (seeded sparse Stage 0, CaDiCaL195!)
# ==============================================================================
print("\n=== PART 3: Seeded CaDiCaL195 for L=10, K=9 <= 14 (and L=9, K=8 <= 12) ===", flush=True)
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

def solve_seeded(L, K, D, max_sw, fixed_s0, conf_budget=80000):
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P = len(pairs); pair_id = {p: i for i, p in enumerate(pairs)}
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    y = [[new_v() for _ in range(P)] for _ in range(D)]
    clauses = []
    # Fix stage 0 edges to exactly fixed_s0!
    fset = set(pair_id[p] for p in fixed_s0)
    for p in range(P):
        clauses.append([y[0][p]] if p in fset else [-y[0][p]])
    for s in range(1, D):
        for w in range(L):
            inc = [y[s][pair_id[(min(w, u), max(w, u))]] for u in range(L) if u != w]
            for a_i in range(len(inc)):
                for b_i in range(a_i + 1, len(inc)):
                    clauses.append([-inc[a_i], -inc[b_i]])
    rem_y = [y[s][p] for s in range(1, D) for p in range(P)]
    ce = CardEnc.atmost(lits=rem_y, bound=max_sw - len(fixed_s0), top_id=nv, encoding=EncType.seqcounter)
    nv = max(nv, ce.nv); clauses.extend(ce.clauses)
    act = {}
    for k in range(1, K + 1):
        act[k] = [[new_v() for _ in range(P)] for _ in range(D)]
        for s in range(D):
            for p in range(P):
                clauses.append([-act[k][s][p], y[s][p]])
        for i in range(L - k):
            pos = [[None]*L for _ in range(D + 1)]
            for w in range(L):
                pos[0][w] = (w == i); pos[D][w] = (w == i + k)
            for s in range(1, D):
                for w in range(L): pos[s][w] = new_v()
                clauses.append(list(pos[s]))
                for a_i in range(L):
                    for b_i in range(a_i + 1, L): clauses.append([-pos[s][a_i], -pos[s][b_i]])
            for s in range(D):
                for w in range(L):
                    pc = pos[s][w]
                    if pc is False: continue
                    touch = []
                    for u in range(L):
                        if u == w: continue
                        av = act[k][s][pair_id[(min(w, u), max(w, u))]]
                        touch.append(av)
                        pn = pos[s + 1][u]
                        if pn is True: continue
                        elif pn is False: clauses.append([-av] if pc is True else [-pc, -av])
                        else: clauses.append([-av, pn] if pc is True else [-pc, -av, pn])
                    ps = pos[s + 1][w]
                    if ps is True: continue
                    elif ps is False: clauses.append(list(touch) if pc is True else [-pc] + touch)
                    else: clauses.append([ps] + touch if pc is True else [-pc, ps] + touch)
    t0 = time.time()
    with Solver(name='cadical195', bootstrap_with=clauses) as slv:
        slv.conf_budget(conf_budget)
        res = slv.solve_limited()
        dt = time.time() - t0
        if res is True:
            m = set(slv.get_model())
            sws = [(s, a, b, sum((1<<k) for k in range(1, K+1) if act[k][s][p] in m))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in m]
            sws = [z for z in sws if z[3]]
            for k in range(K + 1):
                st = list(range(L - k)) + [None]*k
                for _, a, b, km in sws:
                    if (km >> k) & 1: st[a], st[b] = st[b], st[a]
                assert st == [None]*k + list(range(L - k))
            return "SAT", dt, len(sws), sws
        return ("UNSAT" if res is False else "TIMEOUT"), dt, None, None

# Test L=9 K=8 <= 12 (vs 13) with Stage 0 = [(0,8)] or [(0,6),(2,4)]!
for label, L, K, D, bnd, s0 in [
    ("L9_K8_D4_b12_s0a", 9, 8, 4, 12, [(0, 6), (2, 4)]),
    ("L9_K8_D4_b12_s0b", 9, 8, 4, 12, [(0, 8), (1, 7)]),
    ("L10_K9_D5_b14_s0a", 10, 9, 5, 14, [(0, 8), (1, 9)]),
    ("L10_K9_D5_b14_s0b", 10, 9, 5, 14, [(0, 6), (2, 4), (1, 7)]),
]:
    st, dt, cnt, sws = solve_seeded(L, K, D, bnd, s0, conf_budget=60000)
    print(f"  {label}: {st} ({dt:.2f}s) cnt={cnt}", flush=True)
    if sws:
        print("    sws:", [(s, a, b, bin(m)) for s, a, b, m in sws], flush=True)
        with open(f'architecture/neon58_norm/{label}.json', 'w') as f:
            json.dump({'L': L, 'K': K, 'count': cnt, 'sws': sws}, f, indent=2)
