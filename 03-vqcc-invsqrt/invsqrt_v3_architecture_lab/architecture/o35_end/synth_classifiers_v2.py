# SPDX-License-Identifier: Apache-2.0
"""Dual (U, V) -> La synthesis of ultra-selective rank-1 Q1 and low-rank Q2 (rank-1, rank-2, 2-prod stump)
for m=6, F1=5, F2=1, j=0 Q35 END.

Key insight: Q1 = L0 ^ (La & Lb) equals 1 on all 63 k>=8 rows iff
  U = ~L0 vanishes on {k>=8 : La=0}  AND  V = ~(L0^Lb) vanishes on {k>=8 : La=1},
i.e., S_U = {x in k>=8 : U(x)=1} and S_V = {x in k>=8 : V(x)=1} are disjoint,
and La = 1 on S_U, La = 0 on S_V!
Whenever |S_U| + |S_V| <= 29, such an affine La ALWAYS exists, giving nontrivial U AND V
that kill BOTH halves of k==7 simultaneously!
"""
import os, sys, json, random, time
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent.parent / "council58"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "engine" / "vendor"))

import numpy as np
import short_end
from logic import factors
from prefix import solve

def pack(arr):
    return int.from_bytes(np.packbits(np.asarray(arr, dtype=np.uint8), bitorder="little"), "little")

def eval_mask(X, mask):
    out = np.zeros(X.shape[0], dtype=np.uint8)
    m = mask
    while m:
        lsb = m & -m
        out ^= X[:, lsb.bit_length() - 1]
        m ^= lsb
    return out

def solve_with_null(X, y):
    M, D = X.shape
    cols = [pack(X[:, j]) for j in range(D)]
    rhs = pack(y)
    basis = {}
    nulls = []
    for j, w in enumerate(cols):
        cm = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, cm)
                break
            bw, bcm = basis[p]
            w ^= bw
            cm ^= bcm
        else:
            nulls.append(cm)
    sol = 0
    z = rhs
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None, None
        bw, bcm = basis[p]
        z ^= bw
        sol ^= bcm
    return sol, nulls

def sample_low_weight_on_pos(X_pos, Xp_cols, Xn_cols, D, rng, target_zeros=27):
    """Find an affine form U that is 0 on >= target_zeros of the 63 pos rows (so |S_U| is small!)."""
    n_pos = X_pos.shape[0]
    sub = rng.sample(range(n_pos), target_zeros)
    # Solve X_pos[sub] @ c = 0 (nullspace)
    _, nulls = solve_with_null(X_pos[sub], np.zeros(len(sub), dtype=np.uint8))
    if not nulls:
        return None, 0, 0
    # Evaluate all nontrivial combinations of nulls (usually dim = D - target_zeros <= 6)
    k = len(nulls)
    best = None
    # Sample or enumerate
    limit = (1 << k) if k <= 8 else 64
    for i in range(1, limit):
        cm = i if k <= 8 else rng.randrange(1, 1 << k)
        um = 0
        for j in range(k):
            if (cm >> j) & 1:
                um ^= nulls[j]
        if um <= 1:
            continue
        vp = 0
        vn = 0
        m = um
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            vp ^= Xp_cols[idx]
            vn ^= Xn_cols[idx]
            m ^= lsb
        wp = vp.bit_count()
        wn = vn.bit_count()
        # Want SMALL wp (ideally <= 16) and LARGE wn!
        score = wn - 5 * wp
        if best is None or score > best[0]:
            best = (score, um, vp, vn, wp, wn)
    return best

def search_dual_q1(X, y_pos, rng, n_u=1500):
    pos_ix = np.flatnonzero(y_pos == 1)
    neg_ix = np.flatnonzero(y_pos == 0)
    X_pos = X[pos_ix]
    X_neg = X[neg_ix]
    D = X.shape[1]
    n_pos = len(pos_ix)
    n_neg = len(neg_ix)
    Xp_cols = [pack(X_pos[:, j]) for j in range(D)]
    Xn_cols = [pack(X_neg[:, j]) for j in range(D)]
    all_n = (1 << n_neg) - 1

    # Pool of low-pos-weight, high-neg-weight affine forms!
    pool = []
    seen = set()
    for t in range(n_u):
        tz = 26 if t % 3 == 0 else (27 if t % 3 == 1 else 25)
        res = sample_low_weight_on_pos(X_pos, Xp_cols, Xn_cols, D, rng, target_zeros=tz)
        if res is None:
            continue
        _, um, vp, vn, wp, wn = res
        if wp > 22 or wp == 0 or um in seen:
            continue
        seen.add(um)
        pool.append((wp, wn, um, vp, vn))
    print(f"  Built pool of {len(pool)} low-pos-weight affine forms (min wp={min(x[0] for x in pool)}, max wn={max(x[1] for x in pool)})", flush=True)

    # Sort by wn - 4*wp
    pool.sort(key=lambda x: x[1] - 4 * x[0], reverse=True)
    top_pool = pool[:400]

    best_q1 = []
    checked = 0
    for i in range(len(top_pool)):
        wp1, wn1, u_m, vp1, vn1 = top_pool[i]
        # Method A: pair with another from top_pool that is disjoint on pos!
        for j in range(i + 1, len(top_pool)):
            wp2, wn2, v_m, vp2, vn2 = top_pool[j]
            if (vp1 & vp2) != 0:
                continue
            if wp1 + wp2 > D + 2:
                continue
            checked += 1
            # Solve La = 1 on S_U, La = 0 on S_V
            su = [k for k in range(n_pos) if (vp1 >> k) & 1]
            sv = [k for k in range(n_pos) if (vp2 >> k) & 1]
            Xm = np.vstack([X_pos[su], X_pos[sv]])
            ym = np.array([1]*len(su) + [0]*len(sv), dtype=np.uint8)
            sol_la, nulls_la = solve_with_null(Xm, ym)
            if sol_la is None:
                continue
            # Try combinations of nulls_la to maximize kills: (~La & U) | (La & V)
            # Kill mask on neg = ((all_n ^ vla) & vn1) | (vla & vn2)
            # Note: where vn1 & vn2 == 1, ALWAYS killed regardless of La!
            # Where vn1 & ~vn2 == 1, killed iff La == 0. Where ~vn1 & vn2 == 1, killed iff La == 1.
            k = len(nulls_la)
            base_la = 0
            m = sol_la
            while m:
                lsb = m & -m
                base_la ^= Xn_cols[lsb.bit_length() - 1]
                m ^= lsb
            n_la_vecs = []
            for nm in nulls_la:
                vv = 0
                m = nm
                while m:
                    lsb = m & -m
                    vv ^= Xn_cols[lsb.bit_length() - 1]
                    m ^= lsb
                n_la_vecs.append(vv)

            best_kills = -1
            best_lam = sol_la
            lim = (1 << k) if k <= 10 else 256
            for step in range(lim):
                cm = step if k <= 10 else rng.getrandbits(k)
                vla = base_la
                lam = sol_la
                for bi in range(k):
                    if (cm >> bi) & 1:
                        vla ^= n_la_vecs[bi]
                        lam ^= nulls_la[bi]
                kills = (((all_n ^ vla) & vn1) | (vla & vn2)).bit_count()
                if kills > best_kills:
                    best_kills = kills
                    best_lam = lam
            surv = n_neg - best_kills
            if len(best_q1) < 30 or surv < best_q1[-1][0]:
                l0_m = u_m ^ 1
                l1_m = v_m ^ 1
                lb_m = l0_m ^ l1_m
                q1 = eval_mask(X, l0_m) ^ (eval_mask(X, best_lam) & eval_mask(X, lb_m))
                assert np.all(q1[pos_ix] == 1)
                assert int(q1[neg_ix].sum()) == surv
                best_q1.append((surv, best_lam, l0_m, lb_m, wp1, wp2, wn1, wn2))
                best_q1.sort(key=lambda t: t[0])
                best_q1 = best_q1[:30]

    # Method B: For top 80 U's, directly find V in Null(S_U) with small wp2 and high wn2!
    for i in range(min(120, len(top_pool))):
        wp1, wn1, u_m, vp1, vn1 = top_pool[i]
        su = [k for k in range(n_pos) if (vp1 >> k) & 1]
        not_su = [k for k in range(n_pos) if not ((vp1 >> k) & 1)]
        for _ in range(40):
            # Force V = 0 on ALL of su PLUS (27 - wp1) random rows of not_su!
            extra = max(0, min(len(not_su), 27 - wp1))
            zeros_idx = su + rng.sample(not_su, extra)
            _, nulls_v = solve_with_null(X_pos[zeros_idx], np.zeros(len(zeros_idx), dtype=np.uint8))
            if not nulls_v:
                continue
            kv = len(nulls_v)
            for step in range(1, min(1 << kv, 32)):
                cm = step if kv <= 5 else rng.randrange(1, 1 << kv)
                v_m = 0
                for bi in range(kv):
                    if (cm >> bi) & 1:
                        v_m ^= nulls_v[bi]
                if v_m <= 1:
                    continue
                vp2 = 0
                vn2 = 0
                m = v_m
                while m:
                    lsb = m & -m
                    idx = lsb.bit_length() - 1
                    vp2 ^= Xp_cols[idx]
                    vn2 ^= Xn_cols[idx]
                    m ^= lsb
                assert (vp1 & vp2) == 0
                wp2 = vp2.bit_count()
                if wp2 == 0 or wp1 + wp2 > D + 1:
                    continue
                # Quick upper bound on kills: (vn1 | vn2).bit_count()
                if n_neg - (vn1 | vn2).bit_count() >= (best_q1[-1][0] if len(best_q1) >= 30 else 192):
                    continue
                sv = [k for k in range(n_pos) if (vp2 >> k) & 1]
                Xm = np.vstack([X_pos[su], X_pos[sv]])
                ym = np.array([1]*len(su) + [0]*len(sv), dtype=np.uint8)
                sol_la, nulls_la = solve_with_null(Xm, ym)
                if sol_la is None:
                    continue
                k = len(nulls_la)
                base_la = 0
                m = sol_la
                while m:
                    lsb = m & -m
                    base_la ^= Xn_cols[lsb.bit_length() - 1]
                    m ^= lsb
                n_la_vecs = []
                for nm in nulls_la:
                    vv = 0
                    m = nm
                    while m:
                        lsb = m & -m
                        vv ^= Xn_cols[lsb.bit_length() - 1]
                        m ^= lsb
                    n_la_vecs.append(vv)
                best_kills = -1
                best_lam = sol_la
                lim = (1 << k) if k <= 8 else 64
                for s2 in range(lim):
                    cm2 = s2 if k <= 8 else rng.getrandbits(k)
                    vla = base_la
                    lam = sol_la
                    for bi in range(k):
                        if (cm2 >> bi) & 1:
                            vla ^= n_la_vecs[bi]
                            lam ^= nulls_la[bi]
                    kills = (((all_n ^ vla) & vn1) | (vla & vn2)).bit_count()
                    if kills > best_kills:
                        best_kills = kills
                        best_lam = lam
                surv = n_neg - best_kills
                if len(best_q1) < 30 or surv < best_q1[-1][0]:
                    l0_m = u_m ^ 1
                    l1_m = v_m ^ 1
                    lb_m = l0_m ^ l1_m
                    q1 = eval_mask(X, l0_m) ^ (eval_mask(X, best_lam) & eval_mask(X, lb_m))
                    assert np.all(q1[pos_ix] == 1)
                    assert int(q1[neg_ix].sum()) == surv
                    best_q1.append((surv, best_lam, l0_m, lb_m, wp1, wp2, wn1, vn2.bit_count()))
                    best_q1.sort(key=lambda t: t[0])
                    best_q1 = best_q1[:30]

    print(f"  Method A checked {checked} disjoint pairs + Method B direct search.", flush=True)
    return best_q1

def try_rank1_q2(X_sub, y_sub, rng, n_trials=4000):
    M, D = X_sub.shape
    cols = [pack(X_sub[:, j]) for j in range(D)]
    yt = pack(y_sub)
    one = (1 << M) - 1
    for t in range(n_trials):
        w = rng.getrandbits(D)
        if w <= 1: continue
        L = 0
        m = w
        while m:
            lsb = m & -m
            L ^= cols[lsb.bit_length() - 1]
            m ^= lsb
        c1 = L.bit_count()
        c0 = M - c1
        if c0 > 45 or c1 > 45: continue
        L0_mask = one ^ L
        b0 = solve([c & L0_mask for c in cols], yt & L0_mask)
        if b0 is None: continue
        b1 = solve([c & L for c in cols], yt & L)
        if b1 is None: continue
        return (w, b0, b0 ^ b1, t + 1)
    return None

def try_rank2_q2(X_sub, y_sub, rng, n_trials=5000):
    M, D = X_sub.shape
    cols = [pack(X_sub[:, j]) for j in range(D)]
    yt = pack(y_sub)
    for t in range(n_trials):
        a1 = rng.getrandbits(D)
        a2 = rng.getrandbits(D)
        if a1 <= 1 or a2 <= 1 or a1 == a2 or (a1 ^ a2) == 1:
            continue
        A1 = 0
        m = a1
        while m:
            lsb = m & -m
            A1 ^= cols[lsb.bit_length() - 1]
            m ^= lsb
        A2 = 0
        m = a2
        while m:
            lsb = m & -m
            A2 ^= cols[lsb.bit_length() - 1]
            m ^= lsb
        sys_cols = cols + [A1 & c for c in cols] + [A2 & c for c in cols]
        s = solve(sys_cols, yt)
        if s is not None:
            l0_m = s & ((1 << D) - 1)
            b1_m = (s >> D) & ((1 << D) - 1)
            b2_m = (s >> (2 * D)) & ((1 << D) - 1)
            q2 = eval_mask(X_sub, l0_m) ^ (eval_mask(X_sub, a1) & eval_mask(X_sub, b1_m)) ^ (eval_mask(X_sub, a2) & eval_mask(X_sub, b2_m))
            assert np.array_equal(q2, y_sub)
            return dict(L0=l0_m, A1=a1, B1=b1_m, A2=a2, B2=b2_m, trial=t+1)
    return None

def try_stump_q2(X_sub, y_sub, rng, n_trials=3000):
    """Q2 = L0_base ^ (w & (L0 ^ (La & Lb)))"""
    M, D = X_sub.shape
    cols = [pack(X_sub[:, j]) for j in range(D)]
    yt = pack(y_sub)
    one = (1 << M) - 1
    for t in range(n_trials):
        # Force w=1 on 28 random rows -> fewer rows with w=0 (likely <= 30 -> affine fit succeeds!)
        if t % 4 != 3:
            sub = rng.sample(range(M), min(27, M))
            sol_w, nulls_w = solve_with_null(X_sub[sub], np.ones(len(sub), dtype=np.uint8))
            if sol_w is None: continue
            wm = sol_w
            for nm in nulls_w:
                if rng.getrandbits(1): wm ^= nm
        else:
            wm = rng.getrandbits(D)
        if wm <= 1: continue
        W = 0
        m = wm
        while m:
            lsb = m & -m
            W ^= cols[lsb.bit_length() - 1]
            m ^= lsb
        W0 = one ^ W
        c0 = W0.bit_count()
        c1 = M - c0
        # We want BOTH c0 <= 32 (so affine L0_base fits W0!) AND c1 <= 68 (so rank-1 fits W1!)
        if c0 < 15 or c0 > 38 or c1 > 75:
            continue
        b_base = solve([c & W0 for c in cols], yt & W0)
        if b_base is None:
            continue
        w_ix = [i for i in range(M) if (W >> i) & 1]
        y_res = y_sub[w_ix] ^ eval_mask(X_sub[w_ix], b_base)
        res = try_rank1_q2(X_sub[w_ix], y_res, rng, n_trials=600)
        if res is not None:
            la_m, l0_m, lb_m, sub_t = res
            q2 = eval_mask(X_sub, b_base) ^ (
                eval_mask(X_sub, wm) & (eval_mask(X_sub, l0_m) ^ (eval_mask(X_sub, la_m) & eval_mask(X_sub, lb_m)))
            )
            assert np.array_equal(q2, y_sub)
            return dict(L0_base=b_base, w=wm, L0=l0_m, La=la_m, Lb=lb_m, trial=t+1, sub_trial=sub_t, w0_rows=c0, w1_rows=c1)
    return None

def try_rank3_q2(X_sub, y_sub, rng, n_trials=1000):
    M, D = X_sub.shape
    cols = [pack(X_sub[:, j]) for j in range(D)]
    yt = pack(y_sub)
    for t in range(n_trials):
        ams = [rng.getrandbits(D) for _ in range(3)]
        As = []
        for am in ams:
            A = 0
            m = am
            while m:
                lsb = m & -m
                A ^= cols[lsb.bit_length() - 1]
                m ^= lsb
            As.append(A)
        sys_cols = cols + [A & c for A in As for c in cols]
        s = solve(sys_cols, yt)
        if s is not None:
            l0_m = s & ((1 << D) - 1)
            Bs = [(s >> ((1 + i) * D)) & ((1 << D) - 1) for i in range(3)]
            q2 = eval_mask(X_sub, l0_m)
            for am, bm in zip(ams, Bs):
                q2 ^= eval_mask(X_sub, am) & eval_mask(X_sub, bm)
            assert np.array_equal(q2, y_sub)
            return dict(L0=l0_m, As=ams, Bs=Bs, trial=t+1)
    return None

def main():
    t0 = time.time()
    cfg = json.loads((ROOT / "body_select0.json").read_text())
    u, v, k, y, r = short_end.data(cfg, slice(0, 255))
    post_cols = [(w >> b) & 1 for w, n in [(y, 25), (v, 2), (r, 2)] for b in range(n)]
    X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(c, dtype=np.uint8) for c in post_cols])
    yk8 = (k >= 8).astype(np.uint8)
    rng = random.Random(20261230)

    print("=== Dual (U, V) -> La search for rank-1 Q1 on POST (29 bits, 255 rows) ===", flush=True)
    best_q1 = search_dual_q1(X, yk8, rng, n_u=1200)
    for idx, item in enumerate(best_q1[:12]):
        surv, la, l0, lb, wp1, wp2, wn1, wn2 = item
        print(f"  Q1 #{idx:2d}: neg_surv={surv:3d}/192 (total_surv={63+surv:3d}), wp=({wp1:2d},{wp2:2d}), wn=({wn1:3d},{wn2:3d})", flush=True)

    print("\n=== Fitting Q2 (rank-1, rank-2, 2-prod stump, rank-3) on top Q1 survivors ===", flush=True)
    sols = {}
    for idx, item in enumerate(best_q1[:10]):
        surv, la, l0, lb, wp1, wp2, wn1, wn2 = item
        q1 = eval_mask(X, l0) ^ (eval_mask(X, la) & eval_mask(X, lb))
        s_ix = np.flatnonzero(q1 == 1)
        Xs = X[s_ix]
        ys = yk8[s_ix]
        print(f"  Q1 #{idx} (total_surv={len(s_ix)}, neg_surv={surv}):", flush=True)
        if "rank1" not in sols and len(s_ix) <= 105:
            r1 = try_rank1_q2(Xs, ys, rng, n_trials=4000)
            if r1:
                print(f"    *** FOUND RANK-1 Q2 in {r1[3]} trials! ***", flush=True)
                sols["rank1"] = dict(q1=dict(L0=l0, La=la, Lb=lb, neg_surv=surv), q2=dict(La=r1[0], L0=r1[1], Lb=r1[2], trial=r1[3]))
        if "rank2" not in sols:
            r2 = try_rank2_q2(Xs, ys, rng, n_trials=4000)
            if r2:
                print(f"    *** FOUND RANK-2 Q2 in {r2['trial']} trials! ***", flush=True)
                sols["rank2"] = dict(q1=dict(L0=l0, La=la, Lb=lb, neg_surv=surv), q2=r2)
        if "stump" not in sols:
            st = try_stump_q2(Xs, ys, rng, n_trials=2000)
            if st:
                print(f"    *** FOUND 2-PROD STUMP Q2 in {st['trial']} trials! (w0={st['w0_rows']}, w1={st['w1_rows']}) ***", flush=True)
                sols["stump"] = dict(q1=dict(L0=l0, La=la, Lb=lb, neg_surv=surv), q2=st)
        if "rank3" not in sols and idx == 0:
            r3 = try_rank3_q2(Xs, ys, rng, n_trials=500)
            if r3:
                print(f"    *** FOUND RANK-3 Q2 in {r3['trial']} trials! ***", flush=True)
                sols["rank3"] = dict(q1=dict(L0=l0, La=la, Lb=lb, neg_surv=surv), q2=r3)

    sols["elapsed"] = time.time() - t0
    sols["top_q1_neg_surv"] = [x[0] for x in best_q1[:15]]
    Path(__file__).with_name("synth_classifiers_v2_out.json").write_text(json.dumps(sols, indent=2) + "\n")
    print("Finished in", round(time.time() - t0, 2), "s. Found:", [k for k in sols if k in ("rank1", "rank2", "stump", "rank3")], flush=True)

if __name__ == "__main__":
    main()
