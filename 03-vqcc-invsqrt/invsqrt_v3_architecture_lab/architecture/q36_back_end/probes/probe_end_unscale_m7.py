# SPDX-License-Identifier: Apache-2.0
"""Probe 3: Synthesize Rank-2 Q2 (and check Rank-1 Q2 / ultra-selective Q1) on council58/skip's
exact 30-bit POST signals (word[0..24] + v[0..2] + reg[0..1], 255 rows for x=1..255).
In skip, POST_Q1 has 132 survivors (69 k=7) and POST_Q2_STUMP costs 3.5 T (incl 0.5 T CCZ).
Finding Rank-2 Q2 immediately cuts END.class from 9.5 T -> 9.0 T (-0.50 T, 0 CCZ in unscale)!
Also checks whether p9 can be compressed or shared!
"""
import os, sys, json, random, time
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from scale import cols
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
    cols_pk = [pack(X[:, j]) for j in range(D)]
    rhs = pack(y)
    basis = {}
    nulls = []
    for j, w in enumerate(cols_pk):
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

def sample_low_weight_on_pos(X_pos, Xp_cols, Xn_cols, D, rng, target_zeros=28):
    n_pos = X_pos.shape[0]
    sub = rng.sample(range(n_pos), target_zeros)
    _, nulls = solve_with_null(X_pos[sub], np.zeros(len(sub), dtype=np.uint8))
    if not nulls:
        return None
    k = len(nulls)
    best = None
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
        score = wn - 5 * wp
        if best is None or score > best[0]:
            best = (score, um, vp, vn, wp, wn)
    return best

def search_dual_q1(X, y_pos, rng, n_u=2000):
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

    pool = []
    seen = set()
    for t in range(n_u):
        tz = 27 if t % 3 == 0 else (28 if t % 3 == 1 else 26)
        res = sample_low_weight_on_pos(X_pos, Xp_cols, Xn_cols, D, rng, target_zeros=tz)
        if res is None:
            continue
        _, um, vp, vn, wp, wn = res
        if wp > 22 or wp == 0 or um in seen:
            continue
        seen.add(um)
        pool.append((wp, wn, um, vp, vn))
    print(f"  Pool size={len(pool)}, min wp={min(x[0] for x in pool)}, max wn={max(x[1] for x in pool)}", flush=True)
    pool.sort(key=lambda x: x[1] - 4 * x[0], reverse=True)
    top_pool = pool[:450]

    best_q1 = []
    for i in range(len(top_pool)):
        wp1, wn1, u_m, vp1, vn1 = top_pool[i]
        for j in range(i + 1, len(top_pool)):
            wp2, wn2, v_m, vp2, vn2 = top_pool[j]
            if (vp1 & vp2) != 0 or wp1 + wp2 > D + 2:
                continue
            su = [k for k in range(n_pos) if (vp1 >> k) & 1]
            sv = [k for k in range(n_pos) if (vp2 >> k) & 1]
            Xm = np.vstack([X_pos[su], X_pos[sv]])
            ym = np.array([1] * len(su) + [0] * len(sv), dtype=np.uint8)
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
                assert np.all(q1[pos_ix] == 1) and int(q1[neg_ix].sum()) == surv
                best_q1.append((surv, best_lam, l0_m, lb_m, wp1, wp2, wn1, wn2))
                best_q1.sort(key=lambda t: t[0])
                best_q1 = best_q1[:30]
    return best_q1

def find_low_error_affine(X, y, rng, n_trials=2500):
    M, D = X.shape
    cols_pk = [pack(X[:, j]) for j in range(D)]
    yt = pack(y)
    best = []
    seen = set()
    for t in range(n_trials):
        k_sub = min(D - 1, M - 1) if t % 2 == 0 else min(D - 3, M - 1)
        sub = rng.sample(range(M), k_sub)
        sol, nulls = solve_with_null(X[sub], y[sub])
        if sol is None:
            continue
        base_v = 0
        m = sol
        while m:
            lsb = m & -m
            base_v ^= cols_pk[lsb.bit_length() - 1]
            m ^= lsb
        nvecs = []
        for nm in nulls:
            vv = 0
            m = nm
            while m:
                lsb = m & -m
                vv ^= cols_pk[lsb.bit_length() - 1]
                m ^= lsb
            nvecs.append(vv)
        kn = len(nulls)
        lim = (1 << kn) if kn <= 6 else 32
        for step in range(lim):
            cm = step if kn <= 6 else rng.getrandbits(kn)
            v = base_v
            lm = sol
            for bi in range(kn):
                if (cm >> bi) & 1:
                    v ^= nvecs[bi]
                    lm ^= nulls[bi]
            err = v ^ yt
            ec = err.bit_count()
            if ec <= 36 and lm not in seen:
                seen.add(lm)
                best.append((ec, lm, err))
    best.sort(key=lambda x: x[0])
    polished = []
    seen2 = set()
    for ec, lm, err in best[:50]:
        improved = True
        while improved:
            improved = False
            for j in range(D):
                ne = err ^ cols_pk[j]
                nec = ne.bit_count()
                if nec < ec:
                    ec, lm, err = nec, lm ^ (1 << j), ne
                    improved = True
        if lm not in seen2:
            seen2.add(lm)
            polished.append((ec, lm, err))
    polished.sort(key=lambda x: x[0])
    return polished[:30]

def find_sparse_cover(X, must_ones, avoid_idx, rng, n_samples=16):
    M, D = X.shape
    sol, nulls = solve_with_null(X[must_ones], np.ones(len(must_ones), dtype=np.uint8))
    if sol is None:
        return []
    X_av = X[avoid_idx]
    av_cols = [pack(X_av[:, j]) for j in range(D)]
    base_v = 0
    m = sol
    while m:
        lsb = m & -m
        base_v ^= av_cols[lsb.bit_length() - 1]
        m ^= lsb
    nvecs = []
    for nm in nulls:
        vv = 0
        m = nm
        while m:
            lsb = m & -m
            vv ^= av_cols[lsb.bit_length() - 1]
            m ^= lsb
        nvecs.append(vv)
    kn = len(nulls)
    if kn <= 11:
        v = base_v
        am = sol
        best_list = [(v.bit_count(), am, v)]
        for step in range(1, 1 << kn):
            bi = (step & -step).bit_length() - 1
            v ^= nvecs[bi]
            am ^= nulls[bi]
            w = v.bit_count()
            if len(best_list) < n_samples or w < best_list[-1][0]:
                best_list.append((w, am, v))
                best_list.sort(key=lambda x: x[0])
                best_list = best_list[:n_samples]
        return best_list
    results = []
    seen = set()
    for _ in range(max(n_samples * 5, 80)):
        r = rng.getrandbits(kn)
        v = base_v
        am = sol
        for bi in range(kn):
            if (r >> bi) & 1:
                v ^= nvecs[bi]
                am ^= nulls[bi]
        w = v.bit_count()
        improved = True
        while improved:
            improved = False
            for bi in range(kn):
                nv = v ^ nvecs[bi]
                nw = nv.bit_count()
                if nw < w:
                    w, v, am = nw, nv, am ^ nulls[bi]
                    improved = True
        if am not in seen:
            seen.add(am)
            results.append((w, am, v))
    results.sort(key=lambda x: x[0])
    return results[:n_samples]

def main():
    t0 = time.time()
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
    h_cor = correction()
    u = 2 * P + h_cor[(P >> 7) + 2048]
    y, r = adjusted(q_in, u, k_route)
    v = q_in - 128
    post = cols(y, 25) + cols(v, 3) + cols(r, 2)
    X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(c, dtype=np.uint8) for c in post])
    yk8 = (k_orig >= 8).astype(np.uint8)
    print(f"POST matrix shape={X.shape}, k>=8 count={int(yk8.sum())}", flush=True)

    rng = random.Random(20261230)
    best_q1 = search_dual_q1(X, yk8, rng, n_u=2500)
    unique_q1 = []
    seen_q = set()
    for item in best_q1:
        surv, la, l0, lb, wp1, wp2, wn1, wn2 = item
        q1 = eval_mask(X, l0) ^ (eval_mask(X, la) & eval_mask(X, lb))
        pk = pack(q1)
        if pk not in seen_q:
            seen_q.add(pk)
            unique_q1.append(item)
    for i, item in enumerate(unique_q1[:10]):
        print(f"  Q1 #{i}: neg_surv={item[0]}/192 (total={63+item[0]}), wp=({item[4]},{item[5]}), wn=({item[6]},{item[7]})", flush=True)

    M_D = X.shape[1]
    found_r2 = None
    for idx, item in enumerate(unique_q1[:8]):
        surv, la, l0, lb, wp1, wp2, wn1, wn2 = item
        q1 = eval_mask(X, l0) ^ (eval_mask(X, la) & eval_mask(X, lb))
        s_ix = np.flatnonzero(q1 == 1)
        Xs = X[s_ix]
        ys = yk8[s_ix]
        low_err = find_low_error_affine(Xs, ys, rng, n_trials=2500)
        print(f"\n  Q1 #{idx} (surv={len(s_ix)}): best |E|={[e[0] for e in low_err[:8]]}", flush=True)

        # Try Rank-2 Q2 = L0_base ^ (A1 & B1) ^ (A2 & B2) with full solve (L0, B1, B2) on all Xs!
        for ec, l0_base, err_bits in low_err[:10]:
            E_idx = [i for i in range(len(s_ix)) if (err_bits >> i) & 1]
            G_idx = [i for i in range(len(s_ix)) if not ((err_bits >> i) & 1)]
            # Also try directly checking if random pairs (A1, A2) covering E solve with (L0_base, B1, B2) = 3*D = 93 vars!
            # Wait: 3*D = 93 vars, and |Xs| = 115..125 -> if A1|A2 covers E and has total support <= 62, (B1, B2) = 62 vars!
            best_act = 999
            for part_t in range(60):
                e_shuf = list(E_idx)
                rng.shuffle(e_shuf)
                sp = len(e_shuf) // 2
                E1, E2 = e_shuf[:sp], e_shuf[sp:]
                c1 = find_sparse_cover(Xs, E1, G_idx + E2, rng, n_samples=4)
                c2 = find_sparse_cover(Xs, E2, G_idx + E1, rng, n_samples=4)
                if not c1 or not c2:
                    continue
                for _, a1m, _ in c1:
                    A1 = eval_mask(Xs, a1m)
                    for _, a2m, _ in c2:
                        A2 = eval_mask(Xs, a2m)
                        act_ix = np.flatnonzero((A1 | A2) == 1)
                        if len(act_ix) < best_act:
                            best_act = len(act_ix)
                        if len(act_ix) > 2 * M_D + 6:
                            continue
                        Xa = Xs[act_ix]
                        A1p = pack(A1[act_ix])
                        A2p = pack(A2[act_ix])
                        ya = pack(ys[act_ix] ^ eval_mask(Xa, l0_base))
                        acols = [pack(Xa[:, j]) for j in range(M_D)]
                        s = solve([A1p & c for c in acols] + [A2p & c for c in acols], ya)
                        if s is not None:
                            b1m = s & ((1 << M_D) - 1)
                            b2m = (s >> M_D) & ((1 << M_D) - 1)
                            q2 = eval_mask(Xs, l0_base) ^ (eval_mask(Xs, a1m) & eval_mask(Xs, b1m)) ^ (eval_mask(Xs, a2m) & eval_mask(Xs, b2m))
                            assert np.array_equal(q2, ys)
                            print(f"    *** JACKPOT!! EXACT RANK-2 Q2 FOUND!! (|E|={ec}, |A1|A2=1|={len(act_ix)}) ***", flush=True)
                            found_r2 = dict(
                                q1=(l0, la, lb),
                                q2=(l0_base, a1m, b1m, a2m, b2m),
                                neg_surv=surv, E_size=ec, active_size=len(act_ix)
                            )
                            break
                    if found_r2:
                        break
                if found_r2:
                    break
            print(f"    L0 |E|={ec:2d}: min |A1|A2=1| = {best_act}", flush=True)
            if found_r2:
                break
        if found_r2:
            break

    out = dict(found_rank2=found_r2, elapsed=time.time() - t0)
    Path(__file__).with_name("probe_end_unscale_m7_out.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Done in", round(time.time() - t0, 2), "s. Rank2 found:", found_r2 is not None, flush=True)

if __name__ == "__main__":
    main()
