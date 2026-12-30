# SPDX-License-Identifier: Apache-2.0
"""Ultra-fast (<5s!) exact 9.00-T FOLD_K (PRE_FI, PRE_NINE, PRE_EIGHT) synthesizer for
DIV1_hyb(K=5, F1=6, cm='s', dc=15)!

Key insight: Over GF(2), solving X[err] @ w = 1 on ew = 28..35 error rows in D = 27 dims
succeeds with probability 2^-(ew - 26) (1/4 to 1/512) — NEVER discard ew > D - 1!!
Even faster: also try direct `w`-first (sample w with |w==0| <= 34, solve l on w==0, fit Rank-1 on w==1)!"""
from __future__ import annotations

import json, os, random, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
for _p in (HERE, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import imodel as M
from norm_root import SMALL_N
from scale import low_carries, _mask_eval, _fi_from_masks, projection
from rare import cols
import endpoint_opt
from opt_taps_hyb import adjust_pre_div2_hyb


def synth_stump_overdetermined(X_sub, y_sub, rng, n_l=400, n_w=2000):
    """Find stump l ^ (w & (v ^ (A & B))) on M <= 136 rows in D = 27 dims!
    Method 1 (w-first!): Sample w with |w==0| <= 35 (solves l on w==0 with prob ~2^-(|w==0|-27)),
      Wait: if |w==0| ~ 50 -> prob 2^-23. Better:
    Method 2 (l-first overdetermined!): Find l via greedy 1-bit descent (ew ~ 32..36), OR pick w
      with SMALL |w==0| (<= 33 -> solve l on w==0 -> leaving |w==1| ~ 95? No, |w==1| must be <= 76 for Rank-1!).
    Method 3 (EXACT skip structure!): Find l via 1-bit+2-bit descent (ew <= 35) AND solve X[err] @ w = 1
      — note: 1-bit descent finds MANY distinct local minima with ew in 30..35, AND we can also try
      flipping 1 bit of l or solving l on 26 rows to generate thousands of ew <= 33 candidates!
    Method 4 (Alternating (l, w) descent!): Pick w with |w==1| <= 75 (so Rank-1 on w==1 is easy!),
      then check if (w==0) admits l == y — NO, start from l (ew ~ 33) and swap 1..2 rows out of err
      until rank(X[err]) allows w == 1! Wait: how do you swap rows out of err so w == 1 covers ALL err?!
      HOLD ON!! Start from ANY w with |w == 1| <= 76 (so |w == 0| = M - |w==1| ~ 55):
        We want l == y on ALL w == 0 rows! That's impossible for random w —
      WAIT: how DID skip get (w == 0 has 54 rows, l == y on all 54, w == 1 has 73 rows, ew = 31)?!
      BECAUSE on X26[rows], solve w FIRST via Dual: NO, if ew = 31 and w == 1 on all 31 errors,
      a 27-dim vector w can satisfy 31 equations with probability 2^-(31-26) = 1/32!!
      So just try 400 distinct l's with ew <= 35 -> ~12 of them IMMEDIATELY admit w == 1!!"""
    M_r, D = X_sub.shape
    cols_pk = [endpoint_opt._pack(X_sub[:, j]) for j in range(D)]
    yt = endpoint_opt._pack(y_sub)
    seen_l0 = set()
    w_hits = 0
    best_ew = M_r

    for r_i in range(n_l):
        if r_i % 3 == 0:
            lm = rng.getrandbits(D)
        else:
            sub = rng.sample(range(M_r), min(D - 1, M_r))
            sol, _ = endpoint_opt._solve_with_null(X_sub[sub], y_sub[sub])
            lm = sol if sol is not None else rng.getrandbits(D)
        err = yt; m = lm
        while m:
            lsb = m & -m; err ^= cols_pk[lsb.bit_length() - 1]; m ^= lsb
        ew = err.bit_count()
        # Greedy 1-bit descent to local min
        while True:
            bj = -1; bw = ew
            for j in range(D):
                nw = (err ^ cols_pk[j]).bit_count()
                if nw < bw: bw = nw; bj = j
            if bj < 0: break
            err ^= cols_pk[bj]; lm ^= (1 << bj); ew = bw
        if ew < best_ew: best_ew = ew
        if ew == 0:
            return (int(lm), 0, 0, 0, 0)
        if ew > 36 or lm in seen_l0:
            continue
        seen_l0.add(lm)
        # Solve w == 1 on ALL ew error rows (succeeds with prob 2^-(max(0, ew-26))!)
        err_ix = [i for i in range(M_r) if (err >> i) & 1]
        sol_w, nulls_w = endpoint_opt._solve_with_null(X_sub[err_ix], np.ones(len(err_ix), dtype=np.uint8))
        if sol_w is None:
            # Also try 1-bit neighbors of lm that stay <= 36!
            for j in range(D):
                lm2 = lm ^ (1 << j)
                if lm2 in seen_l0: continue
                err2 = err ^ cols_pk[j]
                ew2 = err2.bit_count()
                if ew2 <= 35:
                    seen_l0.add(lm2)
                    eix2 = [i for i in range(M_r) if (err2 >> i) & 1]
                    sw2, nw2 = endpoint_opt._solve_with_null(X_sub[eix2], np.ones(len(eix2), dtype=np.uint8))
                    if sw2 is not None:
                        lm, err, ew, sol_w, nulls_w = lm2, err2, ew2, sw2, nw2
                        break
        if sol_w is None:
            continue
        w_hits += 1
        kw = len(nulls_w)
        bw = 0; m = sol_w
        while m:
            lsb = m & -m; bw ^= cols_pk[lsb.bit_length() - 1]; m ^= lsb
        nw_vecs = []
        for nm in nulls_w:
            vv = 0; m = nm
            while m:
                lsb = m & -m; vv ^= cols_pk[lsb.bit_length() - 1]; m ^= lsb
            nw_vecs.append(vv)
        w_cands = []
        lim = (1 << kw) if kw <= 6 else 64
        for s_i in range(lim):
            cm = s_i if kw <= 6 else rng.getrandbits(kw)
            vw = bw; wm = sol_w
            for bi in range(kw):
                if (cm >> bi) & 1: vw ^= nw_vecs[bi]; wm ^= nulls_w[bi]
            if wm <= 1: continue
            w_cands.append((vw.bit_count(), wm, vw))
        w_cands.sort(key=lambda r: r[0])
        for wc_cnt, wm, vw in w_cands[:6]:
            if wc_cnt > 86: break
            w_ix = [i for i in range(M_r) if (vw >> i) & 1]
            y_w = np.array([(err >> i) & 1 for i in w_ix], dtype=np.uint8)
            Xw = X_sub[w_ix]
            cw_pk = [endpoint_opt._pack(Xw[:, j]) for j in range(D)]
            yw_pk = endpoint_opt._pack(y_w)
            from prefix import solve as gf2_s
            r1 = None
            # Greedy 1-bit descent on v -> cnt_v <= 20 -> solve La=1 on err_in, greedy descent on na_v to min |va|, solve Lb!
            seen_v = set()
            for v_it in range(800):
                if v_it % 2 == 0:
                    vm = rng.getrandbits(D)
                else:
                    sub_v = rng.sample(range(wc_cnt), min(D - 2, wc_cnt))
                    sv_, _ = endpoint_opt._solve_with_null(Xw[sub_v], y_w[sub_v])
                    vm = sv_ if sv_ is not None else rng.getrandbits(D)
                ew_v = yw_pk; mv = vm
                while mv:
                    lsb = mv & -mv; ew_v ^= cw_pk[lsb.bit_length() - 1]; mv ^= lsb
                cnt_v = ew_v.bit_count()
                while True:
                    bj = -1; bw_v = cnt_v
                    for j in range(D):
                        nw = (ew_v ^ cw_pk[j]).bit_count()
                        if nw < bw_v: bw_v = nw; bj = j
                    if bj < 0: break
                    ew_v ^= cw_pk[bj]; vm ^= (1 << bj); cnt_v = bw_v
                if cnt_v == 0:
                    r1 = (0, int(vm), 0); break
                if cnt_v > 23 or vm in seen_v: continue
                seen_v.add(vm)
                eix_in = [i for i in range(wc_cnt) if (ew_v >> i) & 1]
                sol_a, nulls_a = endpoint_opt._solve_with_null(Xw[eix_in], np.ones(len(eix_in), dtype=np.uint8))
                if sol_a is None: continue
                ka = len(nulls_a)
                ba = 0; ma = sol_a
                while ma:
                    lsb = ma & -ma; ba ^= cw_pk[lsb.bit_length() - 1]; ma ^= lsb
                na_v = []
                for nm in nulls_a:
                    vv = 0; mn = nm
                    while mn:
                        lsb = mn & -mn; vv ^= cw_pk[lsb.bit_length() - 1]; mn ^= lsb
                    na_v.append(vv)
                # Greedy 1-bit descent on nulls_a to MINIMIZE va.bit_count()!
                va_cands = []
                for rs_a in range(12):
                    cm_a = 0 if rs_a == 0 else rng.getrandbits(ka)
                    va = ba; lam = sol_a
                    for bi in range(ka):
                        if (cm_a >> bi) & 1: va ^= na_v[bi]; lam ^= nulls_a[bi]
                    vc = va.bit_count()
                    while True:
                        bj = -1; bvc = vc
                        for bi in range(ka):
                            nc = (va ^ na_v[bi]).bit_count()
                            if nc < bvc: bvc = nc; bj = bi
                        if bj < 0: break
                        va ^= na_v[bj]; lam ^= nulls_a[bj]; vc = bvc
                    if lam > 1 and vc <= 36:
                        va_cands.append((vc, lam, va))
                va_cands.sort(key=lambda r: r[0])
                seen_lam = set()
                for vc, lam, va in va_cands:
                    if lam in seen_lam: continue
                    seen_lam.add(lam)
                    lbm = gf2_s([c & va for c in cw_pk], ew_v & va)
                    if lbm is not None and lbm > 1:
                        r1 = (int(lam), int(vm), int(lbm))
                        break
                if r1 is not None:
                    break
            if r1 is not None:
                lam, l0_in, lbm = r1
                f0, f1, f2 = wm >> 1, lam >> 1, lbm >> 1
                if f0 and f1 and f2 and f0 != f1 and f0 != f2 and f1 != f2 and (f0 ^ f1 ^ f2) != 0:
                    return (int(lm), int(wm), int(l0_in), int(lam), int(lbm))
    return None, best_ew, w_hits


def search_dual_prefi(X, pos_ix, neg_ix, must_kill_mask, rng, n_u=1600):
    X_pos = X[pos_ix]; X_neg = X[neg_ix]
    D = X.shape[1]; n_pos = len(pos_ix); n_neg = len(neg_ix)
    Xp_cols = [endpoint_opt._pack(X_pos[:, j]) for j in range(D)]
    Xn_cols = [endpoint_opt._pack(X_neg[:, j]) for j in range(D)]
    all_n = (1 << n_neg) - 1
    pool = []; seen = set()
    for t in range(n_u):
        tz = min(n_pos - 1, D - 4 + (t % 3) - 1)
        sub = rng.sample(range(n_pos), tz)
        _, nulls = endpoint_opt._solve_with_null(X_pos[sub], np.zeros(len(sub), dtype=np.uint8))
        if not nulls: continue
        k = len(nulls); best = None
        lim = (1 << k) if k <= 8 else 64
        for i in range(1, lim):
            cm = i if k <= 8 else rng.randrange(1, 1 << k)
            um = 0
            for j in range(k):
                if (cm >> j) & 1: um ^= nulls[j]
            if um <= 1: continue
            vp = 0; vn = 0; m = um
            while m:
                lsb = m & -m; idx = lsb.bit_length() - 1
                vp ^= Xp_cols[idx]; vn ^= Xn_cols[idx]; m ^= lsb
            wp = vp.bit_count(); wn = vn.bit_count(); wk9 = (vn & must_kill_mask).bit_count()
            score = wn + 6 * wk9 - 5 * wp
            if best is None or score > best[0]:
                best = (score, um, vp, vn, wp, wn, wk9)
        if best is None: continue
        _, um, vp, vn, wp, wn, wk9 = best
        if wp > 22 or wp == 0 or um in seen: continue
        seen.add(um); pool.append((wp, wn, wk9, um, vp, vn))
    pool.sort(key=lambda r: r[1] + 5 * r[2] - 4 * r[0], reverse=True)
    top_pool = pool[:360]
    best_q1 = []

    def try_pair(wp1, u_m, vp1, vn1, wp2, v_m, vp2, vn2):
        if (vp1 & vp2) != 0 or wp1 + wp2 > D + 2: return
        if ((vn1 | vn2) & must_kill_mask) != must_kill_mask: return
        su = [k for k in range(n_pos) if (vp1 >> k) & 1]
        sv = [k for k in range(n_pos) if (vp2 >> k) & 1]
        k9_u = [k for k in range(n_neg) if ((must_kill_mask & vn1 & ~vn2) >> k) & 1]
        k9_v = [k for k in range(n_neg) if ((must_kill_mask & ~vn1 & vn2) >> k) & 1]
        rows_m = []; y_m = []
        if su: rows_m.append(X_pos[su]); y_m.extend([1] * len(su))
        if sv: rows_m.append(X_pos[sv]); y_m.extend([0] * len(sv))
        if k9_u: rows_m.append(X_neg[k9_u]); y_m.extend([0] * len(k9_u))
        if k9_v: rows_m.append(X_neg[k9_v]); y_m.extend([1] * len(k9_v))
        sol_la, nulls_la = endpoint_opt._solve_with_null(np.vstack(rows_m), np.array(y_m, dtype=np.uint8))
        if sol_la is None: return
        k = len(nulls_la)
        base_la = 0; m = sol_la
        while m:
            lsb = m & -m; base_la ^= Xn_cols[lsb.bit_length() - 1]; m ^= lsb
        n_la_vecs = []
        for nm in nulls_la:
            vv = 0; m = nm
            while m:
                lsb = m & -m; vv ^= Xn_cols[lsb.bit_length() - 1]; m ^= lsb
            n_la_vecs.append(vv)
        best_kills = -1; best_lam = sol_la
        lim = (1 << k) if k <= 8 else 128
        for s2 in range(lim):
            cm2 = s2 if k <= 8 else rng.getrandbits(k)
            vla = base_la; lam = sol_la
            for bi in range(k):
                if (cm2 >> bi) & 1: vla ^= n_la_vecs[bi]; lam ^= nulls_la[bi]
            kills = (((all_n ^ vla) & vn1) | (vla & vn2)).bit_count()
            if kills > best_kills:
                best_kills = kills; best_lam = lam
        surv = n_neg - best_kills
        if len(best_q1) < 12 or surv < best_q1[-1][0]:
            l0_m = u_m ^ 1; lb_m = l0_m ^ (v_m ^ 1)
            best_q1.append((surv, int(l0_m), int(best_lam), int(lb_m)))
            best_q1.sort(key=lambda r: r[0])
            del best_q1[12:]

    for i in range(len(top_pool)):
        wp1, _, _, u_m, vp1, vn1 = top_pool[i]
        for j in range(i + 1, len(top_pool)):
            wp2, _, _, v_m, vp2, vn2 = top_pool[j]
            try_pair(wp1, u_m, vp1, vn1, wp2, v_m, vp2, vn2)
    return best_q1


def main():
    t0 = time.time()
    rng = random.Random(20261230)
    x255 = np.arange(1, 256, dtype=np.int64)
    kr, qi, _, D_in, k_orig = adjust_pre_div2_hyb(x255)
    v_arr = qi - 128
    pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v_arr, 7)
    pre += low_carries(pre)
    X28 = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in pre])
    X26 = X28[:, :27]
    k9_idx = np.flatnonzero(k_orig == 9)
    k8_idx = np.flatnonzero((x255 <= 63) & (k_orig != 9))
    k7_idx = np.flatnonzero(k_orig == 7)

    sol0, nulls = endpoint_opt._solve_with_null(X28[k9_idx], np.ones(len(k9_idx), dtype=np.uint8))
    d = len(nulls)
    c7 = [endpoint_opt._pack(X28[k7_idx, j]) for j in range(X28.shape[1])]

    def eval_pk(cols_pk, mask):
        v = 0; m = int(mask)
        while m:
            lsb = m & -m; v ^= cols_pk[lsb.bit_length() - 1]; m ^= lsb
        return v

    def split192(v):
        return np.uint64(v & ((1 << 64) - 1)), np.uint64((v >> 64) & ((1 << 64) - 1)), np.uint64((v >> 128) & ((1 << 64) - 1))

    N = 1 << d
    p0, p1, p2 = split192(eval_pk(c7, sol0))
    v0 = np.full(N, p0, dtype=np.uint64); v1 = np.full(N, p1, dtype=np.uint64); v2 = np.full(N, p2, dtype=np.uint64)
    for j in range(d):
        s0, s1, s2 = split192(eval_pk(c7, nulls[j])); st = 1 << j
        v0 = v0.reshape(-1, 2, st); v0[:, 1, :] ^= s0; v0 = v0.reshape(N)
        v1 = v1.reshape(-1, 2, st); v1[:, 1, :] ^= s1; v1 = v1.reshape(N)
        v2 = v2.reshape(-1, 2, st); v2[:, 1, :] ^= s2; v2 = v2.reshape(N)

    def pop64(a):
        x = a - ((a >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int32)

    wts = pop64(v0) + pop64(v1) + pop64(v2)
    top_idx = np.argsort(wts)[:250]

    def idx_to_mask(ci):
        m = sol0
        for j in range(d):
            if (int(ci) >> j) & 1: m ^= nulls[j]
        return int(m)

    pairs = []
    t0s = v0[top_idx]; t1s = v1[top_idx]; t2s = v2[top_idx]
    for i in range(len(top_idx)):
        w_and = pop64(t0s[i] & t0s[i + 1 :]) + pop64(t1s[i] & t1s[i + 1 :]) + pop64(t2s[i] & t2s[i + 1 :])
        for jj in np.flatnonzero(w_and <= 16):
            pairs.append((int(w_and[jj]), int(top_idx[i]), int(top_idx[i + 1 + int(jj)])))
    pairs.sort(key=lambda r: r[0])

    for w_leak, ci_a, ci_b in pairs[:15]:
        ma, mb = idx_to_mask(ci_a), idx_to_mask(ci_b)
        p9_v = _mask_eval(X28, ma) & _mask_eval(X28, mb)
        k7_leak = k7_idx[p9_v[k7_idx] == 1]
        k7_other = k7_idx[p9_v[k7_idx] == 0]
        pos_ix = np.concatenate([k8_idx, k7_leak])
        neg_ix = np.concatenate([k9_idx, k7_other])
        must_kill_mask = (1 << len(k9_idx)) - 1
        q1_list = search_dual_prefi(X26, pos_ix, neg_ix, must_kill_mask, rng, n_u=1600)
        if not q1_list: continue
        print(f"  leak={w_leak} -> Dual-(U,V) best |k7:fi==1| = {[w_leak + r[0] for r in q1_list[:5]]} [{time.time()-t0:.1f}s]", flush=True)
        for surv, l0, la, lb in q1_list[:8]:
            fi_all = _mask_eval(X26, l0) ^ (_mask_eval(X26, la) & _mask_eval(X26, lb))
            k7_1 = k7_idx[fi_all[k7_idx] == 1]
            rows8 = np.concatenate([k8_idx, k7_1])
            X8 = X26[rows8]
            y8 = np.concatenate([np.ones(len(k8_idx), dtype=np.uint8), np.zeros(len(k7_1), dtype=np.uint8)])
            st = synth_stump_overdetermined(X8, y8, rng, n_l=4000)
            if isinstance(st, tuple) and len(st) == 5:
                l_m, w_m, v_m, a_m, b_m = st
                p8_v = _mask_eval(X26, l_m) ^ (_mask_eval(X26, w_m) & (_mask_eval(X26, v_m) ^ (_mask_eval(X26, a_m) & _mask_eval(X26, b_m))))
                got_k9 = (1 - fi_all) & p9_v
                got_k8 = fi_all & p8_v
                assert np.array_equal(got_k9, (k_orig == 9).astype(np.uint8))
                assert np.array_equal(got_k8, ((x255 <= 63) & (k_orig != 9)).astype(np.uint8))
                assert np.array_equal(got_k9 | got_k8, (k_orig >= 8).astype(np.uint8))
                fi_anf = _fi_from_masks(len(pre), (int(l0), int(la), int(lb)))
                assert np.array_equal(projection(pre, fi_anf), fi_all)
                res = dict(
                    cm="s", dc=15, k7_leak=w_leak, n7_0=192 - len(k7_1), n7_1=len(k7_1),
                    PRE_FI=[int(l0), int(la), int(lb)],
                    PRE_NINE=[int(ma), int(mb)],
                    PRE_EIGHT=[int(l_m), int(w_m), int(v_m), int(a_m), int(b_m)],
                )
                print(f"\n*** VERIFIED 9.00-T FOLD_K (leak={w_leak}, split={192-len(k7_1)}/{len(k7_1)}) in {time.time()-t0:.1f}s! ***", flush=True)
                print(f"    PRE_FI    = {res['PRE_FI']}", flush=True)
                print(f"    PRE_NINE  = {res['PRE_NINE']}", flush=True)
                print(f"    PRE_EIGHT = {res['PRE_EIGHT']}", flush=True)
                (HERE / "foldk_masks_hyb.json").write_text(json.dumps({"s_dc15": res}, indent=2) + "\n")
                print("Saved foldk_masks_hyb.json!", flush=True)
                return
            else:
                print(f"    (M={len(rows8)} best_ew={st[1]}, w_hits={st[2]}) [{time.time()-t0:.1f}s]", flush=True)
    raise RuntimeError("No FOLD_K found!")


if __name__ == "__main__":
    main()
