import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
import time
from pathlib import Path

ROOT_PARENT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
sys.path.insert(0, str(ROOT_PARENT / "research"))
import guard

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\base")
sys.path.insert(0, str(BASE))

import numpy as np
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from rare import cols
from prefix import solve as gf2_solve
import scale as SC


def pack(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")


def eval_mask(X_aug, mask):
    out = np.zeros(X_aug.shape[0], dtype=np.int64)
    mm = mask
    j = 0
    while mm:
        if mm & 1:
            out ^= X_aug[:, j]
        mm >>= 1
        j += 1
    return out


def gf2_nullspace(M):
    m, n = M.shape
    rows = [0] * m
    for i in range(m):
        val = 0
        for j in range(n):
            if M[i, j]:
                val |= 1 << j
        rows[i] = val
    piv_col = []
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if (rows[i] >> c) & 1:
                piv = i
                break
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(m):
            if i != r and ((rows[i] >> c) & 1):
                rows[i] ^= rows[r]
        piv_col.append(c)
        r += 1
    piv_set = set(piv_col)
    free_cols = [c for c in range(n) if c not in piv_set]
    basis = []
    for fc in free_cols:
        vec = 1 << fc
        for idx, pc in enumerate(piv_col):
            if (rows[idx] >> fc) & 1:
                vec |= 1 << pc
        basis.append(vec)
    return basis


def fast_rank1_test(Xs, ys, rng, trials=8192):
    m_s, nc = Xs.shape
    n = nc - 1
    bs = [pack(Xs[:, j]) for j in range(nc)]
    ys_pk = pack(ys)
    base_piv = {}
    for j, w in enumerate(bs):
        m_v = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in base_piv:
                base_piv[p] = (w, m_v)
                break
            a, b = base_piv[p]
            w ^= a; m_v ^= b
    rref = {}
    for p in sorted(base_piv.keys()):
        w, m_v = base_piv[p]
        for q in sorted(rref.keys(), reverse=True):
            if (w >> q) & 1:
                w ^= rref[q][0]
                m_v ^= rref[q][1]
        rref[p] = (w, m_v)
    piv_set = set(rref.keys())
    free_rows = [r for r in range(m_s) if r not in piv_set]
    d_q = len(free_rows)
    if d_q == 0:
        sol = gf2_solve(bs, ys_pk)
        return (sol, 0, 0)
    if d_q > 64:
        return None
    def extract_bits(val, positions):
        res = 0
        for i, pos in enumerate(positions):
            if (val >> pos) & 1:
                res |= 1 << i
        return res
    q_row = [0] * m_s
    for i, r in enumerate(free_rows):
        q_row[r] = 1 << i
    for p, (w, _) in rref.items():
        q_row[p] = extract_bits(w, free_rows)
    q_arr = np.array(q_row, dtype=np.uint64)
    y_q = int(np.bitwise_xor.reduce(q_arr[ys == 1])) if np.any(ys == 1) else 0
    if y_q == 0:
        sol = gf2_solve(bs, ys_pk)
        return (sol, 0, 0)
    Q_mat = np.zeros((n, m_s), dtype=np.uint64)
    for j in range(n):
        Q_mat[j] = np.where(Xs[:, j + 1] == 1, q_arr, np.uint64(0))
    X_u8 = Xs.astype(np.uint8)
    # Vectorize batches of 256 random La masks? No, simple loop with pre-packed X_u8 is ~8000/s!
    # Even faster: pack each row of Xs[:, 0..30] as a 31-bit uint32 -> parity(La & row) via popcount table!
    # Wait: 73 rows x 1 uint32 -> batch of 512 La's in pure numpy is 10x faster (~50,000/s)!!
    row_masks = np.zeros(m_s, dtype=np.uint32)
    for j in range(nc):
        row_masks |= (Xs[:, j].astype(np.uint32) << np.uint32(j))
    par_lut = np.array([bin(i).count("1") & 1 for i in range(65536)], dtype=np.uint8)

    done = 0
    while done < trials:
        bsz = min(256, trials - done)
        Las = rng.integers(1, 1 << nc, size=bsz, dtype=np.uint32)
        # (bsz, m_s) bitwise AND -> parity!
        anded = Las[:, None] & row_masks[None, :]
        va_mat = par_lut[anded & np.uint32(0xFFFF)] ^ par_lut[anded >> np.uint32(16)]
        for bi in range(bsz):
            idx = np.flatnonzero(va_mat[bi])
            if len(idx) == 0:
                continue
            q_cols = np.bitwise_xor.reduce(Q_mat[:, idx], axis=1)
            piv = {}
            for j in range(n):
                w = int(q_cols[j])
                while w:
                    p = w.bit_length() - 1
                    a = piv.get(p)
                    if a is None:
                        piv[p] = w
                        break
                    w ^= a
            z = y_q
            while z:
                p = z.bit_length() - 1
                a = piv.get(p)
                if a is None:
                    break
                z ^= a
            if z == 0:
                La = int(Las[bi])
                va_i64 = va_mat[bi].astype(np.int64)
                sol = gf2_solve(bs + [pack(va_i64 & Xs[:, j]) for j in range(1, nc)], ys_pk)
                if sol is not None:
                    L0 = sol & ((1 << nc) - 1)
                    Lb = (sol >> nc) << 1
                    return (L0, La, Lb)
        done += bsz
    return None


def main():
    t0 = time.time()
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P_v, D_in, k_orig = adjust_pre_div2(x)
    u = 2 * P_v + correction()[(P_v >> 7) + 2048]
    y, rem = adjusted(q_in, u, k_route)
    v_arr = q_in - 128
    post = cols(y, 25) + cols(v_arr, 3) + cols(rem, 2)
    n = len(post)
    X_aug = np.column_stack([np.ones(255, dtype=np.int64)] + post)
    y_ge8 = (k_route >= 8).astype(np.int64)
    pos_idx = np.flatnonzero(y_ge8 == 1)  # 63
    neg_idx = np.flatnonzero(y_ge8 == 0)  # 192
    X_pos = X_aug[pos_idx]
    X_neg = X_aug[neg_idx]
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    rng = np.random.default_rng(314159)

    def try_stump_on_S(S_idx, q1_masks, l0_seed=None, n_restarts=150, la_trials=80000):
        Xs = X_aug[S_idx]
        ys = y_ge8[S_idx]
        m = len(ys)
        nw = (m + 63) // 64
        c_u = np.zeros((n + 1, nw), dtype=np.uint64)
        for j in range(n + 1):
            pv = pack(Xs[:, j])
            for wi in range(nw):
                c_u[j, wi] = (pv >> (64 * wi)) & ((1 << 64) - 1)
        y_u = np.zeros(nw, dtype=np.uint64)
        py = pack(ys)
        for wi in range(nw):
            y_u[wi] = (py >> (64 * wi)) & ((1 << 64) - 1)

        cands_l0 = []
        if l0_seed is not None:
            cands_l0.append(l0_seed)
        seen = set(cands_l0)
        for _ in range(n_restarts):
            pick = rng.choice(m, min(30, m), replace=False)
            Xp = Xs[pick]
            mask = gf2_solve([pack(Xp[:, j]) for j in range(n + 1)], pack(ys[pick]))
            if mask is None:
                mask = int(rng.integers(0, 1 << (n + 1)))
            cur = y_u.copy()
            for j in range(n + 1):
                if (mask >> j) & 1:
                    cur ^= c_u[j]
            dc = int(lut[cur.view(np.uint8)].sum())
            if dc > m // 2:
                mask ^= 1; cur ^= c_u[0]; dc = m - dc
            while True:
                cands = cur ^ c_u
                wts = lut[cands.view(np.uint8)].sum(axis=1)
                wts = np.minimum(wts, m - wts)
                bi = int(wts.argmin())
                if int(wts[bi]) < dc:
                    mask ^= (1 << bi); cur = cur ^ c_u[bi]
                    dc = int(lut[cur.view(np.uint8)].sum())
                    if dc > m // 2:
                        mask ^= 1; cur ^= c_u[0]; dc = m - dc
                else:
                    break
            if dc <= 29 and mask not in seen:
                seen.add(mask)
                cands_l0.append(mask)

        best_w2 = 999
        for mask in cands_l0:
            dis = eval_mask(Xs, mask) ^ ys
            dc = int(dis.sum())
            if dc > m // 2:
                mask ^= 1; dis ^= 1; dc = m - dc
            D_i = np.flatnonzero(dis == 1)
            A_i = np.flatnonzero(dis == 0)
            ns_D = gf2_nullspace(Xs[D_i])
            dD = len(ns_D)
            if dD == 0:
                continue
            B_A = np.array([eval_mask(Xs[A_i], mv) for mv in ns_D], dtype=np.int64)
            na = len(A_i)
            nwa = (na + 63) // 64
            BA_u = np.zeros((dD, nwa), dtype=np.uint64)
            for i in range(dD):
                pv = pack(B_A[i])
                for wi in range(nwa):
                    BA_u[i, wi] = (pv >> (64 * wi)) & ((1 << 64) - 1)
            use = np.arange(dD) if dD <= 13 else rng.choice(dD, 13, replace=False)
            V = np.zeros((1, nwa), dtype=np.uint64)
            for u_i in use:
                V = np.vstack([V, V ^ BA_u[u_i]])
            wt = lut[V.view(np.uint8)].sum(axis=1)
            order = np.argsort(wt)[::-1]
            tot0 = dc + (na - int(wt[order[0]]))
            if tot0 < best_w2:
                best_w2 = tot0
            for ck in order[:4]:
                tot = dc + (na - int(wt[ck]))
                if tot > 73:
                    break
                w2 = 1
                for bi, u_i in enumerate(use):
                    if (int(ck) >> bi) & 1:
                        w2 ^= ns_D[u_i]
                sub = np.flatnonzero(eval_mask(Xs, w2) == 1)
                print(f"  Testing |S|={m}, |D|={dc}, |w2==1|={len(sub)} (codim~{len(sub)-58}) with {la_trials} La trials ({time.time()-t0:.1f}s)...", flush=True)
                res = fast_rank1_test(Xs[sub], dis[sub], rng, trials=la_trials)
                if res is not None:
                    L0_2, La_2, Lb_2 = res
                    L0_1, A_1, B_1 = q1_masks
                    q1_full = eval_mask(X_aug, L0_1) ^ (eval_mask(X_aug, A_1) & eval_mask(X_aug, B_1))
                    q2_full = eval_mask(X_aug, mask) ^ (eval_mask(X_aug, w2) & (eval_mask(X_aug, L0_2) ^ (eval_mask(X_aug, La_2) & eval_mask(X_aug, Lb_2))))
                    assert np.array_equal(q1_full & q2_full, y_ge8)
                    v_w2, v_la, v_lb = w2 >> 1, La_2 >> 1, Lb_2 >> 1
                    indep = (v_w2 != 0) and (v_la != 0) and (v_lb != 0) and (v_w2 != v_la) and (v_w2 != v_lb) and (v_la != v_lb) and ((v_w2 ^ v_la ^ v_lb) != 0)
                    print(f"\n>>> JACKPOT!! EXACT 3.5-T STUMP-CCZ q2 FOUND!! (-0.5 T NET WIN ON unscale!!)")
                    print(f"    |S|={m}, |D|={dc}, |w2==1|={len(sub)}, indep={indep}, elapsed={time.time()-t0:.2f}s")
                    print(f"    Q1 = {q1_masks}")
                    print(f"    Q2_STUMP = (L0_base={mask}, w2={w2}, L0={L0_2}, La={La_2}, Lb={Lb_2})")
                    return (q1_masks, (mask, w2, L0_2, La_2, Lb_2))
        return best_w2

    # PHASE A: Direct killshot on POST_Q1(128) with ALREADY-FOUND mask=1832556271 (|w2==1|=73)!
    print("=== PHASE A: KILLSHOT ON POST_Q1(128) WITH mask=1832556271 (|w2==1|=73) ===")
    q1_v = SC.projection(post, SC._fi_from_masks(n, SC.POST_Q1))
    s_idx = np.flatnonzero(q1_v == 1)
    res_a = try_stump_on_S(s_idx, SC.POST_Q1, l0_seed=1832556271, n_restarts=0, la_trials=120000)
    if isinstance(res_a, tuple):
        return

    # PHASE B: Search non-trivial rank-1 q1s via s1i generator + check EVERY |S| <= 126!
    print(f"\n=== PHASE B: SEARCHING LOW-|S| RANK-1 q1s + STUMP-CCZ q2 ({time.time()-t0:.1f}s) ===")
    base63_no1 = [pack(X_pos[:, j]) for j in range(1, n + 1)]
    ones63 = pack(np.ones(63, dtype=np.int64))
    best_S = 128
    tested_q1 = 0
    tr = 0
    while time.time() - t0 < 50.0:
        tr += 1
        A = int(rng.integers(1, 1 << (n + 1)))
        a63 = eval_mask(X_pos, A)
        sol = gf2_solve(base63_no1 + [pack(a63 & X_pos[:, j]) for j in range(1, n + 1)], ones63)
        if sol is None:
            continue
        L0 = (sol & ((1 << n) - 1)) << 1
        B = (sol >> n) << 1
        q1_n = eval_mask(X_neg, L0) ^ (eval_mask(X_neg, A) & eval_mask(X_neg, B))
        tot = 63 + int(q1_n.sum())
        if tot < best_S:
            best_S = tot
            print(f"  [tr {tr}] NEW MIN |S| = {tot} (neg={tot-63}/192) Q1={(L0, A, B)} ({time.time()-t0:.1f}s)", flush=True)
        if tot <= 130:
            tested_q1 += 1
            q1_all = eval_mask(X_aug, L0) ^ (eval_mask(X_aug, A) & eval_mask(X_aug, B))
            S_i = np.flatnonzero(q1_all == 1)
            res_b = try_stump_on_S(S_i, (L0, A, B), l0_seed=None, n_restarts=400, la_trials=80000)
            if isinstance(res_b, tuple):
                return
    print(f"Done in {time.time()-t0:.1f}s: tr={tr}, best_S={best_S}, tested_q1={tested_q1}")


if __name__ == "__main__":
    main()
