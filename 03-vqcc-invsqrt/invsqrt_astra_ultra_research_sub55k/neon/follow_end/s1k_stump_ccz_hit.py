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

def find_stump_ccz_q2(X_aug, y, n, rng, time_budget=25.0):
    """
    Find exact 3.5-T cubic-CCZ stump q2 = L0_base ^ (w2 & (L0 ^ (La & Lb))) on (X_aug, y) (128 x 31)!
    Step 1: Hill-climb L0_base (bit-flips on mask!) to drive |D| = |{L0_base != y}| down to <= 28!
            (Flipping 1 bit of L0_base is a single XOR on a 128-bit int — 500,000 evals/sec!!)
    Step 2: For every L0_base with |D| <= 29, exhaustively search ns(X_aug[D]) for w2 == 1 on D
            minimizing |{w2 == 1}|!
    Step 3: Whenever |{w2 == 1}| <= 68, solve rank-1 quadratic (L0 ^ La & Lb) == dis on {w2 == 1}!
            Also verify w2, La, Lb are linearly independent (or check degenerate rank-2 -> 3.0 T!!)!
    """
    m = len(y)
    t0 = time.time()
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    # Pack each column of X_aug as 2 uint64s (128 bits!) for blazing-fast bit-flip hill-climbing!
    nw = (m + 63) // 64
    cols_u64 = np.zeros((n + 1, nw), dtype=np.uint64)
    for j in range(n + 1):
        pv = pack(X_aug[:, j])
        for wi in range(nw):
            cols_u64[j, wi] = (pv >> (64 * wi)) & ((1 << 64) - 1)
    y_u64 = np.zeros(nw, dtype=np.uint64)
    py = pack(y)
    for wi in range(nw):
        y_u64[wi] = (py >> (64 * wi)) & ((1 << 64) - 1)

    def popcnt(u):
        return int(lut[u.view(np.uint8)].sum())

    print(f"=== FINDING 3.5-T STUMP-CCZ q2 ON POST_Q1 ({m} rows, {n} vars) ===")
    best_d = m
    best_w2_sz = m
    seen_l0 = set()
    rs = 0
    while time.time() - t0 < time_budget:
        rs += 1
        # Mix random start and exact 30-row linear solve start!
        if rs % 2 == 0:
            pick = rng.choice(m, min(30, m), replace=False)
            Xp = X_aug[pick]
            mask = gf2_solve([pack(Xp[:, j]) for j in range(n + 1)], pack(y[pick]))
            if mask is None:
                mask = int(rng.integers(0, 1 << (n + 1)))
        else:
            mask = int(rng.integers(0, 1 << (n + 1)))
        cur = y_u64.copy()
        for j in range(n + 1):
            if (mask >> j) & 1:
                cur ^= cols_u64[j]
        dc = popcnt(cur)
        if dc > m // 2:
            mask ^= 1; cur ^= cols_u64[0]; dc = m - dc
        # Greedy 1-bit + 2-bit local search to minimize dc!
        while True:
            # Test all n+1 single-bit flips (vectorized!)
            cands = cur ^ cols_u64  # (31, nw)
            wts = lut[cands.view(np.uint8)].sum(axis=1)
            wts = np.minimum(wts, m - wts)
            bi = int(wts.argmin())
            if int(wts[bi]) < dc:
                mask ^= (1 << bi)
                cur = cur ^ cols_u64[bi]
                dc = popcnt(cur)
                if dc > m // 2:
                    mask ^= 1; cur ^= cols_u64[0]; dc = m - dc
            else:
                # Try 2-bit flips if dc <= 42!
                if dc <= 42:
                    found2 = False
                    for i1 in range(1, n):
                        c1 = cur ^ cols_u64[i1]
                        c2 = c1 ^ cols_u64[i1 + 1 :]
                        w2s = lut[c2.view(np.uint8)].sum(axis=1)
                        w2s = np.minimum(w2s, m - w2s)
                        bj = int(w2s.argmin())
                        if int(w2s[bj]) < dc:
                            i2 = i1 + 1 + bj
                            mask ^= (1 << i1) ^ (1 << i2)
                            cur = cur ^ cols_u64[i1] ^ cols_u64[i2]
                            dc = popcnt(cur)
                            if dc > m // 2:
                                mask ^= 1; cur ^= cols_u64[0]; dc = m - dc
                            found2 = True
                            break
                    if found2:
                        continue
                break
        if dc < best_d:
            best_d = dc
            print(f"  [rs {rs}] NEW MIN |D(L0_base)| = {dc}/{m} (mask={mask}) ({time.time()-t0:.2f}s)")
        if dc <= 29 and mask not in seen_l0:
            seen_l0.add(mask)
            dis = eval_mask(X_aug, mask) ^ y
            assert int(dis.sum()) == dc
            D_idx = np.flatnonzero(dis == 1)
            A_idx = np.flatnonzero(dis == 0)
            ns_D = gf2_nullspace(X_aug[D_idx])
            dD = len(ns_D)
            if dD == 0:
                continue
            B_A = np.array([eval_mask(X_aug[A_idx], mv) for mv in ns_D], dtype=np.int64)
            na = len(A_idx)
            nwa = (na + 63) // 64
            BA_u64 = np.zeros((dD, nwa), dtype=np.uint64)
            for i in range(dD):
                pv = pack(B_A[i])
                for wi in range(nwa):
                    BA_u64[i, wi] = (pv >> (64 * wi)) & ((1 << 64) - 1)
            use = np.arange(dD) if dD <= 15 else rng.choice(dD, 15, replace=False)
            V = np.zeros((1, nwa), dtype=np.uint64)
            for u_i in use:
                V = np.vstack([V, V ^ BA_u64[u_i]])
            wt = lut[V.view(np.uint8)].sum(axis=1)
            bk = int(wt.argmax())
            tot = dc + (na - int(wt[bk]))
            if tot < best_w2_sz:
                best_w2_sz = tot
                print(f"    [|D|={dc}, dim={dD}] NEW BEST |w2==1| = {tot} rows ({dc} D + {tot-dc} A) ({time.time()-t0:.2f}s)")
            if tot <= 70:
                top_ks = np.argsort(wt)[-16:]
                for ck in reversed(top_ks):
                    if dc + (na - int(wt[ck])) > 70:
                        continue
                    w2 = 1
                    for bi, u_i in enumerate(use):
                        if (int(ck) >> bi) & 1:
                            w2 ^= ns_D[u_i]
                    sub = np.flatnonzero(eval_mask(X_aug, w2) == 1)
                    Xs = X_aug[sub]; ys = dis[sub]
                    bs = [pack(Xs[:, j]) for j in range(n + 1)]
                    ys_pk = pack(ys)
                    for rtr in range(150):
                        La = int(rng.integers(1, 1 << (n + 1)))
                        va = eval_mask(Xs, La)
                        sol = gf2_solve(bs + [pack(va & Xs[:, j]) for j in range(1, n + 1)], ys_pk)
                        if sol is not None:
                            L0 = sol & ((1 << (n + 1)) - 1)
                            Lb = (sol >> (n + 1)) << 1
                            # Verify exact on ALL m rows!
                            pred = eval_mask(X_aug, mask) ^ (eval_mask(X_aug, w2) & (eval_mask(X_aug, L0) ^ (eval_mask(X_aug, La) & eval_mask(X_aug, Lb))))
                            assert np.array_equal(pred, y)
                            print(f"\n>>> JACKPOT!! EXACT 3.5-T STUMP-CCZ q2 FOUND!! (-0.5 T DROP-IN!!)")
                            print(f"    |D|={dc}, |w2==1|={len(sub)}, rtr={rtr}, elapsed={time.time()-t0:.2f}s")
                            print(f"    L0_base={mask}, w2={w2}, L0={L0}, La={La}, Lb={Lb}")
                            return (mask, w2, L0, La, Lb)
    print(f"Done in {time.time()-t0:.1f}s: rs={rs}, best_d={best_d}, best_w2_sz={best_w2_sz}")
    return None

def main():
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P_v, D_in, k_orig = adjust_pre_div2(x)
    u = 2 * P_v + correction()[(P_v >> 7) + 2048]
    y, rem = adjusted(q_in, u, k_route)
    v_arr = q_in - 128
    post = cols(y, 25) + cols(v_arr, 3) + cols(rem, 2)
    n = len(post)
    X_aug = np.column_stack([np.ones(255, dtype=np.int64)] + post)
    y_ge8 = (k_route >= 8).astype(np.int64)

    q1_v = SC.projection(post, SC._fi_from_masks(n, SC.POST_Q1))
    s_idx = np.flatnonzero(q1_v == 1)
    rng = np.random.default_rng(2026)
    hit = find_stump_ccz_q2(X_aug[s_idx], y_ge8[s_idx], n, rng, time_budget=25.0)
    if hit is not None:
        # Check linear independence of (w2>>1, La>>1, Lb>>1) on the 30 variables!
        _, w2, L0, La, Lb = hit
        v_w2, v_la, v_lb = w2 >> 1, La >> 1, Lb >> 1
        indep = (v_w2 != 0) and (v_la != 0) and (v_lb != 0) and (v_w2 != v_la) and (v_w2 != v_lb) and (v_la != v_lb) and ((v_w2 ^ v_la ^ v_lb) != 0)
        print("Linearly independent (w2, La, Lb)?", indep)

if __name__ == "__main__":
    main()
