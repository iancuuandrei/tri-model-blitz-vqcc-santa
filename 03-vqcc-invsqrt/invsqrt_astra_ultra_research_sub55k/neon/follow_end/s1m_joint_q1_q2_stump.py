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


def fast_rank1_test(Xs, ys, rng, trials=4096):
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
    for _ in range(trials):
        La = int(rng.integers(1, 1 << nc))
        va = np.zeros(m_s, dtype=np.uint8)
        mm = La
        j = 0
        while mm:
            if mm & 1:
                va ^= X_u8[:, j]
            mm >>= 1
            j += 1
        idx = np.flatnonzero(va)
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
            va_i64 = va.astype(np.int64)
            sol = gf2_solve(bs + [pack(va_i64 & Xs[:, j]) for j in range(1, nc)], ys_pk)
            if sol is not None:
                L0 = sol & ((1 << nc) - 1)
                Lb = (sol >> nc) << 1
                return (L0, La, Lb)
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
    P_idx = np.flatnonzero(y_ge8 == 1)  # 63 rows
    N_idx = np.flatnonzero(y_ge8 == 0)  # 192 rows
    XP = X_aug[P_idx]
    XN = X_aug[N_idx]
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    rng = np.random.default_rng(20261227)

    # Pack XP (63 rows -> 1 uint64!) and XN (192 rows -> 3 uint64s!)
    XP_u64 = np.array([pack(XP[:, j]) for j in range(n + 1)], dtype=np.uint64)
    XN_u64 = np.zeros((n + 1, 3), dtype=np.uint64)
    for j in range(n + 1):
        pv = pack(XN[:, j])
        for wi in range(3):
            XN_u64[j, wi] = (pv >> (64 * wi)) & ((1 << 64) - 1)

    def eval_u64_P(mask):
        v = np.uint64(0)
        mm = mask
        j = 0
        while mm:
            if mm & 1: v ^= XP_u64[j]
            mm >>= 1; j += 1
        return v

    def eval_u64_N(mask):
        v = np.zeros(3, dtype=np.uint64)
        mm = mask
        j = 0
        while mm:
            if mm & 1: v ^= XN_u64[j]
            mm >>= 1; j += 1
        return v

    def pop_u64(v):
        return int(lut[np.atleast_1d(np.asarray(v, dtype=np.uint64)).view(np.uint8)].sum())

    # STEP 1: Find strong L0_base candidates with tiny |P & {L0_base==0}| (target <= 10!)
    # AND/OR small |N_dis|! Actually we want SMALL |P_0| = |P & {L0_base==0}| AND SMALL |N_1| = |N & {L0_base==1}|!
    print("=== STEP 1: FINDING SKEWED L0_base CANDIDATES ON ALL 255 ROWS ===")
    l0_bases = []
    seen_b = set()
    for rs in range(800):
        # Solve L0_base == 1 on 30 random rows of P!
        pick = rng.choice(63, 30, replace=False)
        Xp_sub = XP[pick]
        mask = gf2_solve([pack(Xp_sub[:, j]) for j in range(n + 1)], (1 << 30) - 1)
        if mask is None:
            continue
        vp = eval_u64_P(mask)
        vn = eval_u64_N(mask)
        # Maximize pop(vp) (close to 63) while minimizing pop(vn)!
        # Score = 6 * (63 - pop(vp)) + pop(vn)
        p0 = 63 - pop_u64(vp)
        n1 = pop_u64(vn)
        sc = 6 * p0 + n1
        while True:
            cp = vp ^ XP_u64
            cn = vn ^ XN_u64
            p0s = 63 - lut[cp.view(np.uint8)].reshape(n + 1, 8).sum(axis=1)
            n1s = lut[cn.view(np.uint8)].reshape(n + 1, 24).sum(axis=1)
            scs = 6 * p0s + n1s
            bi = int(scs.argmin())
            if int(scs[bi]) < sc:
                mask ^= (1 << bi)
                vp ^= XP_u64[bi]
                vn ^= XN_u64[bi]
                p0, n1, sc = int(p0s[bi]), int(n1s[bi]), int(scs[bi])
            else:
                break
        if p0 <= 11 and mask not in seen_b:
            seen_b.add(mask)
            l0_bases.append((sc, p0, n1, mask, vp, vn))
    l0_bases.sort()
    print(f"Found {len(l0_bases)} L0_base candidates with |P_0|<=11. Top 5:")
    for item in l0_bases[:5]:
        print(f"  score={item[0]}, |P_0|={item[1]}/63, |N_1|={item[2]}/192, mask={item[3]}")

    # STEP 2: Generate THOUSANDS of valid rank-1 q1 = L0 ^ (A & B) (q1 == 1 on ALL 63 rows of P!),
    # biased to kill N AND specifically N_dis for our best L0_base candidates!!
    print("\n=== STEP 2: JOINT (q1, L0_base, w2, La, Lb) STUMP-CCZ SEARCH ===")
    # Also check baseline POST_Q1 first against our top L0_bases!
    top_bases = l0_bases[:40]
    best_S = 999
    best_D = 999
    best_w2 = 999
    n_valid_q1 = 0
    t_search_end = time.time() + 35.0

    # Fast generator of valid q1 = L0 ^ (A & B):
    # Pick A with SMALL weight on P (say |P & {A==1}| = kA in 16..28) and LARGE weight on N (preferring N_dis)!
    #Wait: even better! Pick L0 FIRST with SMALL |P & {L0==0}| (say k0 in 10..24) and SMALL |N & {L0==1}|!
    # Wait: if L0 == 0 on k0 rows of P (P_z) and L0 == 1 on (63 - k0) rows of P (P_o):
    # On P_z (k0 rows): need A == 1 AND B == 1! (k0 constraints on A, k0 constraints on B!)
    # On P_o (63 - k0 rows): need A & B == 0!
    # Split P_o into P_oA (where A == 0, size ~29 - k0) and P_oB (where B == 0, size = (63 - k0) - |P_oA|)!
    # Wait: k0 + |P_oA| <= 30 -> |P_oA| <= 30 - k0!
    # And k0 + |P_oB| <= 30 -> |P_oB| <= 30 - k0!
    # So |P_oA| + |P_oB| >= 63 - k0 requires 2*(30 - k0) >= 63 - k0  =>  60 - 2*k0 >= 63 - k0  => k0 <= -3?!
    # WAIT A SECOND!! CHECK THAT INEQUALITY!!
    # On P_o, if A == 0 on P_oA and B == 0 on P_oB, we ONLY need |P_oA| = 30 - k0? NO!
    # We need A == 1 on P_z (k0 rows) and A == 0 on P_oA (say a_z rows) -> total constraints on A = k0 + a_z <= 30!
    # Wait: if A == 0 on MORE than (30 - k0) rows of P_o (by hill-climbing A in the affine subspace {A==1 on P_z}!),
    # then the remaining rows P_o \ {A==0} = {A==1} & P_o has size <= (30 - k0)!!
    # YES!! THAT'S HOW POST_Q1 WORKS!!
    # Let's check POST_Q1's exact counts on P!!
    L0_p, A_p, B_p = SC.POST_Q1
    print(f"POST_Q1 stats on P(63): L0==0: {63 - pop_u64(eval_u64_P(L0_p))}, A==1: {pop_u64(eval_u64_P(A_p))}, B==1: {pop_u64(eval_u64_P(B_p))}")
    print(f"POST_Q1 stats on N(192): L0==1: {pop_u64(eval_u64_N(L0_p))}, A==1: {pop_u64(eval_u64_N(A_p))}, B==1: {pop_u64(eval_u64_N(B_p))}")

    # EXACT GENERAL METHOD FOR VALID q1 = L0 ^ (A & B):
    # Pick ANY A (with A==1 on a subset P_A1 of size <= 30 — wait: ANY A with |P_A1| = 20..30 by hill-climbing A to be 0 on most of P!)
    # Then on P \ P_A1 (where A==0), L0 MUST equal 1!
    # Wait: if L0 is chosen to be 1 on P \ P_A1 (size 63 - |P_A1| >= 33 — wait, 33 > 30, so pick L0 FIRST to be 1 on >= 45 rows of P!!):
    # 1. Pick L0 with |P & {L0==0}| = k0 (using hill-climbing on P: k0 = 8..16! Takes 0.001s!).
    #    Let P_z = P & {L0==0} (size k0, e.g. 10), P_o = P & {L0==1} (size 63 - k0, e.g. 53).
    # 2. Pick A such that A == 1 on ALL of P_z (k0 constraints, leaves 31 - k0 ~ 21 free dims!)
    #    AND hill-climb A INSIDE THAT AFFINE SUBSPACE to MINIMIZE |P_o & {A==1}|!!
    #    On 53 rows with 21 free dims, hill-climbing A easily hits |P_o & {A==1}| <= 14!!
    # 3. Now B only needs: B == 1 on P_z (k0 ~ 10 rows) AND B == 0 on P_o & {A==1} (<= 14 rows)!!
    #    Total constraints on B = k0 + |P_o & {A==1}| <= 24 < 31 -> 7+ FREE DIMS FOR B!!
    # 4. Choose B inside that 7+ dim affine subspace to MINIMIZE |N & {L0 ^ (A & B) == 1}| (OR MINIMIZE |D(L0_base) & S|)!!
    # OMG!! THAT GENERATES SUPER-SPARSE VALID q1s AT HUNDREDS PER SECOND!!

    def test_q1_for_stump(L0_1, A_1, B_1, S_idx):
        nonlocal best_S, best_D, best_w2
        m_s = len(S_idx)
        if m_s < best_S:
            best_S = m_s
            print(f"  [q1 #{n_valid_q1}] NEW MIN |S| = {m_s} (neg={m_s-63}/192) ({time.time()-t0:.2f}s)")
        Xs = X_aug[S_idx]
        ys = y_ge8[S_idx]
        # Check against top L0_bases + quick 1-bit descent from best L0_base!
        # Even faster: test top 40 L0_bases in vectorized XOR!
        best_local = (999, None)
        for _, _, _, l0b, _, _ in top_bases:
            dis = eval_mask(Xs, l0b) ^ ys
            dc = int(dis.sum())
            if dc > m_s // 2:
                l0b ^= 1; dc = m_s - dc
            if dc < best_local[0]:
                best_local = (dc, l0b)
        # Also run quick 1-bit greedy polish from best_local[1] on Xs!
        nw = (m_s + 63) // 64
        c_u = np.zeros((n + 1, nw), dtype=np.uint64)
        for j in range(n + 1):
            pv = pack(Xs[:, j])
            for wi in range(nw):
                c_u[j, wi] = (pv >> (64 * wi)) & ((1 << 64) - 1)
        y_u = np.zeros(nw, dtype=np.uint64)
        py = pack(ys)
        for wi in range(nw):
            y_u[wi] = (py >> (64 * wi)) & ((1 << 64) - 1)
        mask = best_local[1]
        cur = y_u.copy()
        for j in range(n + 1):
            if (mask >> j) & 1:
                cur ^= c_u[j]
        dc = int(lut[cur.view(np.uint8)].sum())
        if dc > m_s // 2:
            mask ^= 1; cur ^= c_u[0]; dc = m_s - dc
        while True:
            cands = cur ^ c_u
            wts = lut[cands.view(np.uint8)].sum(axis=1)
            wts = np.minimum(wts, m_s - wts)
            bi = int(wts.argmin())
            if int(wts[bi]) < dc:
                mask ^= (1 << bi); cur = cur ^ c_u[bi]
                dc = int(lut[cur.view(np.uint8)].sum())
                if dc > m_s // 2:
                    mask ^= 1; cur ^= c_u[0]; dc = m_s - dc
            else:
                break
        if dc < best_D:
            best_D = dc
            print(f"    [q1 #{n_valid_q1}, |S|={m_s}] NEW MIN |D| = {dc} ({time.time()-t0:.2f}s)")
        if dc <= 28:
            dis = eval_mask(Xs, mask) ^ ys
            D_i = np.flatnonzero(dis == 1)
            A_i = np.flatnonzero(dis == 0)
            ns_D = gf2_nullspace(Xs[D_i])
            dD = len(ns_D)
            if dD == 0:
                return None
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
                print(f"      [q1 #{n_valid_q1}, |S|={m_s}, |D|={dc}, dim={dD}] NEW BEST |w2==1| = {tot0} ({time.time()-t0:.2f}s)")
            if tot0 <= 70:
                for ck in order[:6]:
                    tot = dc + (na - int(wt[ck]))
                    if tot > 70:
                        break
                    w2 = 1
                    for bi, u_i in enumerate(use):
                        if (int(ck) >> bi) & 1:
                            w2 ^= ns_D[u_i]
                    sub = np.flatnonzero(eval_mask(Xs, w2) == 1)
                    tr = 8192 if tot >= 67 else 2048
                    res = fast_rank1_test(Xs[sub], dis[sub], rng, trials=tr)
                    if res is not None:
                        L0_2, La_2, Lb_2 = res
                        # Verify FULL 255-row exactness of q1 & q2 == y_ge8!
                        q1_full = eval_mask(X_aug, L0_1) ^ (eval_mask(X_aug, A_1) & eval_mask(X_aug, B_1))
                        q2_full = eval_mask(X_aug, mask) ^ (eval_mask(X_aug, w2) & (eval_mask(X_aug, L0_2) ^ (eval_mask(X_aug, La_2) & eval_mask(X_aug, Lb_2))))
                        assert np.array_equal(q1_full & q2_full, y_ge8)
                        v_w2, v_la, v_lb = w2 >> 1, La_2 >> 1, Lb_2 >> 1
                        indep = (v_w2 != 0) and (v_la != 0) and (v_lb != 0) and (v_w2 != v_la) and (v_w2 != v_lb) and (v_la != v_lb) and ((v_w2 ^ v_la ^ v_lb) != 0)
                        print(f"\n>>> MASSIVE JACKPOT!! JOINT (q1, STUMP-CCZ q2) FOUND!! (-0.5 T NET WIN ON unscale!!)")
                        print(f"    |S|={m_s}, |D|={dc}, |w2==1|={len(sub)}, indep={indep}, elapsed={time.time()-t0:.2f}s")
                        print(f"    NEW_Q1 = ({L0_1}, {A_1}, {B_1})")
                        print(f"    NEW_Q2_STUMP = (L0_base={mask}, w2={w2}, L0={L0_2}, La={La_2}, Lb={Lb_2})")
                        return (L0_1, A_1, B_1, mask, w2, L0_2, La_2, Lb_2)
        return None

    # Main loop over L0_1 candidates!
    # Use both our l0_bases AND fresh random-start L0_1 with |P_z| in 8..18!
    idx_b = 0
    while time.time() < t_search_end:
        if idx_b < len(l0_bases):
            _, _, _, L0_1, vp0, vn0 = l0_bases[idx_b]
            idx_b += 1
        else:
            # Generate fresh L0_1 with small |P_z| and small |N_1|!
            pick = rng.choice(63, 28, replace=False)
            Xp_sub = XP[pick]
            L0_1 = gf2_solve([pack(Xp_sub[:, j]) for j in range(n + 1)], (1 << 28) - 1)
            if L0_1 is None:
                continue
            vp0 = eval_u64_P(L0_1)
            vn0 = eval_u64_N(L0_1)
            w_p = int(rng.choice([3, 4, 5, 6]))
            sc = w_p * (63 - pop_u64(vp0)) + pop_u64(vn0)
            while True:
                cp = vp0 ^ XP_u64
                cn = vn0 ^ XN_u64
                scs = w_p * (63 - lut[cp.view(np.uint8)].reshape(n + 1, 8).sum(axis=1)) + lut[cn.view(np.uint8)].reshape(n + 1, 24).sum(axis=1)
                bi = int(scs.argmin())
                if int(scs[bi]) < sc:
                    L0_1 ^= (1 << bi); vp0 ^= XP_u64[bi]; vn0 ^= XN_u64[bi]; sc = int(scs[bi])
                else:
                    break
        L0_P = eval_mask(XP, L0_1)
        Pz = np.flatnonzero(L0_P == 0)
        Po = np.flatnonzero(L0_P == 1)
        k0 = len(Pz)
        if k0 == 0 or k0 > 20:
            continue
        # Particular solution + nullspace for A == 1 on Pz!
        A_part = gf2_solve([pack(XP[Pz, j]) for j in range(n + 1)], (1 << k0) - 1)
        if A_part is None:
            continue
        ns_Pz = gf2_nullspace(XP[Pz])
        d_ns = len(ns_Pz)
        # Precompute evaluation of ns_Pz on Po (<= 55 rows -> 1 uint64!) and N (192 rows -> 3 uint64s!)
        B_Po = np.array([pack(eval_mask(XP[Po], mv)) for mv in ns_Pz], dtype=np.uint64)
        B_N = np.zeros((d_ns, 3), dtype=np.uint64)
        for i, mv in enumerate(ns_Pz):
            B_N[i] = eval_u64_N(mv)
        A_Po_0 = np.uint64(pack(eval_mask(XP[Po], A_part)))
        A_N_0 = eval_u64_N(A_part)
        # Try 4 random starts to hill-climb A in A_part + span(ns_Pz) minimizing |Po & {A==1}|!
        for _ in range(4):
            # Start from random combo
            A_m = A_part
            v_po = A_Po_0
            v_n = A_N_0.copy()
            cm = int(rng.integers(0, 1 << min(d_ns, 30)))
            for i in range(min(d_ns, 30)):
                if (cm >> i) & 1:
                    A_m ^= ns_Pz[i]; v_po ^= B_Po[i]; v_n ^= B_N[i]
            # Greedy 1-basis-vector descent to drive pop(v_po) <= 27 - k0!
            # Also slightly prefer A==1 on N & {L0_1==1} (so A&B kills N & {L0_1==1}!) and A==0 on N & {L0_1==0}!
            w_po = pop_u64(v_po)
            while True:
                cand_po = v_po ^ B_Po
                ws = lut[cand_po.view(np.uint8)].reshape(d_ns, 8).sum(axis=1)
                bi = int(ws.argmin())
                if int(ws[bi]) < w_po:
                    A_m ^= ns_Pz[bi]; v_po ^= B_Po[bi]; v_n ^= B_N[bi]; w_po = int(ws[bi])
                else:
                    break
            if k0 + w_po > 28:
                continue
            # Now solve B == 1 on Pz AND B == 0 on Po & {A==1}!
            Po_A1 = Po[eval_mask(XP[Po], A_m) == 1]
            P_cons = np.concatenate([Pz, Po_A1])
            y_cons = np.concatenate([np.ones(k0, dtype=np.int64), np.zeros(len(Po_A1), dtype=np.int64)])
            B_part = gf2_solve([pack(XP[P_cons, j]) for j in range(n + 1)], pack(y_cons))
            if B_part is None:
                continue
            ns_B = gf2_nullspace(XP[P_cons])
            dB = len(ns_B)
            # Evaluate B_part and ns_B on N (192 rows -> 3 uint64s) to pick BEST B minimizing |N & {L0 ^ A&B == 1}|!
            # Notice on N: q1_N = vn0 ^ (v_n & B_N)!
            BN_0 = eval_u64_N(B_part)
            BN_b = np.zeros((dB, 3), dtype=np.uint64)
            for i, mv in enumerate(ns_B):
                BN_b[i] = eval_u64_N(mv) & v_n  # flip mask on q1_N!
            q1_N0 = vn0 ^ (v_n & BN_0)
            use_B = list(range(min(dB, 11)))
            V_q = q1_N0.reshape(1, 3)
            for i in use_B:
                V_q = np.vstack([V_q, V_q ^ BN_b[i]])
            wts_N = lut[V_q.view(np.uint8)].reshape(len(V_q), 24).sum(axis=1)
            bk = int(wts_N.argmin())
            neg_surv = int(wts_N[bk])
            B_m = B_part
            for bi, i in enumerate(use_B):
                if (bk >> bi) & 1:
                    B_m ^= ns_B[i]
            n_valid_q1 += 1
            if 63 + neg_surv <= 130:
                q1_v = eval_mask(X_aug, L0_1) ^ (eval_mask(X_aug, A_m) & eval_mask(X_aug, B_m))
                S_idx = np.flatnonzero(q1_v == 1)
                assert np.all(q1_v[P_idx] == 1)
                hit = test_q1_for_stump(L0_1, A_m, B_m, S_idx)
                if hit is not None:
                    return

    print(f"Done in {time.time()-t0:.1f}s: valid_q1={n_valid_q1}, best_S={best_S}, best_D={best_D}, best_w2={best_w2}")


if __name__ == "__main__":
    main()
