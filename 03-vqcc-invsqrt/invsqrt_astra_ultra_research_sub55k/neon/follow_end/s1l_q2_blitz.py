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
    """Test whether rank-1 quadratic L0 ^ (La & Lb) == ys on Xs (m_s x 31).
    Uses pre-reduced linear basis for Xs so each La trial only eliminates <= 30 new columns!"""
    m_s, nc = Xs.shape
    n = nc - 1
    bs = [pack(Xs[:, j]) for j in range(nc)]
    ys_pk = pack(ys)
    # Pre-reduce the linear columns bs!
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
    # Pre-reduce ys_pk against base_piv!
    y_rem = ys_pk
    y_part = 0
    while y_rem:
        p = y_rem.bit_length() - 1
        if p not in base_piv:
            break
        a, b = base_piv[p]
        y_rem ^= a; y_part ^= b
    if y_rem == 0:
        return (y_part, 0, 0)
    # Also keep ordered list of pivot bit positions to quickly reduce any new column
    # Actually dict lookup by bit_length()-1 is super fast in Python!
    def reduce_by_base(w):
        m_v = 0
        while w:
            p = w.bit_length() - 1
            entry = base_piv.get(p)
            if entry is None:
                break
            w ^= entry[0]
            m_v ^= entry[1]
        return w, m_v

    # Wait: even better, reduce ALL non-base pivots!
    # Precompute bitmask of pivot positions vs non-pivot positions? No, base_piv already reduces top-down!
    # Wait: if we reduce top-down ONLY stopping when p not in base_piv, lower pivot bits might remain!
    # Fix: compute full RREF of base_piv once!
    rref = {}
    for p in sorted(base_piv.keys()):
        w, m_v = base_piv[p]
        for q in sorted(rref.keys(), reverse=True):
            if (w >> q) & 1:
                w ^= rref[q][0]
                m_v ^= rref[q][1]
        rref[p] = (w, m_v)
    # Re-reduce upwards so each rref[p] has NO other pivot bit set!
    piv_list = sorted(rref.keys(), reverse=True)
    # Now to project ANY vector w onto the quotient space mod span(bs), simply XOR rref[p] for every pivot bit p set in w!
    # Precompute for each variable column j (1..n): just b_j!
    # Even faster: compress every vector to the (m_s - len(rref)) NON-PIVOT bit positions!!
    # That turns 73-bit elimination into (73 - 31) = 42-bit elimination!!
    piv_set = set(piv_list)
    free_rows = [r for r in range(m_s) if r not in piv_set]
    d_q = len(free_rows)  # e.g. 73 - 31 = 42!
    # For each pivot row p, compute its projection onto free_rows (d_q-bit int)!
    # Wait: in RREF, row p has bit p = 1, all other pivot bits = 0, and some free_rows bits = rref_free[p]!
    # So eliminating pivot p from any vector v just XORs rref_free[p] into v_free iff bit p of v is 1!
    def extract_bits(val, positions):
        res = 0
        for i, pos in enumerate(positions):
            if (val >> pos) & 1:
                res |= 1 << i
        return res

    # Map row r in 0..m_s-1 to a d_q-bit quotient vector q_row[r]!
    q_row = [0] * m_s
    for i, r in enumerate(free_rows):
        q_row[r] = 1 << i
    for p, (w, _) in rref.items():
        q_row[p] = extract_bits(w, free_rows)

    # Now the quotient projection of ANY subset S (represented as a bitmask over 0..m_s-1) is just XOR_{r in S} q_row[r]!!
    # Even better: precompute for each column j=1..n the table of q_row[r] for r where Xs[r, j] == 1!
    # Wait: for a given La (with bitmask va over 0..m_s-1), the vector (va & bs[j]) has quotient projection:
    #   Q(va & bs[j]) = XOR_{r: va[r]==1 and Xs[r,j]==1} q_row[r]!!
    # Let's pack q_row as a numpy uint64 array of shape (m_s,) and Xs_bool (m_s, n)!
    # Wait: d_q <= 64, so uint64 holds the ENTIRE quotient vector!
    assert d_q <= 64
    q_arr = np.array(q_row, dtype=np.uint64)
    y_q = int(np.bitwise_xor.reduce(q_arr[ys == 1])) if np.any(ys == 1) else 0
    if y_q == 0:
        sol = gf2_solve(bs, ys_pk)
        return (sol, 0, 0)

    # Precompute for each variable j=1..n: row_mask_j[r] = q_arr[r] if Xs[r, j] else 0!
    # Shape: (n, m_s) uint64!
    Q_mat = np.zeros((n, m_s), dtype=np.uint64)
    for j in range(n):
        Q_mat[j] = np.where(Xs[:, j + 1] == 1, q_arr, np.uint64(0))
    # Also pack Xs[:, 1:] as rows for quick va evaluation!
    # Even faster: sample random La masks, evaluate va (m_s bools), compute 30 quotient ints via XOR reduction!
    X_u8 = Xs.astype(np.uint8)
    for tr in range(trials):
        La = int(rng.integers(1, 1 << nc))
        # Fast va via bit-mask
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
        # XOR-reduce Q_mat[:, idx] across axis=1 -> 30 uint64s!
        q_cols = np.bitwise_xor.reduce(Q_mat[:, idx], axis=1)
        # Check if y_q is in span(q_cols)!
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
            # EXACT HIT!! Recover full (L0, La, Lb) via gf2_solve!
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
    q1_v = SC.projection(post, SC._fi_from_masks(n, SC.POST_Q1))
    s_idx = np.flatnonzero(q1_v == 1)
    Xs_all = X_aug[s_idx]
    ys_all = y_ge8[s_idx]
    m = len(ys_all)

    rng = np.random.default_rng(777)

    # PART 1: Directly test the ALREADY FOUND |D|=28 mask=1832556271 (|w2==1|=73) + quick SA for |D|<=27!
    print("=== PART 1: FAST QUOTIENT-SPACE STUMP-CCZ SEARCH ON POST_Q1 (128 rows) ===")
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    nw = (m + 63) // 64
    cols_u64 = np.zeros((n + 1, nw), dtype=np.uint64)
    for j in range(n + 1):
        pv = pack(Xs_all[:, j])
        for wi in range(nw):
            cols_u64[j, wi] = (pv >> (64 * wi)) & ((1 << 64) - 1)
    y_u64 = np.zeros(nw, dtype=np.uint64)
    py = pack(ys_all)
    for wi in range(nw):
        y_u64[wi] = (py >> (64 * wi)) & ((1 << 64) - 1)

    def check_l0(mask, label="", trials_cap=12000):
        dis = eval_mask(Xs_all, mask) ^ ys_all
        dc = int(dis.sum())
        if dc > m // 2:
            mask ^= 1; dis ^= 1; dc = m - dc
        D_idx = np.flatnonzero(dis == 1)
        A_idx = np.flatnonzero(dis == 0)
        ns_D = gf2_nullspace(Xs_all[D_idx])
        dD = len(ns_D)
        if dD == 0:
            return None, 999
        B_A = np.array([eval_mask(Xs_all[A_idx], mv) for mv in ns_D], dtype=np.int64)
        na = len(A_idx)
        nwa = (na + 63) // 64
        BA_u64 = np.zeros((dD, nwa), dtype=np.uint64)
        for i in range(dD):
            pv = pack(B_A[i])
            for wi in range(nwa):
                BA_u64[i, wi] = (pv >> (64 * wi)) & ((1 << 64) - 1)
        use = np.arange(dD) if dD <= 14 else rng.choice(dD, 14, replace=False)
        V = np.zeros((1, nwa), dtype=np.uint64)
        for u_i in use:
            V = np.vstack([V, V ^ BA_u64[u_i]])
        wt = lut[V.view(np.uint8)].sum(axis=1)
        order = np.argsort(wt)[::-1]
        best_tot = dc + (na - int(wt[order[0]]))
        print(f"  {label} |D|={dc}, dim(ns_D)={dD}, best |w2==1|={best_tot} ({time.time()-t0:.2f}s)")
        for ck in order[:8]:
            tot = dc + (na - int(wt[ck]))
            if tot > 74:
                break
            w2 = 1
            for bi, u_i in enumerate(use):
                if (int(ck) >> bi) & 1:
                    w2 ^= ns_D[u_i]
            sub = np.flatnonzero(eval_mask(Xs_all, w2) == 1)
            tr_n = trials_cap if tot <= 71 else min(trials_cap, 20000)
            res = fast_rank1_test(Xs_all[sub], dis[sub], rng, trials=tr_n)
            if res is not None:
                L0, La, Lb = res
                pred = eval_mask(Xs_all, mask) ^ (eval_mask(Xs_all, w2) & (eval_mask(Xs_all, L0) ^ (eval_mask(Xs_all, La) & eval_mask(Xs_all, Lb))))
                assert np.array_equal(pred, ys_all)
                print(f"\n>>> JACKPOT!! EXACT 3.5-T STUMP-CCZ q2 ON POST_Q1 FOUND!! (-0.5 T DROP-IN!!)")
                print(f"    |D|={dc}, |w2==1|={len(sub)}, elapsed={time.time()-t0:.2f}s")
                print(f"    L0_base={mask}, w2={w2}, L0={L0}, La={La}, Lb={Lb}")
                v_w2, v_la, v_lb = w2 >> 1, La >> 1, Lb >> 1
                indep = (v_w2 != 0) and (v_la != 0) and (v_lb != 0) and (v_w2 != v_la) and (v_w2 != v_lb) and (v_la != v_lb) and ((v_w2 ^ v_la ^ v_lb) != 0)
                print(f"    indep={indep}")
                return (mask, w2, L0, La, Lb), tot
        return None, best_tot

    # First test mask=1832556271 from s1k!
    hit, bt = check_l0(1832556271, "seed_s1k", trials_cap=20000)
    if hit is not None:
        return

    # Now run fast SA / random-restart 1+2-bit descent on L0_base for BOTH y_ge8 (q2) AND y_k8 (q_8) on POST_Q1!
    def popcnt(u):
        return int(lut[u.view(np.uint8)].sum())

    seen = {1832556271}
    best_d = 28
    t_end = time.time() + 25.0
    rs = 0
    while time.time() < t_end:
        rs += 1
        # Exact 29-row solve start -> starts around dc ~ 35-45!
        pick = rng.choice(m, 30, replace=False)
        Xp = Xs_all[pick]
        mask = gf2_solve([pack(Xp[:, j]) for j in range(n + 1)], pack(ys_all[pick]))
        if mask is None:
            mask = int(rng.integers(0, 1 << (n + 1)))
        cur = y_u64.copy()
        for j in range(n + 1):
            if (mask >> j) & 1:
                cur ^= cols_u64[j]
        dc = popcnt(cur)
        if dc > m // 2:
            mask ^= 1; cur ^= cols_u64[0]; dc = m - dc
        # Greedy 1-bit + 2-bit descent
        while True:
            cands = cur ^ cols_u64
            wts = lut[cands.view(np.uint8)].sum(axis=1)
            wts = np.minimum(wts, m - wts)
            bi = int(wts.argmin())
            if int(wts[bi]) < dc:
                mask ^= (1 << bi); cur = cur ^ cols_u64[bi]; dc = popcnt(cur)
                if dc > m // 2: mask ^= 1; cur ^= cols_u64[0]; dc = m - dc
            elif dc <= 36:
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
                        if dc > m // 2: mask ^= 1; cur ^= cols_u64[0]; dc = m - dc
                        found2 = True
                        break
                if found2:
                    continue
                break
            else:
                break
        if dc <= 29 and mask not in seen:
            seen.add(mask)
            if dc < best_d:
                best_d = dc
            hit, bt = check_l0(mask, f"rs={rs}", trials_cap=16000)
            if hit is not None:
                return
    print(f"PART 1 finished in {time.time()-t0:.1f}s (rs={rs}, seen_d<=29={len(seen)}, best_d={best_d})")

if __name__ == "__main__":
    main()
