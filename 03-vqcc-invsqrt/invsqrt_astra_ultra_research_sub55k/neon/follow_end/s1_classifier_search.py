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

def pack(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")

def gf2_nullspace(M):
    """Return basis vectors (as bitmasks of length n_cols) of right nullspace of binary M (m x n)."""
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

def solve_linear_system(cols_pk, target_pk):
    return gf2_solve(cols_pk, target_pk)

def eval_mask(X_aug, mask):
    # X_aug is (m, n+1) with col 0 = 1
    out = np.zeros(X_aug.shape[0], dtype=np.int64)
    mm = mask
    j = 0
    while mm:
        if mm & 1:
            out ^= X_aug[:, j]
        mm >>= 1
        j += 1
    return out

def main():
    t0 = time.time()
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P_v, D_in, k_orig = adjust_pre_div2(x)
    u = 2 * P_v + correction()[(P_v >> 7) + 2048]
    y, rem = adjusted(q_in, u, k_route)
    v_arr = q_in - 128
    post = cols(y, 25) + cols(v_arr, 3) + cols(rem, 2)
    n = len(post)  # 30
    X = np.column_stack(post).astype(np.int64)  # 255 x 30
    X_aug = np.column_stack([np.ones(255, dtype=np.int64), X])  # 255 x 31
    y_ge8 = (k_route >= 8).astype(np.int64)
    y_eq8 = (k_route == 8).astype(np.int64)
    y_eq9 = (k_route == 9).astype(np.int64)

    print(f"n_signals={n}, rows={len(x)}, k=7:{np.sum(k_route==7)}, k=8:{np.sum(k_route==8)}, k=9:{np.sum(k_route==9)}")

    # 1. Check if p2 ([k==8] vs [k==9] on x=1..63) is linear!
    sub63 = np.flatnonzero(k_route >= 8)
    cols63 = [pack(X_aug[sub63, j]) for j in range(n + 1)]
    sol_p2_lin = solve_linear_system(cols63, pack(y_eq9[sub63]))
    print("1. Linear p2 on k>=8 (63 rows):", sol_p2_lin)

    # 2. Check affine subspace vanishing on k==9 (12 rows) -> 19-dim space!
    # A hyperplane H(x)=1 on all k==9 means (H ^ 1) vanishes on all k==9.
    ns9 = gf2_nullspace(X_aug[k_route == 9])
    print(f"2. Nullspace of k==9 (12 rows) in 31-dim affine space: dim={len(ns9)}")
    # Evaluate all 19 basis vectors on all 255 rows (especially k!=9, 243 rows)
    neg9_idx = np.flatnonzero(k_route != 9)
    B9 = np.array([eval_mask(X_aug[neg9_idx], m) for m in ns9], dtype=np.int64)  # 19 x 243
    # A linear form L is 1 on all k==9 iff L = 1 ^ sum(c_i * ns9[i])!
    # So on neg9, L == 1 iff sum(c_i * B9[i]) == 0!
    # Wait: if we want L1 & L2 & ... & Lk == 0 on ALL neg9 (i.e. exact separation of k==9!):
    # That means for every row r in neg9, AT LEAST ONE of the k linear forms in span(B9) is 1!
    # Check minimum number of hyperplanes H1 & H2 & ... & Hk to separate k==9 from k in {7,8} (243 rows)!
    # With k=2: H1 & H2 == 0 on all 243 neg9 rows means (v1 | v2) == all 1s (243 ones)!
    # Pack B9 rows as 243-bit ints!
    b9_pk = [pack(B9[i]) for i in range(len(ns9))]
    all243 = (1 << len(neg9_idx)) - 1
    # Exhaustive check: how many 1s can a single vector in span(B9) have? (Wait: 2^19 = 524,288, fast in numpy!)
    # Actually let's check random/greedy AND exact 2-hyperplane cover!
    # First check max weight of single vector in span(B9) via fast Gray code or numpy!
    # Wait: 2^19 is 524k ints, takes 0.3s in Python if we pack! Even faster: check best single hyperplane + pairs.
    rng = np.random.default_rng(123)
    # Build all 2^19 vectors? 524288 x 4 uint64 = 16 MB! Super tiny!
    d9 = len(ns9)
    B9_u64 = np.zeros((d9, 4), dtype=np.uint64)
    for i in range(d9):
        v = b9_pk[i]
        for w_i in range(4):
            B9_u64[i, w_i] = (v >> (64 * w_i)) & ((1 << 64) - 1)
    # Gray code or vectorized doubling
    V = np.zeros((1, 4), dtype=np.uint64)
    for i in range(d9):
        V = np.vstack([V, V ^ B9_u64[i]])
    # Popcount of each of the 2^19 vectors
    # Use byte LUT
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    wt = lut[V.view(np.uint8)].sum(axis=1)
    best1 = int(wt.argmax())
    print(f"   Best single hyperplane containing k==9 kills {wt[best1]}/243 neg rows (leaves {243 - wt[best1]} neg rows)")
    # Count how many leave <= 90 neg rows
    good1 = np.flatnonzero(wt >= 145)
    print(f"   Hyperplanes killing >=145/243: {len(good1)}")
    # Check best 2 hyperplanes (H1 & H2): keep top 4000 hyperplanes by weight and check pairwise OR!
    top_idx = np.argsort(wt)[-2000:]
    Vt = V[top_idx]
    best2_kill = 0
    best2_pair = None
    for i in range(len(top_idx)):
        ors = Vt[i] | Vt[i+1:]
        if len(ors) == 0:
            continue
        w2 = lut[ors.view(np.uint8)].sum(axis=1)
        m_i = int(w2.argmax())
        if w2[m_i] > best2_kill:
            best2_kill = int(w2[m_i])
            best2_pair = (int(top_idx[i]), int(top_idx[i + 1 + m_i]))
    print(f"   Best 2 hyperplanes containing k==9 (from top 2000) kill {best2_kill}/243 neg rows (leaves {243 - best2_kill} neg rows!)")

    # Even better: if 2 hyperplanes leave <= 20 neg rows, check if a 3rd hyperplane kills ALL remaining!
    # Wait: for ANY pair (i, j) that kills >= 210/243, check if ANY vector in V covers the uncovered bits!
    # Even simpler: solve a linear system on the surviving (12 + rem) rows!
    def idx_to_mask(idx, basis):
        m = 1  # constant 1 so it equals 1 on k==9!
        for bit_i, bv in enumerate(basis):
            if (idx >> bit_i) & 1:
                m ^= bv
        return m

    m1 = idx_to_mask(best2_pair[0], ns9)
    m2 = idx_to_mask(best2_pair[1], ns9)
    surv2 = np.flatnonzero((eval_mask(X_aug, m1) & eval_mask(X_aug, m2)) == 1)
    print(f"   Best pair leaves {len(surv2)} total rows ({np.sum(k_route[surv2]==9)} k=9 + {np.sum(k_route[surv2]!=9)} neg)")
    cols_s2 = [pack(X_aug[surv2, j]) for j in range(n + 1)]
    sol3 = solve_linear_system(cols_s2, pack(y_eq9[surv2]))
    print(f"   3rd linear form exact on those {len(surv2)} rows? {sol3 is not None}!")
    if sol3 is not None:
        print(f"   >>> EXACT 2-TOFFOLI [k==9] = H1 & H2 & H3 FOUND!! (m1={m1}, m2={m2}, m3={sol3})")

    # Wait: check if a SINGLE hyperplane H1 + rank-1 quadratic (2 T total) separates k==9!
    # Wait: H1 & H2 & H3 IS ALREADY 2 T (H1&H2 into t, then t&H3, or and3(H1,H2,H3) = 2 T)!
    # Can H1 & H2 alone (1 T!!) separate k==9? Check if best2_kill == 243 across a wider search!
    # Also check: for ANY single hyperplane in V killing >= 150, does a rank-1 quadratic work? Still 2 T (1 for H1, 1 for quad -> wait: H1 & (L0 ^ A&B) is 2 T!).
    # Wait: can k==9 be separated by a SINGLE rank-1 quadratic L0 ^ A & B (1.0 T!!)?
    # Test! If L0 ^ A & B == y_eq9 on all 255 rows, then on A==0, L0 == y_eq9!
    # That means L0 ^ y_eq9 vanishes on A==0, i.e., there exists L0 such that (L0 ^ y_eq9) is contained in {A==1},
    # i.e. rank of A & B: y_eq9 ^ L0 = A & B!
    # Since A & B has weight ~64 or <=128, wait: for any L0 (2^31 choices), y_eq9 ^ L0 is an affine shift of y_eq9!
    # Wait: for A & B to equal y_eq9 ^ L0, the set S = {x : (y_eq9 ^ L0)(x) == 1} must be an AFFINE SUBSPACE intersection {A==1, B==1}!
    # Check: can we find rank-1 q for y_eq9? Let's test if k==9 has a rank-1 quadratic on 255 rows (unlikely since 255 >> 90, but test!).

    # 3. NOW CHECK: On k>=8 (63 rows) vs k==7 (192 rows):
    # Can we find a RANK-1 q1 + RANK-2 q2 (saving -1.0 T vs baseline rank-1 + rank-3!)?!
    print("\n=== 3. SEARCH FOR RANK-1 q1 + RANK-2 q2 FOR [k>=8] (255 rows, 30 wires) ===")
    # Strategy:
    # A rank-1 q1 = 1 ^ (A & B) (or L0 ^ A & B) covers ALL 63 rows of k>=8 iff:
    # For q1 = 1 ^ (A & B): A & B == 0 on ALL 63 rows of k>=8!
    # Wait: in general, q1 = L0 ^ (A & B) == 1 on all 63 rows of k>=8 iff:
    # on {x in k>=8 : L0(x) == 0}, BOTH A(x) == 1 AND B(x) == 1!
    # AND on {x in k>=8 : L0(x) == 1}, A(x) & B(x) == 0!
    # Wait: how did baseline POST_Q1 leave 128 survivors (63 pos + 65 neg)?
    # Check POST_Q1 structure!
    from scale import POST_Q1, _fi_from_masks, projection
    q1_base = _fi_from_masks(n, POST_Q1)
    q1_v = projection(post, q1_base)
    print(f"Baseline POST_Q1: {int(q1_v.sum())} survivors ({int(q1_v[y_ge8==1].sum())} pos, {int(q1_v[y_ge8==0].sum())} neg)")
    # Look at POST_Q1 = (L0, A, B): evaluate L0, A, B on k>=8!
    L0_b = eval_mask(X_aug, POST_Q1[0])
    A_b = eval_mask(X_aug, POST_Q1[1])
    B_b = eval_mask(X_aug, POST_Q1[2])
    print("  Baseline POST_Q1 on k>=8: sum(L0=0)=", int(np.sum(L0_b[y_ge8==1]==0)),
          "sum(A=1)=", int(np.sum(A_b[y_ge8==1]==1)), "sum(B=1)=", int(np.sum(B_b[y_ge8==1]==1)))

    # HUGE INSIGHT ON HOW TO FIND MINIMUM-SURVIVOR RANK-1 q1 COVERING k>=8 (63 rows)!!
    # Pick ANY random linear form A (or A such that A==0 on ~35-45 rows of k>=8, so A==1 on ONLY <= 25 rows of k>=8!!)!
    # WAIT A SECOND!! READ THAT AGAIN!!
    # If A == 1 on ONLY m <= 25 rows of k>=8 (63 rows -> typical random A has 31 rows with A==1, easy to get <= 22 rows!!):
    # Wait: we want L0 ^ (A & B) == 1 on ALL 63 rows of k>=8!
    # - On {k>=8, A==0}: we NEED L0 == 1! (That's ~40 rows -> if >31 rows, L0 == 1 is infeasible unless L0 = const 1!
    #   AND IF L0 == const 1, THEN L0 == 1 AUTOMATICALLY ON ALL A==0 ROWS!!
    #   WAIT: if L0 = const 1, then on {k>=8, A==1} we need B == 0!
    #   Since {k>=8, A==1} has <= 25 rows in 31 dims, there is a (31 - 25) = 6-DIMENSIONAL space of linear forms B that vanish on ALL {k>=8, A==1}!!
    #   Then q1 = 1 ^ (A & B) is GUARANTEED == 1 on ALL 63 rows of k>=8!
    #   AND on k==7 (192 rows): A==1 on ~96 rows, B==1 on ~48 of those -> kills ~48 rows, leaving ~144+63 = ~207 rows? No, wait:
    #   If L0 is NOT const 1: suppose A == 0 on ONLY <= 25 rows of k>=8, AND A == 1 on ~38 rows!
    #   No, if A == 0 on <= 25 rows of k>=8, then we can pick ANY L0 in the (31 - 25)-dim space where L0 == 1 on {k>=8, A==0}!
    #   Then on {k>=8, A==1}, L0 is 0 on ~19 rows and 1 on ~19 rows -> wait: we need B == (1 ^ L0) on ALL 38 rows of {k>=8, A==1} (38 > 31, usually infeasible)!
    #   INSTEAD: Pick A so that on {k>=8, A==0} there are ~25 rows, pick L0 == 1 there (6-dim space), OR pick B first so A==1 AND L0==0 has <= 28 rows?
    #   WAIT: Look at baseline POST_Q1 above! It will immediately show us WHICH regime works (probably L0==0 on ~25 rows, where A==1 AND B==1, and L0==1 on ~38 rows where A&B==0 -> i.e. A==0 on ~25 of them and B==0 on the other ~13!!)!
    print("  Baseline POST_Q1 breakdown on k>=8 (63 rows):")
    for l0v in (0, 1):
        for av in (0, 1):
            for bv in (0, 1):
                cnt = int(np.sum((L0_b[y_ge8==1]==l0v) & (A_b[y_ge8==1]==av) & (B_b[y_ge8==1]==bv)))
                if cnt:
                    print(f"    (L0={l0v}, A={av}, B={bv}): {cnt}")

    # Now let's check: how small can survivors of a rank-1 q1 be, AND does a rank-2 q2 exist on it?!
    # Recall: on m survivors (63 pos + r neg), a rank-2 quadratic q2 = L0 ^ (L1 & R1) ^ (L2 & R2)
    # has 31 + 30 + 30 = 91 columns! So if m <= 95..105 (or even m <= 115 with good L1, L2!), rank-2 q2 CAN EXIST!!
    # Let's test BOTH:
    # (a) First test on baseline's 128 survivors if rank-2 q2 exists (random L1, L2 trials)
    # (b) Search for MUCH BETTER rank-1 q1 with <= 95..105 survivors!
    # How to construct a low-survivor rank-1 q1 = L0 ^ (A & B) that is 1 on all 63 k>=8 rows:
    # Method: Pick random linear L0. Partition the 63 k>=8 rows into:
    #   Z = {k>=8 : L0 == 0} (size z_cnt)
    #   O = {k>=8 : L0 == 1} (size 63 - z_cnt)
    # We need A == 1 AND B == 1 on ALL of Z, AND A & B == 0 on ALL of O!
    # Pick L0 with z_cnt <= 24 (easy by sampling random L0!).
    # Wait: if z_cnt <= 20, the affine space {A : A==1 on Z} has dim >= 31 - 20 = 11!
    # Pick A in {A : A==1 on Z} minimizing |{x in O : A(x)==1}|!
    # Let O_A = {x in O : A(x)==1}. If |Z| + |O_A| <= 30, then {B : B==1 on Z and B==0 on O_A} IS NON-EMPTY!!
    # Then pick B in that space minimizing survivors on k==7 (192 rows)!!
    # WAIT A SECOND!! THAT'S SO CLEAN AND FAST!!
    # Let's check what survivor count this achieves on 255 rows!!

    X_pos = X_aug[y_ge8 == 1]  # 63 x 31
    X_neg = X_aug[y_ge8 == 0]  # 192 x 31
    best_q1 = (int(q1_v.sum()), POST_Q1)
    q1_candidates = []

    for trial in range(400):
        # Pick random L0 with small |Z| on X_pos
        best_l0 = None
        best_z = 99
        for _ in range(30):
            m_l0 = int(rng.integers(1, 1 << (n + 1)))
            v_p = eval_mask(X_pos, m_l0)
            zc = int(np.sum(v_p == 0))
            if zc > 31:
                m_l0 ^= 1
                zc = 63 - zc
            if 10 <= zc <= 22 and zc < best_z:
                best_z = zc
                best_l0 = m_l0
        if best_l0 is None:
            continue
        v_p = eval_mask(X_pos, best_l0)
        Z_idx = np.flatnonzero(v_p == 0)
        O_idx = np.flatnonzero(v_p == 1)
        # Nullspace of X_pos[Z_idx]: A = 1 ^ lin_comb(ns_Z) is == 1 on all Z!
        ns_Z = gf2_nullspace(X_pos[Z_idx])
        if len(ns_Z) < 5:
            continue
        # Evaluate ns_Z on O_idx and X_neg
        B_O = np.array([eval_mask(X_pos[O_idx], m) for m in ns_Z], dtype=np.int64)  # d x |O|
        B_N = np.array([eval_mask(X_neg, m) for m in ns_Z], dtype=np.int64)         # d x 192
        v_n_l0 = eval_mask(X_neg, best_l0)
        # Sample combinations in ns_Z to find A with |O_A| <= 30 - |Z|
        dZ = len(ns_Z)
        max_oa = 29 - len(Z_idx)
        for _ in range(80):
            c_bits = int(rng.integers(1, 1 << dZ))
            # compute A on O_idx: A = 1 ^ xor_i c_bits_i B_O[i]
            oa_vec = np.ones(len(O_idx), dtype=np.int64)
            m_A = 1
            for bi in range(dZ):
                if (c_bits >> bi) & 1:
                    oa_vec ^= B_O[bi]
                    m_A ^= ns_Z[bi]
            oa_cnt = int(oa_vec.sum())
            if oa_cnt > max_oa:
                continue
            # Solve for B: B==1 on Z_idx, B==0 on O_idx[oa_vec==1]
            O_A_rows = X_pos[O_idx[oa_vec == 1]]
            M_B = np.vstack([X_pos[Z_idx], O_A_rows])
            t_B = np.concatenate([np.ones(len(Z_idx), dtype=np.int64), np.zeros(oa_cnt, dtype=np.int64)])
            cols_B = [pack(M_B[:, j]) for j in range(n + 1)]
            sol_B = solve_linear_system(cols_B, pack(t_B))
            if sol_B is None:
                continue
            # Also check nullspace of M_B to minimize survivors on X_neg!
            ns_B = gf2_nullspace(M_B)
            a_neg = eval_mask(X_neg, m_A)
            b_neg_base = eval_mask(X_neg, sol_B)
            # q1 on X_neg = v_n_l0 ^ (a_neg & b_neg)
            # We want minimum sum(v_n_l0 ^ (a_neg & b_neg))!
            # Flipping basis vector u in ns_B flips b_neg on u_neg, which flips q1 on a_neg & u_neg!
            if len(ns_B) <= 10:
                u_negs = [eval_mask(X_neg, mb) & a_neg for mb in ns_B]
                base_q1_n = v_n_l0 ^ (a_neg & b_neg_base)
                # Fast enum over 2^len(ns_B) (<= 1024)
                best_neg = int(base_q1_n.sum())
                best_mb = sol_B
                cur = base_q1_n.copy()
                cur_m = sol_B
                # Gray code
                for step in range(1, 1 << len(ns_B)):
                    bit = (step & -step).bit_length() - 1
                    cur ^= u_negs[bit]
                    cur_m ^= ns_B[bit]
                    sc = int(cur.sum())
                    if sc < best_neg:
                        best_neg = sc
                        best_mb = cur_m
                tot_surv = 63 + best_neg
            else:
                tot_surv = 63 + int((v_n_l0 ^ (a_neg & b_neg_base)).sum())
                best_mb = sol_B
            if tot_surv < best_q1[0]:
                best_q1 = (tot_surv, (best_l0, m_A, best_mb))
                print(f"  [trial {trial}] NEW BEST rank-1 q1: {tot_surv} survivors ({tot_surv-63} neg, |Z|={len(Z_idx)}, |O_A|={oa_cnt}, dim_B={len(ns_B)})")
            if tot_surv <= 108:
                q1_candidates.append((tot_surv, (best_l0, m_A, best_mb)))

    print(f"Best rank-1 q1 found: {best_q1[0]} survivors (baseline 128), candidates <=108: {len(q1_candidates)} (elapsed {time.time()-t0:.1f}s)")

    # 4. TEST IF RANK-2 q2 EXISTS ON OUR BEST q1 CANDIDATES!!
    # Remember: on m survivors (e.g. m <= 105!), a rank-2 q2 = L0 ^ (L1 & R1) ^ (L2 & R2)
    # has 31 + 30 + 30 = 91 linear columns (1-1=90) for a fixed pair (L1, L2)!
    # Even better: pick L1 randomly, then L2 randomly -> probability of spanning y_ge8[surv] is 2^{-(m - rank)}!
    # Wait: if m <= 90, rank is ~89 -> ALMOST EVERY RANDOM (L1, L2) SUCCEEDS IMMEDIATELY!!
    print("\n=== 4. TEST RANK-2 q2 ON TOP q1 CANDIDATES ===")
    q1_candidates.append(best_q1)
    q1_candidates.sort(key=lambda z: z[0])
    seen = set()
    tested = 0
    for surv_cnt, masks in q1_candidates:
        if masks in seen:
            continue
        seen.add(masks)
        tested += 1
        if tested > 10:
            break
        q1_v_c = eval_mask(X_aug, masks[0]) ^ (eval_mask(X_aug, masks[1]) & eval_mask(X_aug, masks[2]))
        assert np.all(q1_v_c[y_ge8 == 1] == 1)
        rows = np.flatnonzero(q1_v_c == 1)
        sub_aug = X_aug[rows]  # m x 31
        y_sub = y_ge8[rows]
        base_cols = [pack(sub_aug[:, j]) for j in range(n + 1)]
        y_pk = pack(y_sub)
        found = None
        for tr in range(200):
            L1 = int(rng.integers(1, 1 << (n + 1)))
            L2 = int(rng.integers(1, 1 << (n + 1)))
            v1 = eval_mask(sub_aug, L1)
            v2 = eval_mask(sub_aug, L2)
            cols2 = base_cols + [pack(v1 & sub_aug[:, j]) for j in range(1, n + 1)] + [pack(v2 & sub_aug[:, j]) for j in range(1, n + 1)]
            sol = solve_linear_system(cols2, y_pk)
            if sol is not None:
                found = (L1, L2, tr)
                break
        print(f"  q1 surv={surv_cnt}: rank-2 q2 found? {found}")
        if found is not None:
            print(f"  >>> BREAKTHROUGH!! RANK-1 q1 + RANK-2 q2 FOUND! q1={masks}, L1={found[0]}, L2={found[1]} (trial {found[2]})!!")
            break

    # 5. ALSO CHECK SPLIT TREE ON POST 30-WIRE SIGNALS (for BOTH g=[k>=8] AND F[0]^=[k==8]!)
    print("\n=== 5. CHECK SPLIT TREE ON POST 30-WIRE SIGNALS ===")
    # Remember: we ALREADY want BOTH [k==9] (12 rows) and [k==8] (51 rows) from e=[k>=7] (255 rows)!
    # Check if [k==8] (51 rows) vs [k!=8] (204 rows) can be separated by:
    # (a) 1 linear split + rank-1 leaves, OR
    # (b) 1 rank-1 q1 + 1 rank-1 q2 (2 T for q1+q2?! Wait: check how low q1 survivors can go if target is ONLY k==8 (51 rows)!!):
    #     51 rows in 31 dims -> |Z| can be <= 15!!
    #     Wait: if [k==9] takes ONLY 2 T (H1 & H2 & H3) -> wait: with e, e & H1 & H2 & H3 = 3 T (vs 2 T for e + 1 T for... wait:
    #     let's check BOTH!).
    # Test minimum survivors of a single rank-1 q1_8 covering ONLY k==8 (51 rows, 204 neg rows)!
    X_pos8 = X_aug[y_eq8 == 1]  # 51 x 31
    X_neg8 = X_aug[y_eq8 == 0]  # 204 x 31
    best_q1_8 = (255, None)
    for trial in range(250):
        best_l0 = None
        best_z = 99
        for _ in range(30):
            m_l0 = int(rng.integers(1, 1 << (n + 1)))
            v_p = eval_mask(X_pos8, m_l0)
            zc = int(np.sum(v_p == 0))
            if zc > 25:
                m_l0 ^= 1
                zc = 51 - zc
            if 6 <= zc <= 18 and zc < best_z:
                best_z = zc
                best_l0 = m_l0
        if best_l0 is None:
            continue
        v_p = eval_mask(X_pos8, best_l0)
        Z_idx = np.flatnonzero(v_p == 0)
        O_idx = np.flatnonzero(v_p == 1)
        ns_Z = gf2_nullspace(X_pos8[Z_idx])
        B_O = np.array([eval_mask(X_pos8[O_idx], m) for m in ns_Z], dtype=np.int64)
        v_n_l0 = eval_mask(X_neg8, best_l0)
        dZ = len(ns_Z)
        max_oa = 29 - len(Z_idx)
        for _ in range(60):
            c_bits = int(rng.integers(1, 1 << dZ))
            oa_vec = np.ones(len(O_idx), dtype=np.int64)
            m_A = 1
            for bi in range(dZ):
                if (c_bits >> bi) & 1:
                    oa_vec ^= B_O[bi]
                    m_A ^= ns_Z[bi]
            oa_cnt = int(oa_vec.sum())
            if oa_cnt > max_oa:
                continue
            M_B = np.vstack([X_pos8[Z_idx], X_pos8[O_idx[oa_vec == 1]]])
            t_B = np.concatenate([np.ones(len(Z_idx), dtype=np.int64), np.zeros(oa_cnt, dtype=np.int64)])
            sol_B = solve_linear_system([pack(M_B[:, j]) for j in range(n + 1)], pack(t_B))
            if sol_B is None:
                continue
            ns_B = gf2_nullspace(M_B)
            a_neg = eval_mask(X_neg8, m_A)
            b_neg_base = eval_mask(X_neg8, sol_B)
            if len(ns_B) <= 10:
                u_negs = [eval_mask(X_neg8, mb) & a_neg for mb in ns_B]
                cur = v_n_l0 ^ (a_neg & b_neg_base)
                best_neg = int(cur.sum())
                best_mb = sol_B
                cur_m = sol_B
                for step in range(1, 1 << len(ns_B)):
                    bit = (step & -step).bit_length() - 1
                    cur ^= u_negs[bit]
                    cur_m ^= ns_B[bit]
                    sc = int(cur.sum())
                    if sc < best_neg:
                        best_neg = sc
                        best_mb = cur_m
                tot_surv = 51 + best_neg
            else:
                tot_surv = 51 + int((v_n_l0 ^ (a_neg & b_neg_base)).sum())
                best_mb = sol_B
            if tot_surv < best_q1_8[0]:
                best_q1_8 = (tot_surv, (best_l0, m_A, best_mb))
    print(f"Best rank-1 q1_8 covering ONLY k==8 (51 rows): {best_q1_8[0]} survivors ({best_q1_8[0]-51} neg)")
    if best_q1_8[1] is not None:
        masks = best_q1_8[1]
        q1_v8 = eval_mask(X_aug, masks[0]) ^ (eval_mask(X_aug, masks[1]) & eval_mask(X_aug, masks[2]))
        rows = np.flatnonzero(q1_v8 == 1)
        sub_aug = X_aug[rows]
        y_sub = y_eq8[rows]
        base_cols = [pack(sub_aug[:, j]) for j in range(n + 1)]
        y_pk = pack(y_sub)
        # Test RANK-1 q2_8!! (If surv <= 65, rank-1 q2_8 has 31 + 30 = 61 cols!!)
        found1 = None
        for tr in range(500):
            L1 = int(rng.integers(1, 1 << (n + 1)))
            v1 = eval_mask(sub_aug, L1)
            cols1 = base_cols + [pack(v1 & sub_aug[:, j]) for j in range(1, n + 1)]
            if solve_linear_system(cols1, y_pk) is not None:
                found1 = (L1, tr)
                break
        print(f"  On {len(rows)} survivors of q1_8, rank-1 q2_8 found? {found1}")
        found2 = None
        if found1 is None:
            for tr in range(200):
                L1 = int(rng.integers(1, 1 << (n + 1)))
                L2 = int(rng.integers(1, 1 << (n + 1)))
                v1 = eval_mask(sub_aug, L1)
                v2 = eval_mask(sub_aug, L2)
                cols2 = base_cols + [pack(v1 & sub_aug[:, j]) for j in range(1, n + 1)] + [pack(v2 & sub_aug[:, j]) for j in range(1, n + 1)]
                if solve_linear_system(cols2, y_pk) is not None:
                    found2 = (L1, L2, tr)
                    break
            print(f"  On {len(rows)} survivors of q1_8, rank-2 q2_8 found? {found2}")
    print(f"Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
