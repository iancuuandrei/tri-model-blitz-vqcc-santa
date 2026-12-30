# SPDX-License-Identifier: Apache-2.0
"""Attack 3 Phase-1 Probe: Exact GF(2) algebraic analysis of Reverse NORM!
1. On skip's existing 34-swap U7 reverse shift, check if ANY additional zero-T degree-2
   erasure exists for P6, P5, P4, P2 (cutting the 2.75 T cleanup down toward 0.00 T!!).
2. Analyze the EXACT switch-difference subspace of each lane and check:
   - Which (a_k, b_k) pairs for k=1,3,4,5 live in the span of switch differences + X!
   - Whether postponing switches (using the 8 free qubits available after p9..b6 erase!)
     gives FREE (0.00 T) erasure of P6, P5, P4, P2!
   - Check also if U5 (1.00 T) or U6 (2.00 T) with extra recorded aux wires beats U7 (5.75 T)!
"""
import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parent.parent
SKIP = ARCH / "council58" / "skip"
for _p in (str(SKIP), str(SKIP / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Reverse shift routes from norm_root.py (in forward order; executed i = 16 down to 0 in reverse!)
ROUTES = (
    (
        [0, 7, [0]],
        [2, 5, [0]],
        [4, 3, [0]],
        [6, 1, [0]],
        [8, 9, [0, 5]],
        [0, 4, [2]],
        [0, 8, [0, 1, 2, 3, 4, 5]],
        [0, 10, [0, 1, 4, 5]],
        [2, 6, [0, 1, 2]],
        [2, 8, [1]],
        [2, 10, [2, 3, 4, 6]],
        [4, 6, [1]],
        [1, 3, [0, 1]],
        [5, 7, [0, 1]],
        [1, 5, [0, 1, 2]],
        [1, 9, [1, 2, 3, 6]],
        [3, 7, [0, 2]],
    ),
    (
        [7, 3, [2, 4]],
        [9, 1, [1, 2, 3, 6]],
        [9, 5, [0, 1, 2, 4]],
        [5, 3, [0, 1]],
        [9, 7, [1]],
        [4, 0, [1, 2]],
        [6, 2, [2]],
        [4, 2, [1]],
        [8, 0, [1, 2, 3, 6]],
        [8, 6, [0, 1]],
        [10, 0, [0, 1, 5, 6]],
        [10, 2, [0, 2, 3]],
        [2, 1, [0, 5]],
        [4, 5, [0, 6]],
        [6, 9, [0]],
        [8, 7, [0]],
        [10, 3, [0]],
    ),
)

def u_vals(k):
    f0, f1, f2, f3 = (k >> 0) & 1, (k >> 1) & 1, (k >> 2) & 1, (k >> 3) & 1
    return [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]

def simulate_switch_diffs(routes):
    """For each lane and each switch i (executed 16 -> 0), compute the EXACT linear map
    on the final unshifted data bits x[0..10] for every class k in 0..9!
    At class k, starting state on lane is [0]*k + [x_0, ..., x_{10-k}] (using final unshifted x_j, where x_j=0 for j > 10-k!).
    Wait: for each class k in 0..9, trace backwards from initial state [0]*k + [bit 0, ..., bit 10-k] -> final state [bit 0, ..., bit 10-k, 0, ..., 0]!
    Return diffs[lane][i] as a 10 x 11 binary matrix: row k gives which final bits x_j (j=0..10) are XORed into diff of switch i at class k!
    """
    diffs = [[], []]
    for lane in (0, 1):
        # Start state for each k: st[k][pos] = bitmask of final x_j (1 << j, or 0 for known zero!)
        st = []
        for k in range(10):
            row = [0] * k + [1 << j for j in range(11 - k)]
            st.append(row)
        lane_d = [None] * 17
        for i in range(16, -1, -1):
            a, b, idx = routes[lane][i]
            mat = np.zeros((10, 11), dtype=np.uint8)
            for k in range(10):
                uv = u_vals(k)
                ctrl = 0
                for j in idx:
                    ctrl ^= uv[j]
                if ctrl:
                    xor_mask = st[k][a] ^ st[k][b]
                    for bit in range(11):
                        if (xor_mask >> bit) & 1:
                            mat[k, bit] = 1
                    st[k][a], st[k][b] = st[k][b], st[k][a]
            lane_d[i] = mat
        # Verify final state is [1<<0, ..., 1<<(10-k), 0, ..., 0]!
        for k in range(10):
            expected = [1 << j for j in range(11 - k)] + [0] * k
            assert st[k] == expected, f"lane={lane} k={k} mismatch: {st[k]} vs {expected}"
        diffs[lane] = lane_d
    return diffs

def gf2_rref(M):
    M = M.copy().astype(np.uint8)
    m, n = M.shape
    pivs = []
    r = 0
    for c in range(n):
        p = -1
        for i in range(r, m):
            if M[i, c]: p = i; break
        if p < 0: continue
        M[[r, p]] = M[[p, r]]
        for i in range(m):
            if i != r and M[i, c]: M[i] ^= M[r]
        pivs.append((r, c))
        r += 1
    return M, pivs

def gf2_solve(A, b):
    """Solve A @ x = b over GF(2) where A is (m, n), b is (m,)."""
    Aug = np.column_stack([A.astype(np.uint8), b.astype(np.uint8)])
    Aug, pivs = gf2_rref(Aug)
    m, n = A.shape
    if any(pc == n for _, pc in pivs):
        return None
    for i in range(len(pivs), m):
        if Aug[i, n]:
            return None
    x = np.zeros(n, dtype=np.uint8)
    for r, pc in pivs:
        x[pc] = Aug[r, n]
    return x

def main():
    diffs = simulate_switch_diffs(ROUTES)
    # Every switch difference (plus linear X[2j+lane] = constant across k on live bits j <= 10-k!)
    # represents a 10x11 matrix M[k, j] where entries with j > 10-k are ALWAYS 0 (since x_j == 0 for j > 10-k)!
    # Let's check for EACH lane independently AND jointly:
    # For each class c in {1, 2, 3, 4, 5, 6, 7, 8}:
    # To erase P_{c+1} using a_c (even lane) and b_c (odd lane) with (a_c ^ P_c) * (b_c ^ P_c) = P_{c+1} (or similar):
    # We need:
    #   1. a_c is in the span of switch diffs + linear X_even
    #   2. At class k = c: a_c[c, :] == e_{10 - c} (the leading even bit x_{20 - 2c}!)
    #   3. At classes k > c: a_c[k, :] == 0 (automatic for j >= 10 - c since those bits are 0 for k > c!)
    #   4. AFTER erasing P_{c+1}, a_c MUST be degree-2 in (P_1..P_c, X_even)!
    #      Wait: what does "a_c is degree-2 in (P_1..P_c, X_even)" mean for the 10x11 matrix M[k, j]?!
    #      For each bit j = 0..10, the column M[0..10-j, j] (only defined on live classes k <= 10-j!)
    #      MUST be a linear combination of the available Q wires (after P_{c+1}..P_9 are erased) + constant 1!!
    #      Specifically, available Q wires when erasing P_{c+1} are:
    #        Q_wires_avail(c):
    #          c=8 (erasing P9): {1, P1, Q2, Q4, Q5, Q6, Q7, Q8}  (actually P1=Q1!)
    #          c=7 (erasing P8): {1, P1, Q2, Q4, Q5, Q6, Q7}
    #          c=6 (erasing P7): {1, P1, Q2, Q4, Q5, Q6}
    #          c=5 (erasing P6): {1, P1, Q2, Q4, Q5}
    #          c=4 (erasing P5): {1, P1, Q2, Q4}
    #          c=3 (erasing P4): {1, P1, Q2, P3?}  (Note P3 is NOT a wire in U7, wait: we DO have a2, b2 -> P3!)
    #          c=2 (erasing P3): {1, P1, Q2}
    #          c=1 (erasing P2): {1, P1}
    #      WAIT A SECOND!! Even stronger: for a_c * b_c == 0 on ALL k < c:
    #      We simply need for EVERY k < c: EITHER a_c[k, :] == 0 OR b_c[k, :] == 0!!
    #      (More generally, a_c[k] * b_c[k] can be ANY degree-2 function of Q_avail and X, or just 0!)

    # Let's FIRST check the simplest condition: for each lane (0=even, 1=odd) and each c in 1..8,
    # what vectors in span(switch_diffs[lane] + linear X) have row[c] == e_{10-c} and row[k] == 0 for k > c,
    # and on WHICH k < c are they zero, AND are their columns in span(Q_avail(c))?!
    # Also remember Q_avail(c) can be ANY basis of span(1, P1, Q2, ..., Q_c)!
    P_vec = {i: np.array([int(k >= i) for k in range(10)], dtype=np.uint8) for i in range(1, 10)}
    Q_vec = {
        '0': np.ones(10, dtype=np.uint8),
        '1': P_vec[1],
        '2': P_vec[2],
        '4': P_vec[4],
        '5': P_vec[5] ^ P_vec[3],
        '6': P_vec[6],
        '7': P_vec[7] ^ P_vec[3],
        '8': P_vec[8],
        '9': P_vec[9] ^ P_vec[3],
    }

    # Build basis of ALL live (k, j) entries (k + j <= 10, 65 entries!) for each lane:
    live_pairs = [(k, j) for k in range(10) for j in range(11 - k)]
    lp_idx = {kj: idx for idx, kj in enumerate(live_pairs)}
    N_live = len(live_pairs)  # 65

    for lane in (0, 1):
        print(f"\n================ LANE {lane} ({'EVEN' if lane==0 else 'ODD'}) ================")
        # Basis vectors: 17 switch diffs + 11 linear X_j (entry (k, j) = 1 for all k <= 10-j)
        B_cols = []
        B_names = []
        for i in range(17):
            v = np.zeros(N_live, dtype=np.uint8)
            for idx, (k, j) in enumerate(live_pairs):
                v[idx] = diffs[lane][i][k, j]
            B_cols.append(v)
            B_names.append(f"sw{i}")
        for j in range(11):
            v = np.zeros(N_live, dtype=np.uint8)
            for idx, (k, jj) in enumerate(live_pairs):
                if jj == j:
                    v[idx] = 1
            B_cols.append(v)
            B_names.append(f"x{2*j+lane}")
        B = np.column_stack(B_cols)  # (65, 28)

        # For each c in 1..8, test if we can synthesize a_c (for lane 0) / b_c (for lane 1) such that:
        #   - On k == c: row equals e_{10-c} (leading bit!)
        #   - On k > c: row equals 0 (all live entries k > c are 0!)
        #   - Every column j is in span(Q_avail(c)) (so a_c is degree-2 in Q_avail(c) and X, hence 0-T HMR erasable!)
        # Wait: even simpler! The constraint "column j is in span(Q_avail(c))" means the vector v
        # MUST lie in the subspace V_deg2(c) = span{ Q_m[k] * (jj == j) : m in Q_avail(c), j in 0..10 }!
        # So we just intersect span(B) with V_deg2(c), subject to row[c] == e_{10-c} and row[k>c] == 0!!
        avail_map = {
            1: ['0', '1'],
            2: ['0', '1', '2'],
            3: ['0', '1', '2'],          # (P3 not a wire unless we keep it!)
            4: ['0', '1', '2', '4'],
            5: ['0', '1', '2', '4', '5'],
            6: ['0', '1', '2', '4', '5', '6'],
            7: ['0', '1', '2', '4', '5', '6', '7'],
            8: ['0', '1', '2', '4', '5', '6', '7', '8'],
        }
        for c_cls in range(1, 9):
            q_keys = avail_map[c_cls]
            # Build columns of V_deg2(c): for each qk in q_keys and each j in 0..10
            D_cols = []
            D_names = []
            for qk in q_keys:
                qv = Q_vec[qk]
                for j in range(11):
                    v = np.zeros(N_live, dtype=np.uint8)
                    for idx, (k, jj) in enumerate(live_pairs):
                        if jj == j:
                            v[idx] = qv[k]
                    D_cols.append(v)
                    D_names.append(f"{qk}*x{2*j+lane}")
            D = np.column_stack(D_cols)
            # We want coeffs (alpha in GF(2)^28, beta in GF(2)^len(D_cols)) such that:
            #   (1) B @ alpha + D @ beta == 0   (so vector v = B @ alpha lies in V_deg2(c)!)
            #   (2) For all live (k, j) with k == c_cls: (B @ alpha)[idx] == int(j == 10 - c_cls)
            #   (3) For all live (k, j) with k > c_cls:  (B @ alpha)[idx] == 0
            # Note: ALSO check without condition (3) if only leading bit matters, wait: k > c MUST be 0 for (a^Pc)(b^Pc)=P_{c+1}!
            rows_eq = []
            rhs_eq = []
            # Condition (1)
            nB = B.shape[1]; nD = D.shape[1]
            rows_eq.append(np.hstack([B, D]))
            rhs_eq.append(np.zeros(N_live, dtype=np.uint8))
            # Condition (2) & (3)
            c23_rows = []
            c23_rhs = []
            for idx, (k, j) in enumerate(live_pairs):
                if k == c_cls:
                    r = np.zeros(nB + nD, dtype=np.uint8)
                    r[:nB] = B[idx]
                    c23_rows.append(r)
                    c23_rhs.append(int(j == 10 - c_cls))
                elif k > c_cls:
                    r = np.zeros(nB + nD, dtype=np.uint8)
                    r[:nB] = B[idx]
                    c23_rows.append(r)
                    c23_rhs.append(0)
            A_sys = np.vstack(rows_eq + [np.array(c23_rows, dtype=np.uint8)])
            b_sys = np.concatenate(rhs_eq + [np.array(c23_rhs, dtype=np.uint8)])
            sol = gf2_solve(A_sys, b_sys)
            if sol is None:
                # Also check with P3 added to avail_map (if c_cls in 3,4,5) just to see!
                print(f"  c={c_cls} (erase P{c_cls+1}): NO pure-lane deg2 rec in span(B) with Q={q_keys}")
            else:
                alpha = sol[:nB]; beta = sol[nB:]
                v = (B @ alpha) & 1
                nz_k = sorted({k for idx, (k, j) in enumerate(live_pairs) if v[idx] and k < c_cls})
                sws = [B_names[i] for i in range(nB) if alpha[i]]
                rep = [D_names[i] for i in range(nD) if beta[i]]
                print(f"  *** c={c_cls} (erase P{c_cls+1}): FOUND!! nz_k(<c)={nz_k}, sws={sws[:8]}{'...' if len(sws)>8 else ''} ({len(sws)}), rep={rep} ***")

    # ALSO check with BOTH lanes combined (like hm!) AND check ALL k<c zero vs non-zero!
    print("\n================ BOTH LANES COMBINED (allowing cross-lane recording like hm!) ================")
    # Wait: if a_c can also record from the OTHER lane, it could have terms in BOTH even and odd X!
    # That's STILL fine as long as at k == c it equals x_{20-2c} (even) and at k > c it equals 0!
    # Let's check for EACH c in {1, 2, 3, 4, 5}: can ANY record from BOTH lanes (34 switches + 22 X) work?!
    live2 = [(lane, k, j) for lane in (0, 1) for k in range(10) for j in range(11 - k)]
    N2 = len(live2)  # 130
    B2_cols = []
    B2_names = []
    for lane in (0, 1):
        for i in range(17):
            v = np.zeros(N2, dtype=np.uint8)
            for idx, (ln, k, j) in enumerate(live2):
                if ln == lane:
                    v[idx] = diffs[lane][i][k, j]
            B2_cols.append(v); B2_names.append(f"L{lane}_sw{i}")
        for j in range(11):
            v = np.zeros(N2, dtype=np.uint8)
            for idx, (ln, k, jj) in enumerate(live2):
                if ln == lane and jj == j:
                    v[idx] = 1
            B2_cols.append(v); B2_names.append(f"x{2*j+lane}")
    B2 = np.column_stack(B2_cols)
    # Note: for c_cls in 1..8, a_c only needs lane 0 leading bit, b_c only needs lane 1 leading bit.
    # Since B2 is block-diagonal between lane 0 and lane 1 (every switch only touches its own lane!),
    # any vector in span(B2) that is 0 on lane 1 at k >= c is independent on lane 0 and lane 1!
    # HOWEVER, at k < c, a_c and b_c could share an auxiliary like `hm`!
    #Wait: let's check if ANY c in {1, 3, 4, 5} works if we allow P3 = [k>=3] as a wire!
    print("  Checking c=3,4,5 WITH P3 in Q_avail (remember a2,b2 gives P3, or keep P3 via +1T?):")
    Q_vec['3'] = P_vec[3]
    for lane in (0, 1):
        B_cols = []
        B_names = []
        for i in range(17):
            v = np.zeros(N_live, dtype=np.uint8)
            for idx, (k, j) in enumerate(live_pairs): v[idx] = diffs[lane][i][k, j]
            B_cols.append(v); B_names.append(f"sw{i}")
        for j in range(11):
            v = np.zeros(N_live, dtype=np.uint8)
            for idx, (k, jj) in enumerate(live_pairs):
                if jj == j: v[idx] = 1
            B_cols.append(v); B_names.append(f"x{2*j+lane}")
        B = np.column_stack(B_cols)
        for c_cls in (1, 2, 3, 4, 5):
            # Test with ALL Q's up to c_cls (including P3!) AND test WITHOUT the deg2 restriction (just row[c]=e_{10-c}, row[k>c]=0)!
            c23_rows, c23_rhs = [], []
            for idx, (k, j) in enumerate(live_pairs):
                if k == c_cls:
                    c23_rows.append(B[idx]); c23_rhs.append(int(j == 10 - c_cls))
                elif k > c_cls:
                    c23_rows.append(B[idx]); c23_rhs.append(0)
            sol_raw = gf2_solve(np.array(c23_rows, dtype=np.uint8), np.array(c23_rhs, dtype=np.uint8))
            # Also test with Q_avail = ['0','1','2','3','4','5'][:c_cls+1]
            q_keys = [str(z) for z in range(c_cls + 1)]
            D_cols = []
            for qk in q_keys:
                qv = Q_vec[qk]
                for j in range(11):
                    v = np.zeros(N_live, dtype=np.uint8)
                    for idx, (k, jj) in enumerate(live_pairs):
                        if jj == j: v[idx] = qv[k]
                    D_cols.append(v)
            D = np.column_stack(D_cols)
            nB, nD = B.shape[1], D.shape[1]
            r2 = [np.pad(r, (0, nD)) for r in c23_rows]
            sol_d2 = gf2_solve(np.vstack([np.hstack([B, D]), np.array(r2, dtype=np.uint8)]),
                               np.concatenate([np.zeros(N_live, dtype=np.uint8), np.array(c23_rhs, dtype=np.uint8)]))
            print(f"  lane={lane} c={c_cls}: raw_exists={sol_raw is not None}, deg2_with_P3_exists={sol_d2 is not None}")

if __name__ == "__main__":
    main()
