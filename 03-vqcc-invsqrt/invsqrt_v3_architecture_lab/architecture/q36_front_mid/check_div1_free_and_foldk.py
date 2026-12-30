# SPDX-License-Identifier: Apache-2.0
"""(1) Check exact len(c.free) inside DIV1 restore_bundle!
(2) Search FOLD_K PRE_FI = 1 ^ (A & B) making PRE_NINE PURE AFFINE (-1.00 T in FOLD_K: 9.00 -> 8.00 T!).
"""
import sys, time
from pathlib import Path
import numpy as np

SKIP = Path(__file__).resolve().parents[1] / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

print("=== 1. EXACT len(c.free) INSIDE DIV1 restore_bundle ===")
from core import Tape
from front import front_start
# Inspect front.py div1 free wires right before restore_bundle!
c = Tape(36); c.variant = "root"
F, d, v = front_start(c)
print("  After front_start: F len =", len(F), "d len =", len(d), "v len =", len(v), "free =", len(c.free), "c.rare =", c.rare)
# Wait: F has 4 wires (a, b, d, g)!
# Trace div1 allocations:
#   j=5: r[-1], r[-2] (2) -> free = 7
#   j=6: r[-3] (1) -> free = 6
#   j=7: r[-4], r[-5] (2) -> free = 4
#   After j=17: free_([r[-5], r[-4]]) -> free = 6!
#   Wait: inside restore_bundle, c.reclaim([r[-5], r[-4]]) -> free = 4!
#   Wait: why did skip/front.py line 366 allocate 5 wires (cb14, cb15, carry15, carry16, carry17) when free = 4?!
#   LET'S CHECK!
from front import div1
# Instrument c.install to print len(c.free) right when restore_bundle runs!
orig_install = c.install
def wrap_install(pos, undo, *args, **kw):
    if getattr(undo, "__name__", "") == "restore_bundle":
        print("  BEFORE restore_bundle() runs inside c.install: len(c.free) =", len(c.free))
        orig_reclaim = c.reclaim
        def wrap_reclaim(ws):
            orig_reclaim(ws)
            print("    AFTER c.reclaim(r[-5], r[-4]): len(c.free) =", len(c.free))
        c.reclaim = wrap_reclaim
        r = orig_install(pos, undo, *args, **kw)
        c.reclaim = orig_reclaim
        return r
    return orig_install(pos, undo, *args, **kw)
c.install = wrap_install
D = div1(c, d, v)

print("\n=== 2. FOLD_K -1.00 T ATTACK: AFFINE PRE_NINE VIA OPTIMAL RANK-1 PRE_FI ===")
from exception import adjust_pre_div2
from scale import low_carries
from rare import cols

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
v_arr = q_in - 128
pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v_arr, 7)
pre += low_carries(pre)  # 28 bits: D[0..17] (18) + v[0..6] (7) + c2,c3,c4 (3)
# Build matrix X (255 x 29) with constant col 0!
X28 = np.column_stack([np.ones(255, dtype=np.uint8)] + [w.astype(np.uint8) for w in pre])
X26 = X28[:, :27]  # joint + c2 (26 bits + const = 27 cols)
print("  X28 shape:", X28.shape, "k_orig counts:", {int(k): int(np.sum(k_orig == k)) for k in np.unique(k_orig)})
# Note: k_orig == 9 is x=1..15 (15 rows)? Wait check!
k9_idx = np.flatnonzero(k_orig == 9)
k8_idx = np.flatnonzero(k_orig == 8)
k7_idx = np.flatnonzero(k_orig == 7)
print(f"  |k=9|={len(k9_idx)}, |k=8|={len(k8_idx)}, |k=7|={len(k7_idx)}")
# Wait: check k_orig[:63] != 9 vs k_orig == 8!
print("  k_orig[:63] values:", {int(k): int(np.sum(k_orig[:63]==k)) for k in np.unique(k_orig[:63])})
# Note: x=1..3 have k_orig=10 or 11! In skip/scale.py line 306:
# hi[:63] == (k_orig[:63] != 9) -> so k_orig in {8, 10, 11} go to hi=1 (PRE_EIGHT), and ONLY k_orig==9 (12 rows: x=4..15!) goes to hi=0 (PRE_NINE)!!
# WAIT A SECOND!! CHECK k_orig[:63] FOR x=1..15!
for xi in range(1, 18):
    print(f"    x={xi:2d}: k_orig={k_orig[xi-1]}, k_route={k_route[xi-1]}")

# Find GF(2) affine basis of vectors A (on X28, 29 cols) such that A == 1 on k9_idx (ONLY 12 ROWS!!)!
def gf2_nullspace(M):
    """Return basis of {v : M @ v = 0 mod 2} as rows (uint8)."""
    M = M.copy().astype(np.uint8)
    m, n = M.shape
    pivs = []
    r = 0
    for c_i in range(n):
        p = -1
        for i in range(r, m):
            if M[i, c_i]: p = i; break
        if p < 0: continue
        M[[r, p]] = M[[p, r]]
        for i in range(m):
            if i != r and M[i, c_i]: M[i] ^= M[r]
        pivs.append((r, c_i))
        r += 1
    piv_cols = {c_i for _, c_i in pivs}
    free_cols = [c_i for c_i in range(n) if c_i not in piv_cols]
    basis = []
    for fc in free_cols:
        v = np.zeros(n, dtype=np.uint8)
        v[fc] = 1
        for r_i, pc in pivs:
            v[pc] = M[r_i, fc]
        basis.append(v)
    return np.array(basis, dtype=np.uint8)

def gf2_solve_one(M, y):
    """Return particular solution v to M @ v = y mod 2, or None."""
    M = np.column_stack([M.astype(np.uint8), y.astype(np.uint8)])
    m, n = M.shape[0], M.shape[1] - 1
    pivs = []
    r = 0
    for c_i in range(n):
        p = -1
        for i in range(r, m):
            if M[i, c_i]: p = i; break
        if p < 0: continue
        M[[r, p]] = M[[p, r]]
        for i in range(m):
            if i != r and M[i, c_i]: M[i] ^= M[r]
        pivs.append((r, c_i))
        r += 1
    for i in range(r, m):
        if M[i, n]: return None
    v = np.zeros(n, dtype=np.uint8)
    for r_i, pc in pivs:
        v[pc] = M[r_i, n]
    return v

# Check both X28 (29 cols) and X26 (27 cols)!
# In scale.py: PRE_FI = 1 ^ (A & B):
#   On k9 (12 rows: k_orig==9): A == 1 AND B == 1  (so fi == 0!)
#   On k8_plus (51 rows: x=1..63 and k_orig != 9): A & B == 0 (so fi == 1!)
#   On k7 (192 rows: x=64..255): minimize |{x in k7 : A(x)==1 and B(x)==1}|!
#   EVEN BETTER: we want PRE_NINE (affine on X28!) to solve y=1 on k9, y=0 on {x in k7 : A(x)&B(x)==1}!
k8p_idx = np.flatnonzero((np.arange(1, 256) <= 63) & (k_orig != 9))
print(f"  |k9|={len(k9_idx)}, |k8_plus (x<=63, k!=9)|={len(k8p_idx)}, |k7 (x>=64)|={len(k7_idx)}")

for label, Xm in [("X26 (joint+c2)", X26), ("X28 (joint+c2,c3,c4)", X28)]:
    # Wait: fi == 0 on k9 => A=1, B=1 on k9!
    # Also remember: for any A with A=1 on k9, B must satisfy: B=1 on k9, and B=0 on {x in k8p : A(x)==1}!
    # So we want A with A=1 on k9 and SMALL weight on k8p (so B exists!) AND small overlap with B on k7!
    p_k9 = gf2_solve_one(Xm[k9_idx], np.ones(len(k9_idx), dtype=np.uint8))
    ns_k9 = gf2_nullspace(Xm[k9_idx])
    print(f"\n  [{label}] dim(nullspace on k9) = {len(ns_k9)} (2^{len(ns_k9)} choices for A!)")
    # Check all A of weight <= 20 on k8p? Let's sample / search!
    # For each random A (or low-weight A on k8p), check if B exists (B=1 on k9, B=0 on k8p[A==1])!
    # And if B exists, check how many k7 rows have A&B==1 AND whether PRE_NINE is AFFINE on X28!!
    rng = np.random.default_rng(42)
    # Compute action of p_k9 and ns_k9 on k8p and k7!
    p_8 = (Xm[k8p_idx] @ p_k9) & 1
    N_8 = (Xm[k8p_idx] @ ns_k9.T) & 1  # (51, d)
    p_7 = (Xm[k7_idx] @ p_k9) & 1
    N_7 = (Xm[k7_idx] @ ns_k9.T) & 1   # (192, d)
    # Wait: for B to exist (B=1 on k9, B=0 on S = {i in k8p : A[i]==1}), we need |S| <= d (~17)!
    # So we want c in GF(2)^d such that wt(p_8 ^ N_8 @ c) is SMALL (<= 17)!
    # Use quick random + coordinate descent (or Stern) to find A's with small wt on k8p!
    d = len(ns_k9)
    found_valid = 0
    best_surv7 = 999
    found_affine_pre9 = 0
    t0 = time.time()
    # Try 5000 random restarts of greedy bit-flip descent on wt(p_8 ^ N_8 @ c)!
    # Vectorize! First check random combinations of rows? Even faster: pick random subsets of 15 rows of k8p to set to 0!
    for trial in range(4000):
        # Pick d-2 random rows of k8p and force A=0 on them (using GF(2) solve on N_8)!
        sub = rng.choice(len(k8p_idx), size=min(d - 1, len(k8p_idx)), replace=False)
        c_sol = gf2_solve_one(N_8[sub], p_8[sub])
        if c_sol is None: continue
        a8 = p_8 ^ ((N_8 @ c_sol) & 1)
        S = np.flatnonzero(a8)
        if len(S) > d + 2: continue
        # Check if B exists with B=1 on k9 and B=0 on k8p[S]!
        # That is: N_8[S] @ c_b == p_8[S]
        c_b = gf2_solve_one(N_8[S], p_8[S]) if len(S) > 0 else np.zeros(d, dtype=np.uint8)
        if c_b is None: continue
        ns_b = gf2_nullspace(N_8[S]) if len(S) > 0 else np.eye(d, dtype=np.uint8)
        found_valid += 1
        a7 = p_7 ^ ((N_7 @ c_sol) & 1)
        b7_0 = p_7 ^ ((N_7 @ c_b) & 1)
        # Try minimizing wt(a7 & (b7_0 ^ N_7 @ ns_b.T @ z)) over z in GF(2)^{len(ns_b)}!
        # Restrict to indices where a7 == 1!
        idx_a7 = np.flatnonzero(a7)
        if len(idx_a7) == 0:
            surv7 = np.array([], dtype=np.int64)
        else:
            b_sub = b7_0[idx_a7].copy()
            if len(ns_b) > 0:
                M_b = (N_7[idx_a7] @ ns_b.T) & 1  # (|a7|, db)
                # Greedy descent on Hamming weight of b_sub!
                for _ in range(3):
                    improved = False
                    for col in range(M_b.shape[1]):
                        cand = b_sub ^ M_b[:, col]
                        if cand.sum() < b_sub.sum():
                            b_sub = cand; improved = True
                    if not improved: break
            surv7 = idx_a7[b_sub == 1]
        if len(surv7) < best_surv7:
            best_surv7 = len(surv7)
        # Check if PRE_NINE (on X28!) is AFFINE on k9 U k7[surv7]!
        if len(surv7) <= 22:
            rows_p9 = np.concatenate([k9_idx, k7_idx[surv7]])
            y_p9 = np.concatenate([np.ones(len(k9_idx), dtype=np.uint8), np.zeros(len(surv7), dtype=np.uint8)])
            sol_p9 = gf2_solve_one(X28[rows_p9], y_p9)
            if sol_p9 is not None:
                found_affine_pre9 += 1
                print(f"    *** BOOM!! AFFINE PRE_NINE FOUND! |S_k8|={len(S)}, |surv7|={len(surv7)} (trial {trial}) ***")
                break
    print(f"    Done in {time.time()-t0:.2f}s: valid (A,B)={found_valid}, best |surv7|={best_surv7}, affine PRE_NINE hits={found_affine_pre9}")
