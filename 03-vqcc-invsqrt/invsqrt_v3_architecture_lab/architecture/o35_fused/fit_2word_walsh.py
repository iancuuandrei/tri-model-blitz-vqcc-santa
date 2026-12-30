# SPDX-License-Identifier: Apache-2.0
"""MILP synthesis of ZERO-AND 2-WORD WALSH CUBICS (W1 + W2)!
Every term is a pure zero-AND linear parity (z_i or z_i^z_j^z_k), constrained so that
its NAF/signed-digit representation packs directly into ONLY TWO 5-bit zero-AND words W1 + W2
(+ tiny col-0/col-(-1) bits absorbed into existing FIVE cin slots & popcount) ->
ZERO cubic bit-generation ANDs -> COMPLETE FIVE ~96-103 T!!"""
import os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
CURVE = HERE.parent / "o35_curve"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))
sys.path.insert(0, str(CURVE))
sys.path.insert(0, str(HERE))

from short_parity import objective, N
from screen_v2 import z_bits
from verify_full_domain_taps import load_front_db, SN0, BASE_CFG
from explore_sweet_spots import folded_square_partial_h

# Build candidate zero-AND Walsh basis on 7-bit top Z[1..7] (128 symmetric points cover full [-1,1]!):
# Use 256 points (Z[1..8]) to accurately represent legal |T| <= 8128!
t_g = np.arange(-8192, 8192, dtype=np.int64)
tf = (2.0 * t_g + 1.0) * (2.0 ** (6 - 27))
leg = (t_g >= -8129) & (t_g <= 8128)
c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))
Zg = z_bits(t_g, 14)

# Candidate signed-bit atoms (term_idxs, signed_weight_in_U):
# Notice: adding `+2^k * bit` uses 1 bit at U-col k (`bit`),
#         adding `-2^k * bit` uses 1 bit at U-col k (`~bit`, since -bit = ~bit - 1)!
# We allow EVERY degree-1 and degree-3 parity on Z[1..7] at each U-weight 2^k (k=0..5),
# and constrain the NUMBER OF ACTIVE ATOMS AT EACH COLUMN k!
#WAIT A SECOND!! That directly optimizes the EXACT hardware column budget!!
# Let's list candidate terms:
terms_d1 = [(i,) for i in range(1, 8)]
terms_d3 = [
    (1,2,3), (1,2,4), (1,2,5), (1,2,6), (1,2,7),
    (1,3,4), (1,3,5), (1,3,6),
    (1,4,5), (2,3,4), (2,3,5),
]
all_terms = terms_d1 + terms_d3
# Also compute exact Walsh spectrum so we only allow sensible weights per term!
# Sample 512 legal points (256 pos + 256 neg, dense near edges!) for ultra-fast exact Chebyshev MILP!
s_idx = np.unique(np.r_[
    np.linspace(8192 - 8129, 8192 + 8128, 384, dtype=np.int64),
    np.arange(8192 - 8129, 8192 - 8000, 2, dtype=np.int64),
    np.arange(8192 + 8000, 8192 + 8129, 2, dtype=np.int64),
])
N_s = len(s_idx)

# Precompute parity matrix P_mat[s, t] in {0, 1} for s in s_idx, t in all_terms:
P_full = np.zeros((len(t_g), len(all_terms)), dtype=np.int64)
for ti, idxs in enumerate(all_terms):
    b = Zg[idxs[0]].copy()
    for ii in idxs[1:]:
        b ^= Zg[ii]
    P_full[:, ti] = b
P_s = P_full[s_idx]
y_s = c34_ex[s_idx]

# Variables for MILP:
# For each term ti and column k in 0..5 (U-weight 2^k, P-col k-1):
#   pos_{ti,k} in {0, 1}  (contributes -2^k * p_ti in U, i.e., +2^(k-1) * p_ti in FIVE L_bar+I+carries!)
#   neg_{ti,k} in {0, 1}  (contributes +2^k * p_ti in U, i.e., +2^(k-1) * (~p_ti) in FIVE!)
# Plus constant shift C (continuous/int) and max error eps!
# Wait: restrict allowed (ti, k) so MILP solves in < 2 seconds!
allowed = []  # (ti, k, sign) where sign in (+1, -1) -> contribution to c3 = -sign * 2^k * p_ti
# Wait: c3(t) ≈ C - sum_t w_t * p_t, where w_t > 0!
# Exact weights w_t:
w_ex = {}
for j in range(1, 8):
    w_ex[(j,)] = 128.0 * (1.0 - 2.0 * (4.0 ** (-j))) * (2.0 ** (-j))
for i, j, k in terms_d3:
    w_ex[(i, j, k)] = 768.0 * (2.0 ** (-(i + j + k)))

for ti, idxs in enumerate(all_terms):
    we = w_ex[idxs]
    # Allow columns k within factor of ~4 of we (both + and - for NAF!):
    for k in range(6):
        wk = 1 << k
        if we >= 0.4 * wk and we <= 8.0 * wk:
            allowed.append((ti, k, +1))  # adds +2^k to w_t (uses bit p_ti at col k)
        if k <= 4 and we >= 0.6 * wk and we <= 6.0 * wk:
            allowed.append((ti, k, -1))  # subtracts 2^k from w_t (uses bit ~p_ti at col k)
    # Also allow k=5 (+32) for z1, z2; k=4 (+16) for z2, z3, p123; etc.
    if idxs == (1,) and (ti, 5, +1) not in allowed: allowed.append((ti, 5, +1))
    if idxs == (2,) and (ti, 5, +1) not in allowed: allowed.append((ti, 5, +1))
    if idxs == (1,2,3) and (ti, 4, +1) not in allowed: allowed.append((ti, 4, +1))
    if idxs == (1,2,4) and (ti, 3, +1) not in allowed: allowed.append((ti, 3, +1))

allowed = sorted(set(allowed))
M_v = len(allowed)
print(f"MILP atoms: {M_v} binary vars over {len(all_terms)} zero-AND Walsh terms, {N_s} sample pts")

# Build design matrix X_s[s, v] = contribution of atom v to c3(s) = -sign * 2^k * p_ti(s):
X_s = np.zeros((N_s, M_v), dtype=np.float64)
X_full = np.zeros((len(t_g), M_v), dtype=np.int64)
for vi, (ti, k, sgn_a) in enumerate(allowed):
    val = -sgn_a * (1 << k)
    X_s[:, vi] = val * P_s[:, ti]
    X_full[:, vi] = val * P_full[:, ti]

def solve_budget(name, col_caps, max_top_val=62, time_lim=8.0):
    """col_caps = [cap_k0, cap_k1, cap_k2, cap_k3, cap_k4, cap_k5] (U-weights 1, 2, 4, 8, 16, 32)."""
    # Vars: [x_0..x_{M_v-1} (bin), C (cont), eps (cont)]
    nvar = M_v + 2
    c_obj = np.zeros(nvar); c_obj[-1] = 1.0
    # Add tiny tie-breaker preferring fewer bits (1e-4 per bit):
    c_obj[:M_v] = 1e-4
    integrality = np.zeros(nvar); integrality[:M_v] = 1
    lb = np.zeros(nvar); ub = np.ones(nvar)
    lb[-2] = -200; ub[-2] = 200
    lb[-1] = 0; ub[-1] = 20

    rows = []; lbs = []; ubs = []
    # 1. Chebyshev error bounds: -eps <= X_s @ x + C - y_s <= +eps
    #    X_s @ x + C - eps <= y_s  AND  -X_s @ x - C - eps <= -y_s
    A1 = np.zeros((N_s, nvar)); A1[:, :M_v] = X_s; A1[:, -2] = 1.0; A1[:, -1] = -1.0
    A2 = np.zeros((N_s, nvar)); A2[:, :M_v] = -X_s; A2[:, -2] = -1.0; A2[:, -1] = -1.0
    rows.extend([A1, A2])
    lbs.extend([np.full(N_s, -np.inf), np.full(N_s, -np.inf)])
    ubs.extend([y_s, -y_s])

    # 2. Column caps!
    A_col = np.zeros((6, nvar))
    for vi, (ti, k, sgn_a) in enumerate(allowed):
        A_col[k, vi] = 1.0
    rows.append(A_col); lbs.append(np.zeros(6)); ubs.append(np.array(col_caps, dtype=np.float64))

    # 3. Auto-cap at T_top = +8128 (idx = 8192 + 8128): X_full[top] @ x + C <= max_top_val
    top_i = 8192 + 8128
    A_top = np.zeros((1, nvar)); A_top[0, :M_v] = X_full[top_i]; A_top[0, -2] = 1.0
    rows.append(A_top); lbs.append(np.array([-np.inf])); ubs.append(np.array([float(max_top_val)]))

    # 4. At most 1 of (pos, neg) for same (ti, k):
    pair_rows = []
    by_tk = {}
    for vi, (ti, k, sgn_a) in enumerate(allowed):
        by_tk.setdefault((ti, k), []).append(vi)
    for vis in by_tk.values():
        if len(vis) == 2:
            r = np.zeros(nvar); r[vis[0]] = 1.0; r[vis[1]] = 1.0
            pair_rows.append(r)
    if pair_rows:
        rows.append(np.array(pair_rows)); lbs.append(np.zeros(len(pair_rows))); ubs.append(np.ones(len(pair_rows)))

    A_all = np.vstack(rows)
    res = milp(c_obj, integrality=integrality, bounds=Bounds(lb, ub),
               constraints=LinearConstraint(A_all, np.concatenate(lbs), np.concatenate(ubs)),
               options={"time_limit": time_lim})
    if not res.success and res.x is None:
        print(f"  {name:22s} | FAILED")
        return None
    xv = np.rint(res.x[:M_v]).astype(np.int64)
    # Round C to integer (or half-integer):
    C_int = int(np.rint(res.x[-2]))
    c3 = X_full @ xv + C_int
    e = c3[leg] - c34_ex[leg]
    # Re-center C_int for exact min span:
    shift = int(np.rint(-0.5 * (e.min() + e.max())))
    if int(c3[top_i]) + shift <= max_top_val:
        C_int += shift
        c3 = c3 + shift
        e = c3[leg] - c34_ex[leg]
    used_cols = [0] * 6
    atoms_used = []
    for vi in np.flatnonzero(xv):
        ti, k, sgn_a = allowed[vi]
        used_cols[k] += 1
        atoms_used.append((all_terms[ti], k, sgn_a))
    # Count extra CSA ANDs beyond TWO words (W1, W2) + 2 free col-1 (U-wt 2) cin slots!
    print(f"  {name:22s} | cols={used_cols} | max={int(c3[leg].max()):2d} | err34=[{e.min():+5.2f},{e.max():+5.2f}] span={np.ptp(e):4.2f} std={e.std():.3f}", flush=True)
    return dict(name=name, C=C_int, atoms=atoms_used, cols=used_cols, c3=c3, span=float(np.ptp(e)), std=float(e.std()))

# Test progressive column budgets [k0(U=1), k1(U=2), k2(U=4), k3(U=8), k4(U=16), k5(U=32)]:
# Remember:
#   TWO words W1 + W2 directly absorb [0, 2, 2, 2, 2, 2] FOR ZERO EXTRA ANDs!
#   PLUS row(5+6) + row(4) + row(3,2,1) have FREE `cin` slots (U-wt 2 = P-col 0) -> up to 4 bits at k1 FOR ZERO EXTRA ANDs!
#   PLUS col k0 (U-wt 1 = P-col -1) costs ONLY 1 AND per 2 bits!
#   PLUS col k5 (U-wt 32 = P-col 4) has a 3rd FREE slot on `row(5+6)[4]` -> up to 3 bits at k5 FOR ZERO EXTRA ANDs!
budgets = [
    ("W2w_pure0AND",       [0, 4, 2, 2, 2, 3]),  # ZERO COMPRESSOR ANDs AT ALL!! (pure W1+W2 + free slots!)
    ("W2w_2k0",            [2, 4, 2, 2, 2, 3]),  # +1 AND at col -1!
    ("W2w_4k0",            [4, 4, 2, 2, 2, 3]),  # +2 ANDs at col -1!
    ("W2w_1FA_k2",         [0, 4, 3, 2, 2, 3]),  # +1 AND at col 1!
    ("W2w_2k0_3k2",        [2, 4, 3, 2, 2, 3]),  # +2 ANDs total!
    ("W2w_4k0_3k2",        [4, 4, 3, 2, 2, 3]),  # +3 ANDs total!
    ("W2w_4k0_4k2",        [4, 4, 4, 2, 2, 3]),  # +4 ANDs total!
    ("W2w_4k0_4k2_3k3",    [4, 4, 4, 3, 2, 3]),  # +5 ANDs total!
    ("W2w_6k0_4k2_3k3",    [6, 5, 4, 3, 2, 3]),  # +6 ANDs total!
    ("W2w_8k0_5k2_3k3",    [8, 6, 5, 3, 2, 3]),  # +8 ANDs total!
]

print("=== MILP OPTIMAL ZERO-AND 2-WORD WALSH CUBICS (W1 + W2 + TINY EXTRAS) ===")
sols = []
for nm, caps in budgets:
    s = solve_budget(nm, caps, max_top_val=62, time_lim=8.0)
    if s is not None:
        sols.append(s)

# Save winning specs to temp json so we can probe them in a clean process (avoiding HiGHS milp->linprog bug!)
out = [dict(name=s["name"], C=s["C"], cols=s["cols"], span=s["span"], std=s["std"],
            atoms=[[list(a[0]), int(a[1]), int(a[2])] for a in s["atoms"]]) for s in sols]
(HERE / "_walsh2w_tmp.json").write_text(json.dumps(out, indent=2))
print(f"\nSaved {len(out)} solutions to _walsh2w_tmp.json")
