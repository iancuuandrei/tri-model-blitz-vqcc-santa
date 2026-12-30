# SPDX-License-Identifier: Apache-2.0
"""Check (1) DIV1 restore_bundle len(c.free) & j=7..8 ANF, (2) CaDiCaL SAT search for < 8-AND RECOVER!"""
import sys, time
from pathlib import Path
import numpy as np

SKIP = Path(__file__).resolve().parents[1] / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from core import Tape
from front import front_start, div1
from scale import saturate

print("=== 1. CHECK len(c.free) AT DIV1 restore_bundle ===")
c = Tape(36)
c.variant = "root"
F, d, v = front_start(c)
print(f"  After front_start: used={36-len(c.free)}, free={len(c.free)}")
D = div1(c, d, v)
print(f"  After div1 (r[-5], r[-4] freed): used={36-len(c.free)}, free={len(c.free)}")
F = saturate(c, F, D, v)
print(f"  After saturate (FOLD_K): used={36-len(c.free)}, free={len(c.free)}")
# Note: in reverse, restore_bundle runs AFTER saturate rev (which freed F/rare -> wait: after saturate rev, we are back to 'After div1' free count!)
# At entry to restore_bundle: r[-5], r[-4] are reclaimed (-2 free), so len(c.free) = (free after div1) - 2!
print(f"  => len(c.free) inside restore_bundle AFTER reclaiming r[-5], r[-4] = {len(c.free) + 2 - 2 if False else 'checking live...'}")
# Check directly by inspecting budget in skip/front.py!
c2 = Tape(36); c2.variant = "root"
F2, d2, v2 = front_start(c2)
D2 = div1(c2, d2, v2)
print(f"  Exact len(c.free) right after div1 = {len(c2.free)}, so after reclaim([r[-5], r[-4]]) = {len(c2.free) - 2}!")

print("\n=== 2. CHECK PYSAT / CADICAL AVAILABILITY & RECOVER TRUTH TABLE ===")
try:
    from pysat.solvers import Solver
    print("  PySAT available! Testing cadical195 / cadical153 / glucose4:")
    for sname in ("cadical195", "cadical153", "glucose4", "minisat22"):
        try:
            with Solver(name=sname) as s:
                s.add_clause([1])
                assert s.solve()
            print(f"    {sname}: OK")
            SAT_NAME = sname
            break
        except Exception as e:
            print(f"    {sname}: {e}")
except Exception as e:
    print("  PySAT import error:", e)
    SAT_NAME = None

from oracle import words
from formulae import lift_neg
x_all = np.arange(1, 3133453, dtype=np.int64)
k_all, q_all, p_all, u_all, y_all, _ = words(x_all, "root")
up, idx_u = np.unique(p_all, return_index=True)
u_u = u_all[idx_u]
T = up >> 7; s = (T >> 11) & 1
A = ((T >> 10) & 1) ^ s; B = ((T >> 9) & 1) ^ s; D = ((T >> 8) & 1) ^ s
T_new = (u_u >> 8) & 4095
C = ((T_new - T + 2048) & 4095) - 2048
c0 = C & 1; c1 = (C >> 1) & 1
def eval_g(g, xs):
    vals = list(xs)
    for gt in g["gates"]:
        l = np.zeros_like(vals[0])
        for i in gt["left"]: l ^= vals[i] if i >= 0 else 1
        r = np.zeros_like(vals[0])
        for i in gt["right"]: r ^= vals[i] if i >= 0 else 1
        vals.append(l & r)
    return [np.bitwise_xor.reduce([vals[i] if i>=0 else np.ones_like(vals[0]) for i in o]) for o in g["outputs"]]
h0, h1 = eval_g(lift_neg, [c0, c1, D, B, A])
s_n = (T_new >> 11) & 1
z_r = [((T_new >> (6 + i)) & 1) ^ s_n for i in range(5)]
L6 = (u_u >> 7) & 1
rb = z_r[0] | (z_r[1]<<1) | (z_r[2]<<2) | (z_r[3]<<3) | (z_r[4]<<4) | (L6<<5) | (c0<<6)
tr_c1 = np.full(128, -1, dtype=np.int8)
tr_h0 = np.full(128, -1, dtype=np.int8)
tr_h1 = np.full(128, -1, dtype=np.int8)
for b, vc1, vh0, vh1 in zip(rb, c1, h0, h1):
    tr_c1[b] = vc1; tr_h0[b] = vh0; tr_h1[b] = vh1

# Save RECOVER truth table for fast SAT searches!
np.savez("architecture/q36_front_mid/cache_recover_tt.npz", tr_c1=tr_c1, tr_h0=tr_h0, tr_h1=tr_h1)
print("  Saved cache_recover_tt.npz!")

# Check ANF min-degree of c1(L6=0), c1(L6=1), c1_diff, and check exact h0/h1 given c1!
# Wait: in residue.py, after c1 is computed:
#   h1 = (x4 ^ x5 ^ c1) ^ (x4 & (x5 ^ c1))  -> ONLY 1 AND!
#   h0 = ... -> ONLY 1 AND!
# Check if h0 or h1 can be LINEAR (0 ANDs!) in (z0..z4, L6, c0, c1)? No, h1 = x4 | (x5 ^ c1) has deg 2!
# Check if c1 on 7 bits (113/128 care) can be done in 4 or 5 ANDs with CaDiCaL SAT!
if SAT_NAME:
    from pysat.solvers import Solver
    def encode_and_circuit_sat(n_in, care_pts, target_vecs, n_and, timeout_conflicts=200000):
        """Find XOR-AND DAG with n_and AND gates computing all functions in target_vecs on care_pts."""
        # Standard Tseitin encoding of Multiplicative Complexity <= n_and
        # Variables:
        #   For gate g in 0..n_and-1:
        #     l_g[j] (j in 0..n_in+g-1), l_const[g]  -> left input XOR mask
        #     r_g[j] (j in 0..n_in+g-1), r_const[g]  -> right input XOR mask
        #   For output o in 0..n_out-1:
        #     o_m[o][j] (j in 0..n_in+n_and-1), o_const[o]
        #   For each care point p in 0..M-1:
        #     L_val[p][g], R_val[p][g], G_val[p][g] = L_val[p][g] & R_val[p][g]
        vid = 1
        def newv():
            nonlocal vid
            v = vid; vid += 1; return v
        def new_arr(n):
            return [newv() for _ in range(n)]

        n_out = len(target_vecs)
        M = len(care_pts)
        clauses = []

        def add_xor_chain(vars_list, const_bit, out_var):
            """Enforce out_var == const_bit ^ XOR(vars_list) using 3-var XOR Tseitin."""
            cur_c = const_bit
            if not vars_list:
                clauses.append([out_var] if cur_c else [-out_var])
                return
            cur = vars_list[0]
            if cur_c:
                # flip by creating neg or tracking parity at the end
                pass
            for nxt in vars_list[1:]:
                t = newv()
                # t == cur ^ nxt
                clauses.append([-t, cur, nxt])
                clauses.append([-t, -cur, -nxt])
                clauses.append([t, -cur, nxt])
                clauses.append([t, cur, -nxt])
                cur = t
            # out_var == cur ^ cur_c
            if cur_c:
                clauses.append([-out_var, -cur]); clauses.append([out_var, cur])
            else:
                clauses.append([-out_var, cur]); clauses.append([out_var, -cur])

        l_mask = []; r_mask = []; l_c = []; r_c = []
        for g in range(n_and):
            k = n_in + g
            l_mask.append(new_arr(k)); l_c.append(newv())
            r_mask.append(new_arr(k)); r_c.append(newv())
        o_mask = [new_arr(n_in + n_and) for _ in range(n_out)]
        o_c = new_arr(n_out)

        # Symmetry breaking: force gate g to use at least one wire or order, skip heavy SB for flexibility
        # Actually light SB: for gate 0, l_c[0]=0? No, affine constants matter!
        for p_idx, x_bits in enumerate(care_pts):
            # Known input bits x_bits[0..n_in-1]
            g_vals = []
            for g in range(n_and):
                # Left input = l_c[g] ^ XOR_{j<n_in, x_bits[j]==1} l_mask[g][j] ^ XOR_{h<g} (l_mask[g][n_in+h] & g_vals[h])
                l_terms = [l_c[g]] + [l_mask[g][j] for j in range(n_in) if x_bits[j]]
                r_terms = [r_c[g]] + [r_mask[g][j] for j in range(n_in) if x_bits[j]]
                for h in range(g):
                    al = newv()
                    # al == l_mask[g][n_in+h] & g_vals[h]
                    u, v = l_mask[g][n_in+h], g_vals[h]
                    clauses.extend([[-al, u], [-al, v], [al, -u, -v]])
                    l_terms.append(al)
                    ar = newv()
                    u, v = r_mask[g][n_in+h], g_vals[h]
                    clauses.extend([[-ar, u], [-ar, v], [ar, -u, -v]])
                    r_terms.append(ar)
                lv = newv(); rv = newv(); gv = newv()
                add_xor_chain(l_terms, 0, lv)
                add_xor_chain(r_terms, 0, rv)
                clauses.extend([[-gv, lv], [-gv, rv], [gv, -lv, -rv]])
                g_vals.append(gv)
            for o in range(n_out):
                if target_vecs[o][p_idx] < 0: continue
                o_terms = [o_c[o]] + [o_mask[o][j] for j in range(n_in) if x_bits[j]]
                for h in range(n_and):
                    ao = newv()
                    u, v = o_mask[o][n_in+h], g_vals[h]
                    clauses.extend([[-ao, u], [-ao, v], [ao, -u, -v]])
                    o_terms.append(ao)
                ov = newv()
                add_xor_chain(o_terms, 0, ov)
                clauses.append([ov] if target_vecs[o][p_idx] == 1 else [-ov])

        t0 = time.time()
        with Solver(name=SAT_NAME, bootstrap_with=clauses) as sol:
            sol.conf_budget(timeout_conflicts)
            res = sol.solve_limited()
            dt = time.time() - t0
            if res is True:
                mod = set(v for v in sol.get_model() if v > 0)
                gates = []
                for g in range(n_and):
                    ls = [j for j, v in enumerate(l_mask[g]) if v in mod] + ([-1] if l_c[g] in mod else [])
                    rs = [j for j, v in enumerate(r_mask[g]) if v in mod] + ([-1] if r_c[g] in mod else [])
                    gates.append((ls, rs))
                outs = []
                for o in range(n_out):
                    os_ = [j for j, v in enumerate(o_mask[o]) if v in mod] + ([-1] if o_c[o] in mod else [])
                    outs.append(os_)
                return "SAT", dt, gates, outs
            elif res is False:
                return "UNSAT", dt, None, None
            else:
                return "TIMEOUT", dt, None, None

    # Test 1: Can carry_pair (base, diff) on 6 bits (shift=000000) be computed in 4 ANDs (vs skip's 5 ANDs -> -1.00 T!)?
    pts6 = []
    v_base = []; v_diff = []
    for idx6 in range(64):
        b0 = (idx6 & 31) | ((idx6 & 32) << 1)
        b1 = b0 | 32
        if tr_c1[b0] >= 0 or tr_c1[b1] >= 0:
            pts6.append([(idx6 >> j) & 1 for j in range(6)])
            v_base.append(int(tr_c1[b1]))  # L6=1
            v_diff.append(int(tr_c1[b0] ^ tr_c1[b1]) if (tr_c1[b0]>=0 and tr_c1[b1]>=0) else -1)
    # Wait: if tr_c1[b1] < 0 and tr_c1[b0] >= 0, we need base ^ diff == tr_c1[b0]!
    # Better: encode target_0 = base (when b1 care), target_1 = base^diff (when b0 care)!
    # Wait: for base ^ (~s & diff), at s=1 it outputs base, at s=0 it outputs base ^ diff!
    # So target_0 = c1(L6=1), target_1 = c1(L6=0) -> outputs are base and e=base^c1(L6=0)!
    # Even simpler: target_0 = c1(L6=1), target_1 = c1(L6=0) (exact same linear span as {base, diff}!!)!
    v_s1 = []; v_s0 = []
    for idx6 in range(64):
        b0 = (idx6 & 31) | ((idx6 & 32) << 1)
        b1 = b0 | 32
        if tr_c1[b0] >= 0 or tr_c1[b1] >= 0:
            v_s1.append(int(tr_c1[b1]))
            v_s0.append(int(tr_c1[b0]))
    print(f"\n  [SAT 1] Searching 4-AND carry_pair (c1_L6=1, c1_L6=0) on 6 bits ({len(pts6)} care pts)...")
    st, dt, gs, os_ = encode_and_circuit_sat(6, pts6, [v_s1, v_s0], 4, timeout_conflicts=250000)
    print(f"    4-AND carry_pair (shift=0): {st} in {dt:.2f}s")
    if st == "SAT":
        print("    GATES:", gs)
        print("    OUTS:", os_)

    # Test 2: Can c1 DIRECTLY on 7 bits (113 care pts) be computed in 5 ANDs (vs skip's 6 ANDs -> -1.00 T!)?
    pts7 = []; v_c1 = []
    for b in range(128):
        if tr_c1[b] >= 0:
            pts7.append([(b >> j) & 1 for j in range(7)])
            v_c1.append(int(tr_c1[b]))
    print(f"\n  [SAT 2] Searching 5-AND c1 directly on 7 bits ({len(pts7)} care pts)...")
    st, dt, gs, os_ = encode_and_circuit_sat(7, pts7, [v_c1], 5, timeout_conflicts=250000)
    print(f"    5-AND direct c1 (7-bit): {st} in {dt:.2f}s")
    if st == "SAT":
        print("    GATES:", gs)
        print("    OUTS:", os_)
