"""Fix one-body rows 0..75 optimally (preserving exact b2 parity + all guarded relations!)
and run official constrained dfthc_refit.refit() on our planted Pareto tables (r384, r383)!
"""
import sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
VDIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
REFIT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\tools\dfthc-refit")
sys.path.insert(0, str(ASTRA))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(REFIT_DIR))

import chem
import coded_qat_gpu as cq
import pareto_exact_gpu as peg
import dfthc_refit as dr

g = np.load(ASTRA / "guarded.npz")
ref = dict(np.load(ASTRA / "reference.npz"))
w_guard = g["angle_words"].astype(np.int64)
edges = g["tree_edges"].astype(np.int64)
W0 = g["W"].astype(np.float64)
o0 = g["H2_I"].astype(np.float64) - W0.sum(1)
p_gauge = (w_guard >> 6) ^ ((w_guard >> 5) & 1)
lo_all = np.where(p_gauge == 0, -32, 32)
hi_all = np.where(p_gauge == 0, 31, 95)


def repair_onebody_for_new_b2(w_u7):
    """Starting from guarded.npz's EXACT rows 0..75 (e1 = 20.000 mHa!), apply the MINIMUM-e1-COST
    (+/-4) flips on rows 0..75 to satisfy ALL bit-2 relations of w_u7[76:] (keeping b0, b1, pi-gauge exact!)."""
    w_lin = peg.u7_to_lin(w_guard).copy()
    w_lin[76:] = peg.u7_to_lin(w_u7)[76:]
    # Reference h1_prime at guarded (W0, o0)
    u2 = chem.decode((w_u7[76:] * chem.step).reshape(9, 127, 75), edges)
    X = chem.factors(u2, W0)
    h1p = ref["h"] - chem.square(o0.ravel() @ X)
    ev, Q = np.linalg.eigh(h1p)
    u1_0 = chem.decode((w_guard[:76] * chem.step), edges)
    aa, bb = linear_sum_assignment(-np.abs(u1_0 @ Q))
    mu = np.empty_like(ev); mu[aa] = ev[bb]

    idx_l = np.arange(1219) % 16
    idx_h = np.arange(1219) // 16
    # Check which slots k have NEW bit-2 relations in w_u7!
    for k in range(1, 15):
        r2 = peg.get_bit_rels(w_u7, k, 2)
        if not r2:
            continue
        # Take basis of r2 (usually 1 mask m)
        m = r2[0]
        v = np.array([(m >> j) & 1 for j in range(5)], dtype=np.uint8)
        # Extract exact L(l) ^ H(h) from w_u7[76:] (banks 5..75 + rows 76..79 in bank 4)!
        dl = w_u7[:, 5 * k : 5 * k + 5] ^ w_u7[:, 5 * (k - 1) : 5 * k]
        par_full = (((dl >> 2) & 1) @ v) & 1
        # Fit L[0..15] from bank 5 (rows 80..95): L[l] = par[80+l] ^ par[80]
        L = (par_full[80:96] ^ par_full[80]).astype(np.uint8)
        # H[4] is FIXED by row 76 (l=12): H[4] = par[76] ^ L[12]
        H4 = int(par_full[76] ^ L[12])
        # Verify H[4] on rows 76..79!
        assert all((par_full[76 + t] ^ L[12 + t]) == H4 for t in range(4))
        # Now for each one-body row a in 0..75, compute exact e1 cost of flipping each j in supp(m) by -4 or +4!
        supp = [j for j in range(5) if (m >> j) & 1]
        cur_par_ob = ((((w_guard[:76, 5 * k : 5 * k + 5] ^ w_guard[:76, 5 * (k - 1) : 5 * k]) >> 2) & 1) @ v) & 1
        row_cost = np.full(76, np.inf)
        row_best = [(supp[0], 4)] * 76
        R0 = u1_0.T @ (mu[:, None] * u1_0) - h1p
        for a in range(76):
            for j in supp:
                c = 5 * k + j
                for sgn in (-4, 4):
                    nv = w_lin[a, c] + sgn
                    if nv < lo_all[a, c] or nv > hi_all[a, c]:
                        continue
                    wt = w_lin[a].copy(); wt[c] = nv
                    vi = chem.decode((wt & 127) * chem.step, edges)
                    dv = vi - u1_0[a]
                    dn2 = float(np.dot(dv, dv))
                    dl_a = 2.0 * mu[a] * float(np.dot(R0 @ dv, vi + u1_0[a])) + (mu[a] ** 2) * (2.0 * dn2 - 0.5 * dn2 ** 2)
                    if dl_a < row_cost[a]:
                        row_cost[a] = dl_a
                        row_best[a] = (j, sgn)
        # For banks h in 0..3, H[h] is FREE (pick 0 or 1 minimizing total cost on that bank!). Bank 4 has H[4] = H4 FIXED!
        H_ob = np.zeros(5, dtype=np.uint8)
        H_ob[4] = H4
        for h_b in range(4):
            rows_h = np.arange(16 * h_b, 16 * h_b + 16)
            c0 = sum(row_cost[a] for a in rows_h if (cur_par_ob[a] ^ L[a % 16]) == 1)
            c1 = sum(row_cost[a] for a in rows_h if (cur_par_ob[a] ^ L[a % 16]) == 0)
            H_ob[h_b] = 0 if c0 <= c1 else 1
        # Apply flips on rows 0..75!
        n_flips = 0
        for a in range(76):
            tgt = int(L[a % 16] ^ H_ob[a // 16])
            if cur_par_ob[a] != tgt:
                j, sgn = row_best[a]
                w_lin[a, 5 * k + j] += sgn
                n_flips += 1
        print(f"  Repaired one-body for slot {k:2d} b2 m={bin(m)[2:].zfill(5)}: flipped {n_flips}/76 rows", flush=True)
    w_out = w_lin & 127
    assert cq.verify_delta_ranks(w_out) == cq.verify_delta_ranks(w_u7), (cq.verify_delta_ranks(w_out), cq.verify_delta_ranks(w_u7))
    return w_out


def main():
    for fname in ["super_pareto_r384.npz", "exact_pareto_r384.npz", "super_pareto_r383.npz"]:
        fp = WORK / fname
        if not fp.exists():
            continue
        d = dict(np.load(fp))
        w = repair_onebody_for_new_b2(d["angle_words"].astype(np.int64))
        tmp_npz = WORK / f"_tmp_{fname}"
        np.savez(tmp_npz, H1_I=g["H1_I"], H2_I=g["H2_I"], Hsym_lower=g["Hsym_lower"],
                 U=chem.decode((w[76:] * chem.step).reshape(9, 127, 75), edges),
                 W=g["W"], angle_words=w, tree_edges=edges)
        P = dr.femoco_problem(tmp_npz, w, 7, VDIR)
        m0 = P.official(P.y0())
        print(f"\n=== {fname} (repaired ob, guarded W0): e1={m0['error_1']*1e3:.4f} e2={m0['error_2']*1e3:.4f} gap={m0['E_gap']:.6f} leff={m0['lambda_eff']:.6f} ===", flush=True)
        t0 = time.time()
        res = dr.refit(P, P.y0(), (None, 19.999, 3.914908), max_evals=220)
        if res["y"] is not None:
            m1 = P.official(res["y"])
            print(f"  REFIT RESULT ({time.time()-t0:.1f}s, {res['evals']} evals): e1={m1['error_1']*1e3:.4f} e2={m1['error_2']*1e3:.4f} gap={m1['E_gap']:.6f} leff={m1['lambda_eff']:.6f} PASS={P.passes(m1)}", flush=True)
            if P.passes(m1):
                w_opt, wB_opt = P.split(res["y"])
                out_p = WORK / f"PASS_{fname}"
                np.savez(out_p, H1_I=g["H1_I"], H2_I=wB_opt, Hsym_lower=g["Hsym_lower"],
                         U=chem.decode((w[76:] * chem.step).reshape(9, 127, 75), edges),
                         W=w_opt, angle_words=w, tree_edges=edges)
                print(f"  *** SAVED ALL-4-GATES PASSING TABLE: {out_p} ***", flush=True)
        else:
            print(f"  refit failed: stop={res['stop']} ({time.time()-t0:.1f}s, {res['evals']} evals)", flush=True)


if __name__ == "__main__":
    main()
