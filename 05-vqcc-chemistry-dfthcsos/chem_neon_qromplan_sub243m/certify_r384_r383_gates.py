"""Certify ALL 4 official gates (e1<=20, e2<=20, E_gap>3.914898, lambda_eff~46.86) on our
new rank-reduced tables (super_pareto_r384, exact_pareto_r384, super_pareto_r383)!
Step 1: Repair one-body rows 0..75 optimally + coded one-body discrete descent (single +/-1/+/-4/+/-8
        AND all 72 legal (+/-2,+/-2) pairs in ker(b1)) AT guarded (W0, o0) until e1 < 19.90 mHa!
Step 2: Run official dfthc_refit.refit() + Jacobi gauge (arm B) holding e1<=19.999, e2<=19.999, E_gap>=3.914908!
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
import pareto_super_gpu as psg
import refit_pareto_tables as rpt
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


def polish_onebody_fast(w_u7, W, o, mod_slot):
    """Exact coded discrete descent on rows 0..75 at fixed (W, o), preserving ALL delta relations!"""
    w_lin = peg.u7_to_lin(w_u7).copy()
    w1 = w_lin[:76].copy()
    lo1 = lo_all[:76]; hi1 = hi_all[:76]
    mod_cols = np.repeat(mod_slot, 5)

    u2 = chem.decode((w_u7[76:] * chem.step).reshape(9, 127, 75), edges)
    X = chem.factors(u2, W)
    h1p = ref["h"] - chem.square(o.ravel() @ X)
    ev, Q = np.linalg.eigh(h1p)

    def eval_e1(w1_lin):
        u1 = chem.decode((w1_lin & 127) * chem.step, edges)
        aa, bb = linear_sum_assignment(-np.abs(u1 @ Q))
        mu = np.empty_like(ev); mu[aa] = ev[bb]
        R = u1.T @ (mu[:, None] * u1) - h1p
        return float(np.linalg.norm(R)), R, mu, u1

    e1, R, mu, u = eval_e1(w1)
    print(f"  [ob] start e1 = {e1*1e3:.4f} mHa", flush=True)

    # 1. Single-word legal moves (+/- mod_cols)
    for sw in range(30):
        v = np.zeros((76, 150, 76), dtype=np.float64)
        v[..., 0] = 1.0
        for c, (a_e, b_e) in enumerate(edges):
            step_c = int(mod_cols[c])
            th = w1[:, c]
            co = np.broadcast_to(np.cos((th[:, None] & 127) * chem.step), (76, 150)).copy()
            si = np.broadcast_to(np.sin((th[:, None] & 127) * chem.step), (76, 150)).copy()
            cm = th - step_c; cp = th + step_c
            vm = cm >= lo1[:, c]; vp = cp <= hi1[:, c]
            alts = np.stack([np.where(vm, cm, th), np.where(vp, cp, th)], axis=1)
            co[:, 2 * c : 2 * c + 2] = np.cos((alts & 127) * chem.step)
            si[:, 2 * c : 2 * c + 2] = np.sin((alts & 127) * chem.step)
            v[..., b_e] = v[..., a_e] * si
            v[..., a_e] *= co
        dv = v - u[:, None, :]
        n2 = np.sum(dv ** 2, axis=-1)
        gain = 2.0 * mu[:, None] * np.sum((dv @ R) * (v + u[:, None, :]), axis=-1) + (mu[:, None] ** 2) * (2.0 * n2 - 0.5 * n2 ** 2)
        gain[n2 < 1e-13] = np.inf
        idx_g = gain.argmin(1); g_min = gain.min(1)
        order = np.argsort(g_min); cnt = int(np.sum(g_min < -1e-15))
        imp = False
        while cnt > 0:
            rr = order[:cnt]
            tr = w1.copy()
            col_c = idx_g[rr] // 2
            sgn_c = 2 * (idx_g[rr] % 2) - 1
            cand = tr[rr, col_c] + sgn_c * mod_cols[col_c]
            ok = (cand >= lo1[rr, col_c]) & (cand <= hi1[rr, col_c])
            tr[rr[ok], col_c[ok]] = cand[ok]
            en, Rn, mun, un = eval_e1(tr)
            if en < e1 - 1e-13:
                w1, e1, R, mu, u = tr, en, Rn, mun, un
                imp = True; break
            cnt //= 2
        if not imp:
            break
    print(f"  [ob] after single-word descent: e1 = {e1*1e3:.4f} mHa", flush=True)

    # 2. Vectorized legal (+/-2, +/-2) pair moves on rows 0..75!
    pairs = psg.get_legal_b1_pairs(w_u7)
    moves = [(k, c1, c2, s1, s2, r2_k, r2_n) for (k, c1, c2, r2_k, r2_n) in pairs for s1 in (-2, 2) for s2 in (-2, 2)]
    M = len(moves)
    for sw in range(12):
        best_g = np.zeros(76, dtype=np.float64)
        best_m = np.full(76, -1, dtype=np.int64)
        # Vectorized over all 76 rows for each move! (M ~ 288 -> 288 tiny 76x76 decodes = 0.2s/sweep!)
        for mi, (k, c1, c2, s1, s2, r2_k, r2_n) in enumerate(moves):
            n1 = w1[:, c1] + s1; n2 = w1[:, c2] + s2
            ok = (n1 >= lo1[:, c1]) & (n1 <= hi1[:, c1]) & (n2 >= lo1[:, c2]) & (n2 <= hi1[:, c2])
            if r2_k or r2_n:
                f1 = ((n1 ^ w1[:, c1]) >> 2) & 1
                f2 = ((n2 ^ w1[:, c2]) >> 2) & 1
                j1, j2 = c1 - 5 * k, c2 - 5 * k
                for rm in r2_k + r2_n:
                    ok &= ((((rm >> j1) & 1) * f1 ^ ((rm >> j2) & 1) * f2) == 0)
            if not np.any(ok):
                continue
            tr = w1.copy()
            tr[ok, c1] = n1[ok]; tr[ok, c2] = n2[ok]
            vi = chem.decode((tr & 127) * chem.step, edges)
            dv = vi - u
            dn2 = np.sum(dv ** 2, axis=1)
            gi = 2.0 * mu * np.sum((dv @ R) * (vi + u), axis=1) + (mu ** 2) * (2.0 * dn2 - 0.5 * dn2 ** 2)
            gi[~ok] = 0.0
            better = gi < best_g - 1e-13
            best_g[better] = gi[better]
            best_m[better] = mi
        cand_rows = np.flatnonzero(best_m >= 0)
        if len(cand_rows) == 0:
            break
        order = cand_rows[np.argsort(best_g[cand_rows])]
        cnt = len(order); imp = False
        while cnt > 0:
            rr = order[:cnt]
            tr = w1.copy()
            for ri in rr:
                _, c1, c2, s1, s2, _, _ = moves[int(best_m[ri])]
                tr[ri, c1] += s1; tr[ri, c2] += s2
            en, Rn, mun, un = eval_e1(tr)
            if en < e1 - 1e-13:
                w1, e1, R, mu, u = tr, en, Rn, mun, un
                imp = True; break
            cnt //= 2
        if not imp:
            break
    print(f"  [ob] after vectorized (+/-2,+/-2) pair descent: e1 = {e1*1e3:.4f} mHa", flush=True)
    w_out = w_u7.copy()
    w_out[:76] = w1 & 127
    return w_out, e1


def main():
    for fname, locked_b2 in [
        ("super_pareto_r384.npz", [12, 13]),
        ("exact_pareto_r384.npz", [7, 8]),
        ("super_pareto_r383.npz", [8, 9, 12, 13]),
    ]:
        fp = WORK / fname
        if not fp.exists():
            continue
        t0 = time.time()
        print(f"\n================ CERTIFYING {fname} ================", flush=True)
        d = dict(np.load(fp))
        w = rpt.repair_onebody_for_new_b2(d["angle_words"].astype(np.int64))
        r_target = cq.verify_delta_ranks(w)
        mod_slot = np.full(15, 4, dtype=np.int64)
        mod_slot[0] = 1
        for k in locked_b2:
            mod_slot[k] = 8
        # Polish one-body at guarded (W0, o0) BEFORE calling dfthc_refit!
        w, e1_p = polish_onebody_fast(w, W0, o0, mod_slot)
        assert cq.verify_delta_ranks(w) == r_target

        # Also check if we can start from a small W step toward lower e2 while keeping e1 < 20!
        tmp_npz = WORK / f"_cert_{fname}"
        np.savez(tmp_npz, H1_I=g["H1_I"], H2_I=g["H2_I"], Hsym_lower=g["Hsym_lower"],
                 U=chem.decode((w[76:] * chem.step).reshape(9, 127, 75), edges),
                 W=g["W"], angle_words=w, tree_edges=edges)
        P = dr.femoco_problem(tmp_npz, w, 7, VDIR)
        m0 = P.official(P.y0())
        print(f"  At guarded (W0, H2_I0): e1={m0['error_1']*1e3:.4f} e2={m0['error_2']*1e3:.4f} gap={m0['E_gap']:.6f} leff={m0['lambda_eff']:.6f}", flush=True)

        # Run constrained dfthc_refit! Try e1_target = None (ineq <= 19.9995) AND if e1 > 19.9995, explicit e1=19.995!
        e1_tgt = None if m0["error_1"] * 1e3 <= 19.995 else 19.995
        res = dr.refit(P, P.y0(), (e1_tgt, 19.998, 3.914908), max_evals=250)
        if res["y"] is not None:
            m1 = P.official(res["y"])
            print(f"  REFIT 1 ({time.time()-t0:.1f}s, {res['evals']} evals): e1={m1['error_1']*1e3:.4f} e2={m1['error_2']*1e3:.4f} gap={m1['E_gap']:.6f} leff={m1['lambda_eff']:.6f} PASS={P.passes(m1)}", flush=True)
            if P.passes(m1):
                w_opt, wB_opt = P.split(res["y"])
                # Also run 1 Jacobi gauge polish!
                o_opt = wB_opt - w_opt.sum(1)
                from rotate import jacobi
                x_cat = np.concatenate((w_opt, wB_opt[:, None, :]), axis=1)
                y_cat = jacobi(x_cat, nround=10)
                w_rot, wB_rot = y_cat[:, :-1], y_cat[:, -1]
                m2 = P.official(P.from_weights(w_rot, wB_rot))
                if P.passes(m2) and m2["lambda_eff"] < m1["lambda_eff"]:
                    w_opt, wB_opt, m1 = w_rot, wB_rot, m2
                print(f"  *** ALL 4 OFFICIAL GATES PASS! *** ranks={r_target} sum={sum(r_target)} | e1={m1['error_1']*1e3:.4f} e2={m1['error_2']*1e3:.4f} gap={m1['E_gap']:.6f} leff={m1['lambda_eff']:.6f}", flush=True)
                out_p = WORK / f"PASS_{fname}"
                np.savez(out_p, H1_I=g["H1_I"], H2_I=wB_opt, Hsym_lower=g["Hsym_lower"],
                         U=chem.decode((w[76:] * chem.step).reshape(9, 127, 75), edges),
                         W=w_opt, angle_words=w, tree_edges=edges)
        else:
            print(f"  REFIT 1 failed: stop={res['stop']} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
