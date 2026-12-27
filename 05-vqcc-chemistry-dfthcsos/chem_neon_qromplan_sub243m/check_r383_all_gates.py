"""Check ALL 4 official gates (error_1, error_2, E_gap, Lambda, lambda_eff) on super_pareto_r383.npz!
Optimizes offset o (leaving e2 invariant), runs coded one-body discrete descent (single +/-1/+/-4/+/-8
+ legal (+/-2,+/-2) pairs in ker(b1)) on rows 0..75 preserving ALL 67 delta relations, then Jacobi gauge!
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
VDIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, str(ASTRA))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(VDIR))
import chem
from train import Objective, arr
from rotate import jacobi
import coded_qat_gpu as cq
import pareto_exact_gpu as peg
import pareto_super_gpu as psg

ref = dict(np.load(ASTRA / "reference.npz"))
g0 = np.load(ASTRA / "guarded.npz")
w_guard = g0["angle_words"].astype(np.int64)
p_gauge = (w_guard >> 6) ^ ((w_guard >> 5) & 1)
lo_all = np.where(p_gauge == 0, -32, 32)
hi_all = np.where(p_gauge == 0, 31, 95)


def polish_onebody_coded(w_u7, W, o, edges, mod_slot):
    """Exact coded discrete descent on one-body rows 0..75 keeping ALL delta relations 100% invariant!"""
    w_lin = peg.u7_to_lin(w_u7).copy()
    w1 = w_lin[:76].copy()
    lo1 = lo_all[:76]
    hi1 = hi_all[:76]
    mod_cols = np.repeat(mod_slot, 5)  # (75,)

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
    print(f"  One-body start: e1 = {e1*1e3:.4f} mHa", flush=True)

    # First: single-word legal moves (+/- mod_cols)
    for sw in range(40):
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
                imp = True
                break
            cnt //= 2
        if not imp:
            break
    print(f"  After single-word coded descent: e1 = {e1*1e3:.4f} mHa", flush=True)

    # Second: legal (+/-2, +/-2) pair moves in ker(b1) on rows 0..75!
    pairs = psg.get_legal_b1_pairs(w_u7)
    moves = [(k, c1, c2, s1, s2, r2_k, r2_n) for (k, c1, c2, r2_k, r2_n) in pairs for s1 in (-2, 2) for s2 in (-2, 2)]
    for sw in range(15):
        best_e = e1; best_w1 = None
        # Evaluate row-by-row greedy best pair move!
        improved_any = False
        for row_i in range(76):
            cur_u = u[row_i]
            best_g = -1e-13; best_mv = None
            for k, c1, c2, s1, s2, r2_k, r2_n in moves:
                n1 = w1[row_i, c1] + s1; n2 = w1[row_i, c2] + s2
                if n1 < lo1[row_i, c1] or n1 > hi1[row_i, c1] or n2 < lo1[row_i, c2] or n2 > hi1[row_i, c2]:
                    continue
                if r2_k or r2_n:
                    f1 = ((n1 ^ w1[row_i, c1]) >> 2) & 1
                    f2 = ((n2 ^ w1[row_i, c2]) >> 2) & 1
                    j1, j2 = c1 - 5 * k, c2 - 5 * k
                    bad = False
                    for rm in r2_k + r2_n:
                        if (((rm >> j1) & 1) * f1) ^ (((rm >> j2) & 1) * f2):
                            bad = True; break
                    if bad:
                        continue
                row_try = w1[row_i].copy(); row_try[c1] = n1; row_try[c2] = n2
                v_i = chem.decode((row_try & 127) * chem.step, edges)
                dv_i = v_i - cur_u
                dn2 = float(np.dot(dv_i, dv_i))
                g_i = 2.0 * mu[row_i] * float(np.dot(R @ dv_i, v_i + cur_u)) + (mu[row_i] ** 2) * (2.0 * dn2 - 0.5 * dn2 ** 2)
                if g_i < best_g:
                    best_g = g_i; best_mv = (c1, c2, n1, n2)
            if best_mv is not None:
                c1, c2, n1, n2 = best_mv
                tr = w1.copy(); tr[row_i, c1] = n1; tr[row_i, c2] = n2
                en, Rn, mun, un = eval_e1(tr)
                if en < e1 - 1e-13:
                    w1, e1, R, mu, u = tr, en, Rn, mun, un
                    improved_any = True
        if not improved_any:
            break
    print(f"  After (+/-2,+/-2) pair coded descent: e1 = {e1*1e3:.4f} mHa", flush=True)
    w_out = w_u7.copy()
    w_out[:76] = w1 & 127
    return w_out, e1


def main():
    t0 = time.time()
    d = dict(np.load(WORK / "super_pareto_r383.npz"))
    w = d["angle_words"].astype(np.int64)
    W = d["W"].astype(np.float64)
    edges = d["tree_edges"].astype(np.int64)
    o = d["H2_I"].astype(np.float64) - W.sum(1)
    r_init = cq.verify_delta_ranks(w)
    print("Loaded super_pareto_r383.npz | ranks:", r_init, "sum=", sum(r_init), flush=True)
    print("Before polish:", cq.eval_all(w, W, o, edges, ref), flush=True)

    # 1. Optimize o + Jacobi (keeps e2 100% invariant!)
    W, o = cq.polish_o_and_jacobi(w, W, o, edges, ref)
    print("After o + Jacobi:", cq.eval_all(w, W, o, edges, ref), flush=True)

    # 2. Polish one-body rows 0..75 keeping ALL 67 relations exact!
    mod_slot = np.full(15, 4, dtype=np.int64)
    mod_slot[0] = 1
    for k in [8, 9, 12, 13]:
        mod_slot[k] = 8
    w, e1 = polish_onebody_coded(w, W, o, edges, mod_slot)
    r_after = cq.verify_delta_ranks(w)
    assert r_after == r_init, (r_after, r_init)

    # 3. Also run a small reg sweep on W to tighten lambda_eff while staying <= 19.98 mHa!
    t2 = (w[76:] * chem.step).reshape(9, 127, 75)
    G_gpu = arr(ref["G"])
    best_W, best_o, best_m = W, o, cq.eval_all(w, W, o, edges, ref)
    for reg in (2e-7, 5e-7, 1e-6, 1.5e-6, 2e-6):
        ow = Objective(G_gpu, t2, best_W, edges, np.zeros_like(t2, bool), 0.0, reg)
        _, Wt, _, _ = ow.fit(120)
        Wt, ot = cq.polish_o_and_jacobi(w, Wt, best_o, edges, ref)
        mt = cq.eval_all(w, Wt, ot, edges, ref)
        print(f"  reg={reg:.1e}: e1={mt['e1_mHa']:.4f} e2={mt['e2_mHa']:.4f} gap={mt['E_gap']:.6f} leff={mt['lambda_eff']:.6f}", flush=True)
        if mt["e2_mHa"] <= 19.98 and mt["E_gap"] > 3.914898 and mt["lambda_eff"] < best_m["lambda_eff"]:
            best_W, best_o, best_m = Wt, ot, mt

    # Re-polish one-body at best_W, best_o!
    w, _ = polish_onebody_coded(w, best_W, best_o, edges, mod_slot)
    assert cq.verify_delta_ranks(w) == r_init
    m_fin = cq.eval_all(w, best_W, best_o, edges, ref)
    print("\n=== FINAL super_pareto_r383_ready.npz ===", flush=True)
    print("  ranks:", cq.verify_delta_ranks(w), "sum=", sum(cq.verify_delta_ranks(w)), flush=True)
    print("  metrics:", m_fin, flush=True)
    ok = (m_fin["e1_mHa"] <= 20.0 and m_fin["e2_mHa"] <= 20.0 and m_fin["E_gap"] > 3.914898 and m_fin["Lambda"] > 49.0)
    print("  ALL 4 GATES PASS?", ok, f"({time.time()-t0:.1f}s)", flush=True)
    np.savez(WORK / "super_pareto_r383_ready.npz",
             H1_I=d["H1_I"], H2_I=best_o + best_W.sum(1), Hsym_lower=d["Hsym_lower"],
             U=chem.decode((w[76:] * chem.step).reshape(9, 127, 75), edges),
             W=best_W, angle_words=w, tree_edges=edges)


if __name__ == "__main__":
    main()
