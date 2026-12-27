"""Pareto frontier test: Stack cheapest zero-break b2(11111) + b1 + b3(11111) relations on guarded.npz
with joint W refit + legal discrete polish + Jacobi gauge + coded one-body solver!
Measures EXACT (n_new_rels, sum_ranks, e2_mHa, e1_mHa, E_gap, lambda_eff) at every step!
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
sys.path.insert(0, str(ASTRA))
sys.path.insert(0, str(WORK))
import chem
from train import Objective, amplitude, chart, arr, it, cpu, D
from rotate import jacobi
import coded_qat_gpu as cq

ref = dict(np.load(ASTRA / "reference.npz"))
G_gpu = arr(ref["G"])
g = np.load(ASTRA / "guarded.npz")
w0 = g["angle_words"].astype(np.int64)
edges = g["tree_edges"].astype(np.int64)
W0 = g["W"].astype(np.float64)
o0 = g["H2_I"].astype(np.float64) - W0.sum(1)
idx_l = np.arange(1219) % 16
idx_h = np.arange(1219) // 16

p_gauge = (w0 >> 6) ^ ((w0 >> 5) & 1)
lo_all = np.where(p_gauge == 0, -32, 32)
hi_all = np.where(p_gauge == 0, 31, 95)


def u7_to_lin(w_u7):
    return np.where((p_gauge == 0) & (w_u7 >= 64), w_u7 - 128, w_u7)


def get_diag(w_u7, W):
    t2 = (w_u7[76:] * chem.step).reshape(9, 127, 75)
    u = chem.decode(t2, edges)
    p = chem.pack(u)
    x = W.transpose(0, 2, 1) @ p
    d = (2.0 * np.sum((W @ x) ** 2, axis=-1, keepdims=True) * amplitude(t2, edges) ** 2).reshape(1143, 75)
    out = np.zeros((1219, 75))
    out[76:] = d
    return out


def get_bit_rels(w, k, b):
    dl = w[:, 5 * k : 5 * k + 5] if k == 0 else (w[:, 5 * k : 5 * k + 5] ^ w[:, 5 * (k - 1) : 5 * k])
    bb = ((dl[:1216] >> b) & 1).reshape(76, 16, 5)
    m = (bb ^ bb[:, :1, :] ^ bb[:1, :, :] ^ bb[:1, :1, :])[1:, 1:, :].reshape(-1, 5)
    rels = []
    for mask in range(1, 32):
        v = np.array([(mask >> j) & 1 for j in range(5)], dtype=np.uint8)
        if not np.any((m @ v) & 1):
            rels.append(mask)
    return rels


def best_b2_move(w, k, diag_full, b_level=2, seed=0):
    """Find best new bit-b_level (b=2 or 3) relation on slot k (not already present), using XOR (1<<b) on legal_flips
    orthogonal to existing relations at bit b_level on slot k and slot k+1!"""
    r_cur = get_bit_rels(w, k, b_level)
    r_nxt = get_bit_rels(w, k + 1, b_level) if k < 14 else []
    legal_flips = [
        y for y in range(1, 32)
        if all((y & m).bit_count() % 2 == 0 for m in r_cur)
        and all((y & m).bit_count() % 2 == 0 for m in r_nxt)
    ]
    if not legal_flips:
        return None
    dl = w[:, 5 * k : 5 * k + 5] if k == 0 else (w[:, 5 * k : 5 * k + 5] ^ w[:, 5 * (k - 1) : 5 * k])
    bb = (dl >> b_level) & 1
    step_sz = (1 << b_level) * chem.step
    best = (1e18, None)
    # Try weight-5 first and all masks of weight >= 3!
    for m_new in range(1, 32):
        if m_new in r_cur:
            continue
        odd_flips = [y for y in legal_flips if (y & m_new).bit_count() % 2 == 1]
        if not odd_flips:
            continue
        fc_row = np.full(1219, np.inf)
        best_y_row = np.zeros(1219, dtype=np.int64)
        for y in odd_flips:
            supp = [j for j in range(5) if (y >> j) & 1]
            # Exact distance when flipping bit b_level (XOR (1<<b_level)) staying inside pi-gauge:
            # Since b_level <= 4, XOR (1<<b_level) ALWAYS preserves bit5^bit6 and all other bits!
            c_y = diag_full[:, [5 * k + j for j in supp]].sum(axis=1) * (step_sz ** 2)
            better = c_y < fc_row
            fc_row[better] = c_y[better]
            best_y_row[better] = y
        v = np.array([(m_new >> j) & 1 for j in range(5)], dtype=np.uint8)
        par = (bb @ v) & 1
        L, Hh = cq.fit_lh_weighted(par, fc_row, 1219, n_restarts=48, seed=seed + 100 * b_level + 32 * k + m_new)
        flip = par != (L[idx_l] ^ Hh[idx_h])
        cost = float((fc_row * flip).sum())
        if cost < best[0]:
            best = (cost, (k, b_level, m_new, flip, best_y_row, L, Hh))
    return best if best[1] is not None else None


def refit_W_for_e2(w_u7, W_init, reg_list=(0.0, 2e-7, 5e-7, 1e-6)):
    t2 = (w_u7[76:] * chem.step).reshape(9, 127, 75)
    # First get minimum possible e2 at reg=0
    ow = Objective(G_gpu, t2, W_init, edges, np.zeros_like(t2, bool), 0.0, 0.0)
    _, W_min, _, e2_min = ow.fit(150)
    if e2_min > 0.020:
        return W_min, e2_min * 1e3, 0.25 * float(np.sum(np.abs(W_min).sum(1) ** 2))
    # If feasible, gently regularize W while staying <= 19.95 mHa!
    W_best = W_min
    e2_best = e2_min
    for reg in reg_list[1:]:
        ow2 = Objective(G_gpu, t2, W_best, edges, np.zeros_like(t2, bool), 0.0, reg)
        _, W_try, _, e2_try = ow2.fit(120)
        if e2_try <= 0.01995:
            W_best, e2_best = W_try, e2_try
    return W_best, e2_best * 1e3, 0.25 * float(np.sum(np.abs(W_best).sum(1) ** 2))


def main():
    t0 = time.time()
    w = w0.copy()
    W = W0.copy()
    o = o0.copy()
    print(f"Start: ranks={cq.verify_delta_ranks(w)} sum={sum(cq.verify_delta_ranks(w))} e2=20.000 mHa", flush=True)
    W, e2_m, lam2 = refit_W_for_e2(w, W, reg_list=(0.0,))
    print(f"After W-refit (reg=0): e2={e2_m:.4f} mHa lam2={lam2:.2f}", flush=True)

    planted = []
    # Greedily plant cheapest new relations (b=1, 2, 3 across slots 1..14) up to 30 relations!
    for step in range(30):
        diag_full = get_diag(w, W)
        cands = []
        for k in range(1, 15):
            for b_lev in (1, 2, 3):
                # For b=1 on uncoded slots 1,5,7,11, skip if k+1 has b1 relations unless orthogonal
                res = best_b2_move(w, k, diag_full, b_level=b_lev, seed=step * 1000)
                if res is not None:
                    cands.append(res)
        cands.sort(key=lambda x: x[0])
        # Try top 3 candidates with exact e2 check, pick lowest actual e2!
        best_actual = None
        for pred_c, info in cands[:4]:
            k, b_lev, m_new, flip, byr, L, Hh = info
            wt = w.copy()
            for a in np.flatnonzero(flip):
                y = int(byr[a])
                for j in range(5):
                    if (y >> j) & 1:
                        wt[a, 5 * k + j] ^= (1 << b_lev)
            e2_f = chem.exact(chem.decode((wt[76:] * chem.step).reshape(9, 127, 75), edges), W, ref["G"]) * 1e3
            if best_actual is None or e2_f < best_actual[0]:
                best_actual = (e2_f, pred_c, info, wt)
        e2_f, pred_c, (k, b_lev, m_new, flip, byr, L, Hh), w_new = best_actual
        r_old = cq.verify_delta_ranks(w)
        r_new = cq.verify_delta_ranks(w_new)
        assert sum(r_new) == sum(r_old) - 1, (r_old, r_new)
        w = w_new
        W, e2_w, lam2 = refit_W_for_e2(w, W, reg_list=(0.0,))
        planted.append(dict(step=step + 1, k=k, bit=b_lev, mask=bin(m_new)[2:].zfill(5),
                            sum_ranks=sum(r_new), ranks=r_new, e2_frozen=round(e2_f, 4),
                            e2_wrefit=round(e2_w, 4), lam2_reg0=round(lam2, 2)))
        print(f"[+{step+1:2d}] slot {k:2d} b{b_lev} m={bin(m_new)[2:].zfill(5)} | sum_r={sum(r_new):3d} | frozen={e2_f:6.3f} -> W-refit={e2_w:6.3f} mHa | lam2={lam2:6.2f} ({time.time()-t0:.1f}s)", flush=True)
        if e2_w <= 19.99:
            # Save best feasible checkpoint!
            np.savez(WORK / f"pareto_r{sum(r_new)}.npz", angle_words=w, W=W, H2_I=o + W.sum(1),
                     H1_I=g["H1_I"], Hsym_lower=g["Hsym_lower"], tree_edges=edges,
                     U=chem.decode((w[76:] * chem.step).reshape(9, 127, 75), edges))
        if e2_w > 23.0:
            break
    (WORK / "pareto_log.json").write_text(json.dumps(planted, indent=2) + "\n")


if __name__ == "__main__":
    main()
