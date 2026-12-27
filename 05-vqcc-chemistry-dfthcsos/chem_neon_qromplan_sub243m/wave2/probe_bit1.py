import sys, os, time, numpy as np, torch
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\src")
os.chdir(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\src")
import chem
from finish import metrics
from synth import Cache, wordcols, basis

ref = chem.problem(); G = ref["G"]
d = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50\guarded.npz")
w0 = d["angle_words"].astype(np.int64); tree = d["tree_edges"].astype(np.int64)
W0 = d["W"].astype(np.float64); H2_I0 = d["H2_I"].astype(np.float64)
o0 = H2_I0 - W0.sum(1)
u0_full = chem.decode(w0 * chem.step, tree)
dev = torch.device("cuda")
Gt = torch.tensor(G, device=dev, dtype=torch.float64)
c0 = Cache()
w_norm2 = np.sum(W0**2, axis=2).reshape(-1)


def min_cost_parity_plant(w_cur, k, chain_ks, slot_mask, bit_idx=1):
    """Plant XOR_{s in slot_mask} ((delta_k[:, s] >> bit_idx) & 1) == g[l] ^ h[H]
    using the cheapest of {+2^b, -2^b} (preserving wire bit5^bit6 and all lower bits!)
    on the cheapest single slot s in slot_mask across chain_ks."""
    slots = [s for s in range(5) if (slot_mask >> s) & 1]
    u_base = chem.decode(w_cur * chem.step, tree)
    step_val = 1 << bit_idx
    # Build 2*len(slots) candidate moves per row: (slot, delta in {+step_val, -step_val})
    cands = []
    costs = []
    for s in slots:
        cols = [5 * kc + s for kc in chain_ks]
        for dv in (+step_val, -step_val):
            wf = w_cur.copy()
            new_vals = (wf[:, cols] + dv) % 128
            # Check wire bit5^bit6 preserved on all cols!
            old_w = ((wf[:, cols] >> 5) ^ (wf[:, cols] >> 6)) & 1
            new_w = ((new_vals >> 5) ^ (new_vals >> 6)) & 1
            bad = np.any(old_w != new_w, axis=1)
            wf[:, cols] = new_vals
            uf = chem.decode(wf * chem.step, tree)
            du2 = np.sum((uf - u_base) ** 2, axis=1)
            c_row = np.zeros(1219, dtype=np.float64)
            c_row[:76] = du2[:76] * 1.0
            c_row[76:] = du2[76:] * w_norm2 * 5.0
            c_row[bad] = 1e9
            cands.append((cols, dv))
            costs.append(c_row)
    costs = np.stack(costs, axis=1)
    best_m = np.argmin(costs, axis=1)
    row_wt = costs[np.arange(1219), best_m]

    cur_p = np.zeros(1219, dtype=np.int64)
    for s in slots:
        cur_p ^= ((w_cur[:, 5 * k + s] ^ w_cur[:, 5 * k - 5 + s]) >> bit_idx) & 1

    a_idx = np.arange(1219); l_idx = a_idx % 16; H_idx = a_idx // 16
    g = np.zeros(16, dtype=np.int64); h = np.zeros(77, dtype=np.int64)
    for _ in range(15):
        for H in range(77):
            m = H_idx == H
            c0_v = row_wt[m & (cur_p != (g[l_idx] ^ 0))].sum()
            c1_v = row_wt[m & (cur_p != (g[l_idx] ^ 1))].sum()
            h[H] = 1 if c1_v < c0_v else 0
        for l in range(16):
            m = l_idx == l
            c0_v = row_wt[m & (cur_p != (0 ^ h[H_idx]))].sum()
            c1_v = row_wt[m & (cur_p != (1 ^ h[H_idx]))].sum()
            g[l] = 1 if c1_v < c0_v else 0
    flips = cur_p != (g[l_idx] ^ h[H_idx])
    wn = w_cur.copy()
    for a in np.flatnonzero(flips):
        cols, dv = cands[best_m[a]]
        wn[a, cols] = (wn[a, cols] + dv) % 128
    return wn, int(flips.sum()), float(row_wt[flips].sum())


def quick_e2_wfit(wn, W_start, iters=45):
    Un = chem.decode(wn * chem.step, tree)[76:].reshape(9, 127, 76)
    e2_raw = chem.exact(Un, W_start, G)
    Ptn = torch.tensor(chem.pack(Un), device=dev, dtype=torch.float64)
    Wnv = torch.tensor(W_start, device=dev, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([Wnv], lr=1.0, max_iter=iters, history_size=15, line_search_fn="strong_wolfe")
    def cl():
        opt.zero_grad()
        V = torch.einsum("rbc,rbp->rcp", Wnv, Ptn).reshape(-1, 2926)
        R = V.T @ V - Gt
        loss = 0.25 * (R * R).sum()
        loss.backward()
        return loss
    opt.step(cl)
    with torch.no_grad():
        V = torch.einsum("rbc,rbp->rcp", Wnv, Ptn).reshape(-1, 2926)
        e2_fit = float(torch.linalg.norm(V.T @ V - Gt).item())
    return e2_raw, e2_fit, Wnv.detach().cpu().numpy()


print("=== LIGHT-LEAF SINGLE-RELATION PROBES (min-slot ±2^b, wire-safe) ===", flush=True)
tests = [
    ("k=14 b1 m=11111 (no ripple!)", 14, [14], 0b11111, 1),
    ("k=14 b1 m=01110 (no ripple!)", 14, [14], 0b01110, 1),
    ("k=10 b1 m=11111 (bef uncod)",  10, [10], 0b11111, 1),
    ("k=6  b1 m=01111 (bef uncod)",   6, [6],  0b01111, 1),
    ("k=8  b1 m=01111 (ch 8..10)",    8, [8, 9, 10], 0b01111, 1),
    ("k=12 b1 m=01111 (ch 12..14)",  12, [12, 13, 14], 0b01111, 1),
    ("k=13 b1 m=11111 (ch 13..14)",  13, [13, 14], 0b11111, 1),
    ("k=11 b0 m=11111 (ch 11..14)",  11, [11, 12, 13, 14], 0b11111, 0),
    ("k=5  b0 m=11111 (ch 5..6)",     5, [5, 6], 0b11111, 0),
    ("k=7  b0 m=11111 (ch 7..10)",    7, [7, 8, 9, 10], 0b11111, 0),
]
for label, k, chain_ks, mask, bidx in tests:
    wn, nfl, wt_sum = min_cost_parity_plant(w0, k, chain_ks, mask, bidx)
    rks = [len(basis(c0, wordcols(wn[:, 5*kk:5*kk+5] ^ (wn[:, 5*kk-5:5*kk] if kk else 0)))[0]) for kk in range(15)]
    e2_raw, e2_fit, _ = quick_e2_wfit(wn, W0, iters=45)
    m_raw = metrics(chem.decode(wn * chem.step, tree), W0, o0, **ref)
    e1_r = m_raw["error_1"] * 1000
    print(f"{label:30s}: sum_r={sum(rks)} (r_k={rks[k]:2d}) flips={nfl:3d} e1_raw={e1_r:5.2f} e2_raw={e2_raw*1000:5.2f} -> e2_Wfit={e2_fit*1000:5.2f} mHa", flush=True)
