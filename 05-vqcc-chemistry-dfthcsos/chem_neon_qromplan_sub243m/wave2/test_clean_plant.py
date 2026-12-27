import sys, os, time, numpy as np, torch
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\src")
os.chdir(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\src")
import chem
from finish import metrics
from synth import Cache, wordcols, basis, add, bits

ref = chem.problem(); G = ref["G"]
d = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50\guarded.npz")
w0 = d["angle_words"].astype(np.int64); tree = d["tree_edges"].astype(np.int64)
W0 = d["W"].astype(np.float64); H2_I0 = d["H2_I"].astype(np.float64)
o0 = H2_I0 - W0.sum(1)
dev = torch.device("cuda")
Gt = torch.tensor(G, device=dev, dtype=torch.float64)
c0 = Cache()
w_norm2 = np.sum(W0**2, axis=2).reshape(-1)


def get_existing_b1_masks(w_cur, k):
    """Return list of 5-bit slot masks of existing bit-1 relations on loader k."""
    dk = w_cur[:, 5*k:5*k+5] ^ (w_cur[:, 5*k-5:5*k] if k else 0)
    t = wordcols(dk)
    S = c0.S.copy()
    # Add bit-0 columns first? No, check bit-1 columns directly mod S!
    cols = [(s, t[7*s + 1]) for s in range(5)]
    masks = []
    for s, cv in cols:
        res = add(S, cv, 1 << (130 + s))
        if res is not None:
            masks.append(res >> 130)
    return masks


def plant_b1_preserving(w_cur, k, new_rel_mask):
    """Plant a NEW bit-1 relation `new_rel_mask` on zero-ripple loader k (k in {14, 10, 6, 4}),
    strictly preserving ALL existing bit-0, bit-1 relations and wires on k (and ALL other loaders!).
    Uses exact min-cost flip mask f in ker(existing_b1) with <f, new_rel_mask> == 1,
    trying ALL combinations of (+2, -2) on the flipped slots!"""
    existing = get_existing_b1_masks(w_cur, k)
    # Find all 5-bit flip masks f preserving existing b1 masks AND flipping new_rel_mask!
    valid_f = []
    for f in range(1, 32):
        if any(((f & r).bit_count() & 1) for r in existing):
            continue
        if not ((f & new_rel_mask).bit_count() & 1):
            continue
        valid_f.append(f)
    assert valid_f, f"new_rel_mask {bin(new_rel_mask)} already spanned by {[bin(x) for x in existing]}"

    u_base = chem.decode(w_cur * chem.step, tree)
    # Build all (f, signs) candidate moves! (For weight-2 f: 4 sign combos; weight-3: 8 combos; keep weight <= 3!)
    cands = []
    costs = []
    for f in valid_f:
        slots = [s for s in range(5) if (f >> s) & 1]
        if len(slots) > 3:
            continue
        for smask in range(1 << len(slots)):
            dvs = [2 if ((smask >> i) & 1) else -2 for i in range(len(slots))]
            cols = [5 * k + s for s in slots]
            wf = w_cur.copy()
            bad = np.zeros(1219, dtype=bool)
            for col, dv in zip(cols, dvs):
                nv = (wf[:, col] + dv) % 128
                ow = ((wf[:, col] >> 5) ^ (wf[:, col] >> 6)) & 1
                nw = ((nv >> 5) ^ (nv >> 6)) & 1
                bad |= (ow != nw)
                wf[:, col] = nv
            uf = chem.decode(wf * chem.step, tree)
            du2 = np.sum((uf - u_base) ** 2, axis=1)
            c_row = np.zeros(1219, dtype=np.float64)
            c_row[:76] = du2[:76] * 1.0
            c_row[76:] = du2[76:] * w_norm2 * 5.0
            c_row[bad] = 1e9
            cands.append((cols, dvs))
            costs.append(c_row)

    costs = np.stack(costs, axis=1)
    best_m = np.argmin(costs, axis=1)
    row_wt = costs[np.arange(1219), best_m]

    cur_p = np.zeros(1219, dtype=np.int64)
    for s in range(5):
        if (new_rel_mask >> s) & 1:
            cur_p ^= ((w_cur[:, 5 * k + s] ^ w_cur[:, 5 * k - 5 + s]) >> 1) & 1

    a_idx = np.arange(1219); l_idx = a_idx % 16; H_idx = a_idx // 16
    g = np.zeros(16, dtype=np.int64); h = np.zeros(77, dtype=np.int64)
    for _ in range(15):
        for H in range(77):
            m = H_idx == H
            h[H] = 1 if row_wt[m & (cur_p != (g[l_idx] ^ 1))].sum() < row_wt[m & (cur_p != (g[l_idx] ^ 0))].sum() else 0
        for l in range(16):
            m = l_idx == l
            g[l] = 1 if row_wt[m & (cur_p != (1 ^ h[H_idx]))].sum() < row_wt[m & (cur_p != (0 ^ h[H_idx]))].sum() else 0
    flips = cur_p != (g[l_idx] ^ h[H_idx])
    wn = w_cur.copy()
    for a in np.flatnonzero(flips):
        cols, dvs = cands[best_m[a]]
        for col, dv in zip(cols, dvs):
            wn[a, col] = (wn[a, col] + dv) % 128
    return wn, int(flips.sum()), float(row_wt[flips].sum())


def quick_e2_wfit(wn, W_start, iters=55):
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


# Test ALL non-redundant new bit-1 masks on k=14, 10, 6, 4!
for k in [14, 10, 6, 4]:
    ex = get_existing_b1_masks(w0, k)
    # Enumerate candidate new_rel_mask not in span(ex)
    best_row = None
    for m in range(1, 32):
        # check if m in span(ex)
        S_ex = {}
        for x in ex: add(S_ex, x, 1)
        if add(S_ex, m, 1) is not None:
            continue
        wn, nfl, ws = plant_b1_preserving(w0, k, m)
        if best_row is None or ws < best_row[0]:
            best_row = (ws, m, wn, nfl)
    ws, m, wn, nfl = best_row
    rks = [len(basis(c0, wordcols(wn[:, 5*kk:5*kk+5] ^ (wn[:, 5*kk-5:5*kk] if kk else 0)))[0]) for kk in range(15)]
    e2_raw, e2_fit, _ = quick_e2_wfit(wn, W0, iters=55)
    m_raw = metrics(chem.decode(wn * chem.step, tree), W0, o0, **ref)
    print(f"k={k:2d} best_m={m:05b}: sum_r={sum(rks)} (r_k={rks[k]:2d}) flips={nfl:3d} e1_raw={m_raw['error_1']*1000:5.2f} e2_raw={e2_raw*1000:5.2f} -> e2_Wfit={e2_fit*1000:5.2f} mHa", flush=True)
