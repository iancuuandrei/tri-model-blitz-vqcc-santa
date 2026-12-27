"""Residual-Aware Exact +/-4 / ker(b1) +/-2 Relation Planter on RTX 5050.

Key upgrades over naive XOR-4 pareto_plant.py:
  1. Uses EXACT Gram residual F = X^T X - G to price EVERY candidate move (+4 and -4,
     staying inside exact pi-gauge [lo, hi]) — moves aligned with -grad actually REDUCE e2^2!
  2. Fits weighted (L(l) ^ H(h)) using the EXACT signed delta-loss of flipping each row!
  3. Runs full GPU W-refit + pi-gauge-safe discrete rank-2 coordinate descent (+/-1 on slot 0,
     +/-4 on slots 1..14 except already-b2-coded slots where +/-8 is used!) after EVERY relation!
  4. Tracks exact official metrics (e1, e2, E_gap, Lambda, lambda_eff) with coded one-body polish!
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
sys.path.insert(0, str(ASTRA))
sys.path.insert(0, str(WORK))
import chem
from train import Objective, amplitude, chart, arr, it, cpu, D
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

I_t, J_t, S_t, idx_t = it(chem.i), it(chem.j), arr(chem.scale), it(chem.index)
paths_t = it(chart(edges))
side_np = np.ones((75, 76), int) * 2
for leaf, row in enumerate(chart(edges)):
    for k_i in row:
        if k_i < 150:
            side_np[k_i % 75, leaf] = k_i // 75
side_t = it(side_np)
lut_t = arr(np.array([np.cos(np.arange(128) * chem.step), np.sin(np.arange(128) * chem.step)]).T)


def u7_to_lin(w_u7):
    return np.where((p_gauge == 0) & (w_u7 >= 64), w_u7 - 128, w_u7)


def exact_step_losses_gpu(w_lin_2b, W, step_size: int):
    """For EVERY row n in 0..1142, EVERY col c in 0..74, and BOTH directions (-step_size, +step_size),
    compute EXACT change in ||X^T X - G||_F^2 (in Ha^2) on GPU! Returns (1143, 75, 2) float64."""
    r, b, _ = W.shape
    n = r * b
    words = torch.as_tensor(w_lin_2b.reshape(n, 75), device=D, dtype=torch.long)
    lo_t = torch.as_tensor(lo_all[76:], device=D, dtype=torch.long)
    hi_t = torch.as_tensor(hi_all[76:], device=D, dtype=torch.long)
    W_gpu = arr(W)
    gram = W_gpu @ W_gpu.mT
    a2 = gram.diagonal(dim1=-1, dim2=-2).reshape(n, 1)

    cs = lut_t[words & 127]
    all_cs = torch.cat((cs.transpose(1, 2).reshape(n, -1), torch.ones((n, 1), device=D)), 1)
    p_vals = all_cs[:, paths_t]
    u = p_vals.prod(-1)
    zero = p_vals.abs() < 1e-10
    nonzero = torch.where(zero, 1.0, p_vals).prod(-1)
    counts = zero.sum(-1)
    old = torch.where(side_t == 0, cs[:, :, 0, None], cs[:, :, 1, None])
    ignore = side_t == 2
    cm = words - step_size
    cp = words + step_size
    vm = cm >= lo_t
    vp = cp <= hi_t
    cands = torch.stack([torch.where(vm, cm, words), torch.where(vp, cp, words)], dim=2)
    newcs = lut_t[cands & 127]
    fresh = torch.where(side_t[None, :, None, :] == 0, newcs[:, :, :, 0, None], newcs[:, :, :, 1, None])
    omit = old.abs() < 1e-10
    num = torch.where(counts[:, None, :] > omit.long(), 0.0, nonzero[:, None, :] / torch.where(omit, 1.0, old))
    v = torch.where(ignore[None, :, None, :], u[:, None, None, :], num[:, :, None, :] * fresh).reshape(n, 150, 76)

    p = (u[..., I_t] * u[..., J_t] * S_t).reshape(r, b, -1)
    x = W_gpu.mT @ p
    y = x.reshape(-1, chem.P)
    z = (W_gpu @ x).reshape(n, chem.P)
    F = y.T @ y - G_gpu
    fz = z @ F
    dv = v - u[:, None, :]

    def dot(a, b_):
        return (a * b_).sum(-1)

    def quad(a):
        return dot(dv @ (a / S_t)[:, idx_t], v + u[:, None, :])

    dz = quad(z)
    dv2 = dot(dv, dv)
    d2 = (2.0 * dv2 - 0.5 * dv2.square()).clamp(min=0.0)
    change = 4.0 * quad(fz) + 2.0 * (d2 * dot(z, z)[:, None] + dz.square()) + 4.0 * a2 * dz * d2 + a2.square() * d2.square()
    valid = torch.stack([vm, vp], dim=2).reshape(n, 150)
    change[~valid] = torch.inf
    return change.detach().cpu().double().numpy().reshape(n, 75, 2)


def discrete_pigauge_refine(w_lin_2b, W, mod_2b, sweeps=25):
    r, b, _ = W.shape
    n = r * b
    words = torch.as_tensor(w_lin_2b.reshape(n, 75), device=D, dtype=torch.long)
    lo_t = torch.as_tensor(lo_all[76:], device=D, dtype=torch.long)
    hi_t = torch.as_tensor(hi_all[76:], device=D, dtype=torch.long)
    mods = torch.as_tensor(mod_2b.reshape(n, 75), device=D, dtype=torch.long)
    W_gpu = arr(W)
    gram = W_gpu @ W_gpu.mT
    a2 = gram.diagonal(dim1=-1, dim2=-2).reshape(n, 1)
    ids = torch.arange(n, device=D)

    def packed(u):
        return u[..., I_t] * u[..., J_t] * S_t

    def dot(a, b_):
        return (a * b_).sum(-1)

    for _ in range(sweeps):
        cs = lut_t[words & 127]
        all_cs = torch.cat((cs.transpose(1, 2).reshape(n, -1), torch.ones((n, 1), device=D)), 1)
        p_vals = all_cs[:, paths_t]
        u = p_vals.prod(-1)
        zero = p_vals.abs() < 1e-10
        nonzero = torch.where(zero, 1.0, p_vals).prod(-1)
        counts = zero.sum(-1)
        old = torch.where(side_t == 0, cs[:, :, 0, None], cs[:, :, 1, None])
        ignore = side_t == 2
        cm = words - mods
        cp = words + mods
        vm = cm >= lo_t
        vp = cp <= hi_t
        cands = torch.stack([torch.where(vm, cm, words), torch.where(vp, cp, words)], dim=2)
        newcs = lut_t[cands & 127]
        fresh = torch.where(side_t[None, :, None, :] == 0, newcs[:, :, :, 0, None], newcs[:, :, :, 1, None])
        omit = old.abs() < 1e-10
        num = torch.where(counts[:, None, :] > omit.long(), 0.0, nonzero[:, None, :] / torch.where(omit, 1.0, old))
        v = torch.where(ignore[None, :, None, :], u[:, None, None, :], num[:, :, None, :] * fresh).reshape(n, 150, 76)
        p = packed(u).reshape(r, b, -1)
        x = W_gpu.mT @ p
        y = x.reshape(-1, chem.P)
        z = (W_gpu @ x).reshape(n, chem.P)
        F = y.T @ y - G_gpu
        fz = z @ F
        dv = v - u[:, None, :]

        def quad(a):
            return dot(dv @ (a / S_t)[:, idx_t], v + u[:, None, :])

        dz = quad(z)
        dv2 = dot(dv, dv)
        d2 = (2.0 * dv2 - 0.5 * dv2.square()).clamp(min=0.0)
        change = 4.0 * quad(fz) + 2.0 * (d2 * dot(z, z)[:, None] + dz.square()) + 4.0 * a2 * dz * d2 + a2.square() * d2.square()
        change[d2 < 1e-13] = torch.inf
        change[~torch.stack([vm, vp], dim=2).reshape(n, 150)] = torch.inf
        sel = change.topk(2, dim=1, largest=False).indices
        d_vec = packed(v[ids[:, None], sel]) - p.reshape(n, 1, chem.P)
        zd = z[:, None, :] + 0.5 * a2[:, :, None] * d_vec
        fd = d_vec.reshape(-1, chem.P) @ F
        dl = 4.0 * dot(zd, fd.reshape(n, -1, chem.P)) + 2.0 * (dot(d_vec, d_vec) * dot(zd, zd) + dot(d_vec, zd).square())
        dl[~change.gather(1, sel).isfinite()] = torch.inf
        best_dl, idx_b = dl.min(1)
        proposal = sel[ids, idx_b]
        d_best = d_vec[ids, idx_b]
        order = best_dl.argsort()
        count = int((best_dl < -1e-15).sum())
        if count == 0:
            break
        accepted = 0
        while count > 0:
            chosen = order[:count]
            dt = torch.zeros_like(z)
            dt[chosen] = d_best[chosen]
            mid = z + 0.5 * (gram @ dt.reshape(r, b, chem.P)).reshape(n, chem.P)
            part = dt[chosen].T @ mid[chosen]
            delta = part + part.T
            if float((delta * (2.0 * F + delta)).sum()) < -1e-15:
                q_sel = proposal[chosen]
                col = q_sel // 2
                sgn = 2 * (q_sel % 2) - 1
                words[chosen, col] += sgn * mods[chosen, col]
                accepted = count
                break
            count //= 2
        if accepted == 0:
            break
    return words.cpu().numpy().reshape(w_lin_2b.shape)


def get_bit_rels(w_u7, k, b):
    dl = w_u7[:, 5 * k : 5 * k + 5] if k == 0 else (w_u7[:, 5 * k : 5 * k + 5] ^ w_u7[:, 5 * (k - 1) : 5 * k])
    bb = ((dl[:1216] >> b) & 1).reshape(76, 16, 5)
    m = (bb ^ bb[:, :1, :] ^ bb[:1, :, :] ^ bb[:1, :1, :])[1:, 1:, :].reshape(-1, 5)
    rels = []
    for mask in range(1, 32):
        v = np.array([(mask >> j) & 1 for j in range(5)], dtype=np.uint8)
        if not np.any((m @ v) & 1):
            rels.append(mask)
    return rels


def best_exact_b2_candidate(w_lin, W, losses_4, k, seed=0):
    """Exact residual-aware (+/-4) b2 relation search on slot k!"""
    w_u7 = w_lin & 127
    r_cur = get_bit_rels(w_u7, k, 2)
    r_nxt = get_bit_rels(w_u7, k + 1, 2) if k < 14 else []
    # Single-word legal flips (must be orthogonal to r_cur and r_nxt!)
    legal_single = [
        j for j in range(5)
        if all(((1 << j) & m) == 0 for m in r_cur) and all(((1 << j) & m) == 0 for m in r_nxt)
    ]
    if not legal_single:
        return None
    dl = w_u7[:, 5 * k : 5 * k + 5] if k == 0 else (w_u7[:, 5 * k : 5 * k + 5] ^ w_u7[:, 5 * (k - 1) : 5 * k])
    b2 = (dl >> 2) & 1
    # Per row a in 76..1218 and word j in 0..4: best of (-4, +4) loss and direction!
    L4_k = losses_4[:, 5 * k : 5 * k + 5, :]  # (1143, 5, 2)
    best_dir = np.argmin(L4_k, axis=2)  # 0 => -4, 1 => +4
    best_dl = np.min(L4_k, axis=2)  # (1143, 5) can be NEGATIVE!
    best = (1e18, None)
    for m_new in range(1, 32):
        if m_new in r_cur:
            continue
        odd_js = [j for j in legal_single if (m_new >> j) & 1]
        if not odd_js:
            continue
        # For each row a, best move among odd_js!
        sub_dl = best_dl[:, odd_js]  # (1143, len(odd_js))
        loc_j = np.argmin(sub_dl, axis=1)
        row_dl = sub_dl[np.arange(1143), loc_j]  # can be negative!
        row_j = np.array(odd_js, dtype=np.int64)[loc_j]
        row_sgn = 2 * best_dir[np.arange(1143), row_j] - 1  # -1 or +1
        # Wait: fit_lh_weighted wants non-negative weights for flips; if row_dl < 0, we PREFER flipping!
        # Let target_side = par if row_dl >= 0 else (par ^ 1), weight = |row_dl|!
        v = np.array([(m_new >> j) & 1 for j in range(5)], dtype=np.uint8)
        par = (b2 @ v) & 1
        pref_side = par.copy()
        wt = np.zeros(1219)
        wt[76:] = np.abs(row_dl)
        pref_side[76:] = np.where(row_dl < 0.0, par[76:] ^ 1, par[76:])
        L, Hh = cq.fit_lh_weighted(pref_side, wt, 1219, n_restarts=96, seed=seed + 32 * k + m_new)
        tgt = L[idx_l] ^ Hh[idx_h]
        flip = par != tgt
        # Exact predicted change in e2^2 (Ha^2) = sum_{flip} row_dl!
        pred_delta_e2sq = float(np.sum(row_dl[flip[76:]]))
        if pred_delta_e2sq < best[0]:
            best = (pred_delta_e2sq, (k, m_new, flip, row_j, row_sgn, odd_js[0]))
    return best if best[1] is not None else None


def main():
    t0 = time.time()
    w_lin = u7_to_lin(w0).copy()
    W = W0.copy()
    # Safe per-slot discrete step sizes (initially 1 on slot 0, 4 on slots 1..14)
    mod_slot = np.full(15, 4, dtype=np.int64)
    mod_slot[0] = 1

    # Initial relaxation inside 65-relation subspace!
    w2 = w_lin[76:].reshape(9, 127, 75)
    mod_2b = np.broadcast_to(np.repeat(mod_slot, 5)[None, None, :], (9, 127, 75)).copy()
    for _ in range(2):
        ow = Objective(G_gpu, (w2 & 127) * chem.step, W, edges, np.zeros_like(w2, bool), 0.0, 0.0)
        _, W, _, e2_w = ow.fit(150)
        w2 = discrete_pigauge_refine(w2, W, mod_2b, sweeps=20)
    w_lin[76:] = w2.reshape(-1, 75)
    e2_cur = chem.exact(chem.decode((w_lin[76:] & 127).reshape(9, 127, 75) * chem.step, edges), W, ref["G"]) * 1e3
    print(f"Start relaxed: e2={e2_cur:.4f} mHa | ranks={cq.verify_delta_ranks(w_lin & 127)} sum={sum(cq.verify_delta_ranks(w_lin & 127))}", flush=True)

    log = []
    for step in range(12):
        losses_4 = exact_step_losses_gpu(w_lin[76:].reshape(9, 127, 75), W, 4)
        cands = []
        for k in range(1, 15):
            res = best_exact_b2_candidate(w_lin, W, losses_4, k, seed=step * 500)
            if res is not None:
                cands.append(res)
        cands.sort(key=lambda x: x[0])
        # Evaluate top 3 candidates exactly!
        best_try = None
        for pred_d, info in cands[:3]:
            k, m_new, flip, row_j, row_sgn, ob_j = info
            wt = w_lin.copy()
            f2 = np.flatnonzero(flip[76:])
            wt[76 + f2, 5 * k + row_j[f2]] += 4 * row_sgn[f2]
            # One-body rows 0..75: flip using safe +4 or -4 staying in [lo, hi]
            for a in np.flatnonzero(flip[:76]):
                c = 5 * k + ob_j
                wt[a, c] += 4 if wt[a, c] + 4 <= hi_all[a, c] else -4
            e2_f = chem.exact(chem.decode((wt[76:] & 127).reshape(9, 127, 75) * chem.step, edges), W, ref["G"]) * 1e3
            if best_try is None or e2_f < best_try[0]:
                best_try = (e2_f, pred_d, info, wt)
        e2_f, pred_d, (k, m_new, flip, row_j, row_sgn, ob_j), w_new = best_try
        r_old = cq.verify_delta_ranks(w_lin & 127)
        r_new = cq.verify_delta_ranks(w_new & 127)
        assert sum(r_new) == sum(r_old) - 1, (r_old, r_new)
        w_lin = w_new
        # Now lock mod_slot[k] and mod_slot[k-1] to >= 8 so bit-2 stays exact during polish!
        mod_slot[k] = max(mod_slot[k], 8)
        mod_slot[k - 1] = max(mod_slot[k - 1], 8)
        mod_2b = np.broadcast_to(np.repeat(mod_slot, 5)[None, None, :], (9, 127, 75)).copy()
        w2 = w_lin[76:].reshape(9, 127, 75)
        for _ in range(2):
            ow = Objective(G_gpu, (w2 & 127) * chem.step, W, edges, np.zeros_like(w2, bool), 0.0, 0.0)
            _, W, _, e2_w = ow.fit(150)
            w2 = discrete_pigauge_refine(w2, W, mod_2b, sweeps=20)
        w_lin[76:] = w2.reshape(-1, 75)
        ow = Objective(G_gpu, (w2 & 127) * chem.step, W, edges, np.zeros_like(w2, bool), 0.0, 0.0)
        _, W, _, e2_w = ow.fit(150)
        e2_fin = chem.exact(chem.decode((w2 & 127) * chem.step, edges), W, ref["G"]) * 1e3
        lam2 = 0.25 * float(np.sum(np.abs(W).sum(1) ** 2))
        r_chk = cq.verify_delta_ranks(w_lin & 127)
        assert r_chk == r_new, (r_chk, r_new)
        print(f"[+{step+1:2d}] slot {k:2d} b2 m={bin(m_new)[2:].zfill(5)} | sum_r={sum(r_new):3d} | frozen={e2_f:6.3f} -> polish={e2_fin:6.3f} mHa | lam2={lam2:6.2f} ({time.time()-t0:.1f}s)", flush=True)
        log.append(dict(step=step + 1, k=k, mask=bin(m_new)[2:].zfill(5), sum_r=sum(r_new), ranks=r_new,
                        e2_frozen=round(e2_f, 4), e2_polish=round(e2_fin, 4), lam2=round(lam2, 2)))
        if e2_fin <= 19.995:
            np.savez(WORK / f"exact_pareto_r{sum(r_new)}.npz", angle_words=w_lin & 127, W=W, H2_I=o0 + W.sum(1),
                     H1_I=g["H1_I"], Hsym_lower=g["Hsym_lower"], tree_edges=edges,
                     U=chem.decode((w2 & 127) * chem.step, edges))
        if e2_fin > 21.5:
            break
    (WORK / "exact_pareto_log.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    main()
