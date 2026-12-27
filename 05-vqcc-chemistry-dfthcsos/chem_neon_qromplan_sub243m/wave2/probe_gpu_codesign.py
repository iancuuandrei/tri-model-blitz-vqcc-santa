# SPDX-License-Identifier: Apache-2.0
"""Fast RTX 5050 diagnostic: (1) W-only Lambda/e2 frontier, (2) continuous (9,127,45) floor,
(3) relation-preserving discrete slack on guarded.npz, (4) continuous-repair chain merge."""
import sys, time
from pathlib import Path
import numpy as np

ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
sys.path.insert(0, str(ASTRA))

import torch as T
from chem import N, P, scale, i, j, step, pack, exact, problem, decode, encode, factors
from train import Objective, arr, cpu, it, D
from finish import metrics, optimize_one, signed
from rotate import jacobi

print("Device:", D, T.cuda.get_device_name(0) if D == "cuda" else "cpu", flush=True)
ref = problem()
G_np = ref["G"]
G = arr(G_np)

z = dict(np.load(ASTRA / "guarded.npz"))
e = z["tree_edges"]
w0 = z["W"].copy()
o0 = z["H2_I"] - w0.sum(1)
aw0 = z["angle_words"].copy()
t0 = (aw0[N:].reshape(9, 127, 75) * step).astype(np.float64)
v0 = decode(aw0 * step, e)
m0 = metrics(v0, w0, o0, **ref)
print(f"BASELINE guarded.npz: e1={m0['error_1']*1000:.4f} e2={m0['error_2']*1000:.4f} "
      f"Lambda={m0['Lambda']:.4f} E_gap={m0['E_gap']:.6f} lambda_eff={m0['lambda_eff']:.6f}", flush=True)

# --- PROBE A: W-only regularization sweep at FIXED guarded.npz U ---
print("\n=== PROBE A: Fixed-U W-only reg sweep ===", flush=True)
free_none = np.zeros_like(t0, dtype=bool)
for reg in [0.0, 1e-7, 5e-7, 2e-6, 5e-6, 1e-5, 2e-5]:
    obj = Objective(G, t0, w0, e, free_none, 0.0, reg)
    _, wn, iters, _ = obj.fit(200)
    # Apply Jacobi rotation to minimize Lambda (keeping Gram & h1 invariant!)
    # First check raw e2 and W_L1sq
    e2_val = exact(decode(t0, e), wn, G_np)
    # Refit o quickly? Use o0 scaled or optimize_one only if e2 < 0.0205
    w_l1 = 0.25 * (np.abs(wn).sum(1) ** 2).sum()
    print(f"  reg={reg:7.1e}: iters={iters:3d} e2={e2_val*1000:7.4f} mHa  W_L1sq/4={w_l1:7.3f} (base {0.25*(np.abs(w0).sum(1)**2).sum():.3f})", flush=True)
    if reg in (0.0, 2e-6, 5e-6) and e2_val < 0.0202:
        # Check Jacobi rotation on (wn, o_init)
        x_cat = np.concatenate((wn, (o0 + wn.sum(1))[:, None, :]), axis=1)
        y_rot = jacobi(x_cat, nround=6)
        w_rot = y_rot[:, :-1]
        o_rot = y_rot[:, -1] - w_rot.sum(1)
        mr = metrics(v0, w_rot, o_rot, **ref)
        print(f"     +jacobi (fixed o0): e1={mr['error_1']*1000:.4f} e2={mr['error_2']*1000:.4f} "
              f"Lambda={mr['Lambda']:.4f} gap={mr['E_gap']:.6f} leff={mr['lambda_eff']:.6f}", flush=True)

# --- PROBE B: Continuous (9, 127, 45) floor & Lambda frontier from guarded.npz ---
print("\n=== PROBE B: Continuous (9,127,45) floor from guarded.npz ===", flush=True)
free_all = np.ones_like(t0, dtype=bool)
for reg in [0.0, 2e-6, 1e-5, 5e-5]:
    t_c, w_c = t0.copy(), w0.copy()
    t_start = time.time()
    for cyc in range(3):
        obj = Objective(G, t_c, w_c, e, free_all, 0.0, reg)
        t_c, w_c, iters, f = obj.fit(150)
    e2_val = exact(decode(t_c, e), w_c, G_np)
    w_l1 = 0.25 * (np.abs(w_c).sum(1) ** 2).sum()
    # Also check nearest integer rounding without QAT
    t_q = np.rint(t_c / step) * step
    e2_q = exact(decode(t_q, e), w_c, G_np)
    print(f"  reg={reg:7.1e} ({time.time()-t_start:.1f}s): cont e2={e2_val*1000:7.4f} mHa  "
          f"raw_round e2={e2_q*1000:7.4f} mHa  W_L1sq/4={w_l1:7.3f}", flush=True)
    if reg == 0.0:
        t_cont_best, w_cont_best = t_c.copy(), w_c.copy()
    if reg == 1e-5:
        t_reg_best, w_reg_best = t_c.copy(), w_c.copy()

# --- PROBE C: Relation-preserving ±4 / ±1 (on k=0) discrete descent on guarded.npz ---
print("\n=== PROBE C: Relation-preserving discrete slack on guarded.npz ===", flush=True)
# Check how many bits we can move while keeping ALL 65 relations of guarded.npz:
# 1. k=0: completely uncoded, wait: delta[1] = w[1] ^ w[0] is also uncoded (r=30)!
#    So changing k=0 by ±1 affects ONLY delta[0] and delta[1], BOTH uncoded!
# 2. ALL k=0..14: changing ANY angle by ±4 leaves bit-0 AND bit-1 UNCHANGED!
#    Wait: ±4 changes bit-2..6, which has ZERO linear relations in guarded.npz!
#    Wait: let's check step sizes ±1 on k=0, ±2 on k=1,5,7,11 (wait: changing bit-1 on k=1
#    changes delta[2]'s bit-1! So only ±4 on k=1,5,7,11 unless coordinated with children!).
#    Actually: changing ALL nodes in a bit-0 chain by ±1 simultaneously leaves delta[child] bit-0=0
#    AND Wait: ±1 can carry into bit-1! Whereas ±4 NEVER touches bit-0 or bit-1!
from rank2 import Grid
grid = Grid(e, G)
# Quick test: custom step sizes (+4, -4) on all 75 angles + (+1, -1) on k=0!
words = it(aw0[N:].reshape(-1, 75) % 128)
W_cur = w0.copy()

def step_variants(words_t, deltas):
    # deltas: list of integer step offsets, e.g. [-4, 4]
    n = words_t.shape[0]
    cs = grid.lut[words_t]
    all_cs = T.cat((cs.transpose(1, 2).reshape(n, -1), T.ones((n, 1), device=D)), 1)
    paths = all_cs[:, grid.paths]
    u = paths.prod(-1)
    zero = paths.abs() < 1e-10
    nonzero = T.where(zero, 1., paths).prod(-1)
    counts = zero.sum(-1)
    old = T.where(grid.side == 0, cs[:, :, 0, None], cs[:, :, 1, None])
    ignore = grid.side == 2
    d_t = it(deltas)
    newcs = grid.lut[(words_t[:, :, None] + d_t) % 128]
    fresh = T.where(grid.side[None, :, None, :] == 0, newcs[:, :, :, 0, None], newcs[:, :, :, 1, None])
    omit = old.abs() < 1e-10
    num = nonzero[:, None, :] / T.where(omit, 1., old)
    num = T.where(counts[:, None, :] > omit.long(), 0., num)
    v = T.where(ignore[None, :, None, :], u[:, None, None, :], num[:, :, None, :] * fresh)
    return u, v.reshape(n, -1, N)

def rel_preserving_update(words_np, w_np, allowed_mask, deltas, sweeps=15):
    r, b, c = w_np.shape
    n = r * b
    wt = it(words_np.reshape(n, 75) % 128)
    W_t = arr(w_np)
    gram = W_t @ W_t.mT
    a2 = gram.diagonal(dim1=-1, dim2=-2).reshape(n, 1)
    ids = T.arange(n, device=D)
    nd = len(deltas)
    d_t = it(deltas)
    allow_t = T.as_tensor(allowed_mask, device=D).repeat_interleave(nd)
    def dot(a, b): return (a * b).sum(-1)
    total_acc = 0
    for sw in range(sweeps):
        u, v = step_variants(wt, deltas)
        p = grid.packed(u).reshape(r, b, -1)
        x = W_t.mT @ p; y = x.reshape(-1, P)
        z_t = (W_t @ x).reshape(n, P)
        F = y.T @ y - G
        fz = z_t @ F
        dv = v - u[:, None, :]
        def quadratic(a):
            m = (a / grid.S)[:, grid.index]
            return dot(dv @ m, v + u[:, None, :])
        dz = quadratic(z_t)
        dv2 = dot(dv, dv)
        d2 = (2 * dv2 - 0.5 * dv2.square()).clamp(min=0.)
        change = 4 * quadratic(fz) + 2 * (d2 * dot(z_t, z_t)[:, None] + dz.square()) + 4 * a2 * dz * d2 + a2.square() * d2.square()
        change[d2 < 1e-13] = T.inf
        change[:, ~allow_t] = T.inf
        sel = change.topk(2, dim=1, largest=False).indices
        d = grid.packed(v[ids[:, None], sel]) - p.reshape(n, 1, P)
        zd = z_t[:, None, :] + 0.5 * a2[:, :, None] * d
        fd = d.reshape(-1, P) @ F
        dl = 4 * dot(zd, fd.reshape(n, -1, P)) + 2 * (dot(d, d) * dot(zd, zd) + dot(d, zd).square())
        dl[~change.gather(1, sel).isfinite()] = T.inf
        best, idx = dl.min(1)
        proposal = sel[ids, idx]
        d = d[ids, idx]
        order = best.argsort()
        count = int((best < -1e-15).sum())
        if count == 0: break
        accepted = 0
        while count > 0:
            chosen = order[:count]
            dt = T.zeros_like(z_t)
            dt[chosen] = d[chosen]
            mid = z_t + 0.5 * (gram @ dt.reshape(r, b, P)).reshape(n, P)
            part = dt[chosen].T @ mid[chosen]
            delta_m = part + part.T
            df = float((delta_m * (2 * F + delta_m)).sum())
            if df < -1e-15:
                q = proposal[chosen]
                wt[chosen, q // nd] = (wt[chosen, q // nd] + d_t[q % nd]) % 128
                accepted = count
                total_acc += count
                break
            count //= 2
        if accepted == 0: break
    return wt.cpu().numpy().reshape(words_np.shape), total_acc

w_p = w0.copy()
int_p = aw0[N:].reshape(9, 127, 75).copy()
allow_k0 = np.zeros(75, bool); allow_k0[:5] = True
allow_all = np.ones(75, bool)
for cyc in range(4):
    int_p, acc1 = rel_preserving_update(int_p, w_p, allow_k0, [-1, 1], sweeps=15)
    int_p, acc4 = rel_preserving_update(int_p, w_p, allow_all, [-4, 4], sweeps=10)
    th = int_p * step
    obj = Objective(G, th, w_p, e, free_none, 0.0, 0.0)
    _, w_p, _, _ = obj.fit(140)
    e2_p = exact(decode(th, e), w_p, G_np)
    print(f"  cyc {cyc}: k0_±1={acc1} all_±4={acc4} e2={e2_p*1000:.4f} mHa  W_L1sq/4={0.25*(np.abs(w_p).sum(1)**2).sum():.3f}", flush=True)

# --- PROBE D: Quick continuous-repair test of locking bit-0 of k=11..14 to k=7 (and k=7..14 to k=5) ---
print("\n=== PROBE D: QAT from continuous warm-start with EXTRA relations ===", flush=True)
# Test 1: lock k=11..14 to have SAME bit-0 as k=7 (keeps all existing bit-0 rels + adds 5 on k=11!)
# Even simpler: what is e2 if we take t_cont_best, snap bit-0 of ALL k=1..14 to match a single chain (or 2 chains),
# then run 2 stages of QAT?!
def test_chain_qat(name, t_init, w_init, chain_groups, b1_zero_batches=()):
    # chain_groups: list of lists of batch indices sharing the SAME bit-0!
    # b1_zero_batches: batches where delta[k] has ALL 5 bit-1 == 0 too!
    t_cur = t_init.copy(); w_cur = w_init.copy()
    # Step 1: determine optimal integer bit-0 for each chain group from continuous t_cur
    # For each chain group g, for each (r,b,slot): choose parity p in {0,1} minimizing sum_{k in g} dist(t/step, 2Z+p)^2
    aw_int = np.rint(t_cur / step).astype(int)
    # Build parity targets (9, 127, 75) and step_mult (9, 127, 75) in {1, 2, 4}
    step_mult = np.ones((9, 127, 75), int)
    rem_target = np.zeros((9, 127, 75), int)
    for grp in chain_groups:
        if len(grp) <= 1:
            continue
        # choose parity p in {0,1} for each (r,b,slot)
        t_grp = np.stack([t_cur[:, :, 5*k:5*k+5] / step for k in grp], axis=0) # (G, 9, 127, 5)
        d0 = np.sum((t_grp - 2 * np.rint(t_grp / 2.0)) ** 2, axis=0)
        d1 = np.sum((t_grp - (2 * np.rint((t_grp - 1.0) / 2.0) + 1.0)) ** 2, axis=0)
        p_best = (d1 < d0).astype(int)
        for k in grp:
            step_mult[:, :, 5*k:5*k+5] = 2
            rem_target[:, :, 5*k:5*k+5] = p_best
    for k in b1_zero_batches:
        # match mod 4 of batch k-1
        prev_r4 = np.rint(t_cur[:, :, 5*(k-1):5*(k-1)+5] / step).astype(int) % 4
        # ensure consistent with bit-0
        if step_mult[0, 0, 5*k] == 2:
            prev_r4 = (prev_r4 & 2) | rem_target[:, :, 5*k:5*k+5]
        step_mult[:, :, 5*k:5*k+5] = 4
        rem_target[:, :, 5*k:5*k+5] = prev_r4

    # Snap constrained batches to their lattice, freeze them progressively or run QAT!
    # Quick 2-pass QAT: pass 1 freezes constrained batches to nearest valid lattice point, optimizes free + W;
    # wait: even better, snap ALL to valid lattice, check e2!
    def snap_valid(t_in):
        x = t_in / step
        m = step_mult
        r = rem_target
        q = m * np.rint((x - r) / m) + r
        return q * step

    # Progressive lock: lock constrained batches first (leaving unconstrained free), then lock all!
    free_m = np.ones_like(t_cur, dtype=bool)
    # Lock in 3 waves: first k in high-index batches, optimize rest continuously!
    t_snapped = snap_valid(t_cur)
    # Lock constrained first
    constrained = step_mult > 1
    t_cur = np.where(constrained, t_snapped, t_cur)
    free_m = ~constrained
    if free_m.any():
        obj = Objective(G, t_cur, w_cur, e, free_m, 0.0, 0.0)
        t_cur, w_cur, _, _ = obj.fit(120)
    # Now snap remaining free batches and fit W
    t_cur = snap_valid(t_cur)
    obj = Objective(G, t_cur, w_cur, e, free_none, 0.0, 0.0)
    _, w_cur, _, _ = obj.fit(150)
    e2_val = exact(decode(t_cur, e), w_cur, G_np)
    # Count exact relations in delta!
    aw_new = np.rint(t_cur / step).astype(int) % 128
    # quick count of bit-0 zeros in delta[k]
    dlt = aw_new.reshape(-1, 15, 5).copy()
    dlt[:, 1:, :] ^= dlt[:, :-1, :]
    z_b0 = [int(np.sum((dlt[:, k, :] & 1).sum(0) == 0)) for k in range(15)]
    z_b1 = [int(np.sum(((dlt[:, k, :] >> 1) & 1).sum(0) == 0)) for k in range(15)]
    print(f"  {name:30s}: e2={e2_val*1000:7.4f} mHa  W_L1sq/4={0.25*(np.abs(w_cur).sum(1)**2).sum():.2f}  "
          f"zero_b0={sum(z_b0)} zero_b1={sum(z_b1)}", flush=True)

# Existing chains in guarded.npz: [0], [1,2,3,4], [5,6], [7,8,9,10], [11,12,13,14] (50 b0 zeros)
test_chain_qat("baseline_5chains (50 b0)", t_cont_best, w_cont_best,
               [[0], [1,2,3,4], [5,6], [7,8,9,10], [11,12,13,14]])
test_chain_qat("merge_11->7 (55 b0, -28CCX)", t_cont_best, w_cont_best,
               [[0], [1,2,3,4], [5,6], [7,8,9,10,11,12,13,14]])
test_chain_qat("merge_7+11->5 (60 b0, -56CCX)", t_cont_best, w_cont_best,
               [[0], [1,2,3,4], [5,6,7,8,9,10,11,12,13,14]])
test_chain_qat("merge_5..14->1 (65 b0, -84CCX)", t_cont_best, w_cont_best,
               [[0], [1,2,3,4,5,6,7,8,9,10,11,12,13,14]])
test_chain_qat("1chain_all (70 b0, -112CCX)", t_cont_best, w_cont_best,
               [list(range(15))])
test_chain_qat("merge_5..14->1 + b1 on 12,13,14", t_cont_best, w_cont_best,
               [[0], [1,2,3,4,5,6,7,8,9,10,11,12,13,14]], b1_zero_batches=(12,13,14))
