# SPDX-License-Identifier: Apache-2.0
"""Progressive batch-by-batch minimum-energy coset QAT co-design on RTX 5050!
Starts from guarded.npz, relaxes continuously at controlled reg (preserving Lambda ~ 282),
then locks batches 1..14 sequentially (minimum Hessian-weighted coset per row) while
keeping k=0 and remaining batches continuous to compensate, locks k=0 last, and
applies relation-preserving discrete rank-2 polish + W refit + full metrics check!"""
import sys, time, json
from pathlib import Path
import numpy as np

ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
WAVE2 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\wave2")
sys.path.insert(0, str(ASTRA))

import torch as T
from chem import N, P, scale, i, j, step, pack, exact, problem, decode, factors
from train import Objective, arr, cpu, it, D, amplitude
from finish import metrics, optimize_one, signed
from rank2 import Grid
from rotate import jacobi

def cont_signed(u, edges):
    """Exact continuous Givens chart strictly in (-pi/2, pi/2] (all angles in (-32, 32] steps!)."""
    u = u.copy()
    t = np.empty((*u.shape[:-1], N - 1))
    for k in reversed(range(N - 1)):
        a, b = edges[k]
        x, y = u[..., a].copy(), u[..., b].copy()
        th = np.arctan2(y, x)
        flip = (th > np.pi / 2) | (th <= -np.pi / 2)
        th = np.where(th > np.pi / 2, th - np.pi, np.where(th <= -np.pi / 2, th + np.pi, th))
        t[..., k] = th
        u[..., a] = np.hypot(x, y) * np.where(flip, -1.0, 1.0)
    return t

ref = problem()
G_np = ref["G"]
G = arr(G_np)
z0 = dict(np.load(ASTRA / "guarded.npz"))
e = z0["tree_edges"]
grid = Grid(e, G)
w0 = z0["W"].copy()
aw0 = z0["angle_words"].copy()
u0 = decode(aw0[N:].reshape(9, 127, 75) * step, e)
aw0_zero = signed(u0, e, gauges=None)
signed_aw0 = np.where(aw0_zero >= 64, aw0_zero - 128, aw0_zero)
print(f"zero-wire re-gauged guarded.npz range: min={signed_aw0.min()} max={signed_aw0.max()} "
      f"bit5==bit6 violations={int(np.sum(((aw0_zero>>5)&1) != ((aw0_zero>>6)&1)))}", flush=True)

t0_signed = (signed_aw0 * step).astype(np.float64)
print(f"Check zero-wire signed decode e2: {exact(decode(t0_signed, e), w0, G_np)*1000:.6f} mHa", flush=True)

# Linear [5, 5-m] bit-1 codes (codewords as (K, 5) arrays of {0,1})
def make_code(m):
    all5 = np.array([[(x >> s) & 1 for s in range(5)] for x in range(32)], dtype=int)
    if m == 0:
        return all5
    elif m == 1:
        # sum = 0
        mask = (all5.sum(1) % 2) == 0
    elif m == 2:
        # 0+1+2+3=0, 0+2+4=0
        mask = (((all5[:,0]^all5[:,1]^all5[:,2]^all5[:,3]) == 0) &
                ((all5[:,0]^all5[:,2]^all5[:,4]) == 0))
    elif m == 3:
        # 0+1=0, 2+3=0, 0+2+4=0
        mask = (((all5[:,0]^all5[:,1]) == 0) &
                ((all5[:,2]^all5[:,3]) == 0) &
                ((all5[:,0]^all5[:,2]^all5[:,4]) == 0))
    elif m == 4:
        # repetition code
        mask = (all5.sum(1) == 0) | (all5.sum(1) == 5)
    elif m == 5:
        mask = all5.sum(1) == 0
    else:
        raise ValueError(m)
    return all5[mask]

CODES = {m: make_code(m) for m in range(6)}

def gf2_rank_cols(delta_k):
    """Exact rank over GF(2) of the 35 bit columns of delta_k (M x 5) modulo const (1143 rows)."""
    # Actually count active bit columns: bits 0..5 (since bit6==bit5) -> 30 columns
    # Check linear relations among the 30 columns (pure column rank over GF(2))
    rows = []
    for s in range(5):
        for b in range(6):
            rows.append(((delta_k[:, s] >> b) & 1).astype(np.uint8))
    M = np.array(rows, dtype=np.uint8) # (30, nrows)
    # Gaussian elimination over GF(2)
    rk = 0
    nr, nc = M.shape
    M = M.copy()
    for c in range(nc):
        piv = -1
        for r in range(rk, nr):
            if M[r, c]:
                piv = r; break
        if piv < 0: continue
        if piv != rk:
            M[[rk, piv]] = M[[piv, rk]]
        for r in range(rk + 1, nr):
            if M[r, c]:
                M[r] ^= M[rk]
        rk += 1
        if rk == nr: break
    return rk

def snap_signed_mod(x, r_mod, m):
    """Nearest integer q in [-32, 31] with q % m == r_mod (Python % is always in [0, m-1])."""
    q = m * np.rint((x - r_mod) / m) + r_mod
    # Clamp strictly into [-32, 31] while preserving mod m!
    # Lowest valid >= -32: -32 + ((r_mod - (-32)) % m) = -32 + r_mod (since 32 % m == 0 for m in {1,2,4})
    lo = -32 + r_mod
    hi = 31 - ((31 - r_mod) % m)
    return np.clip(q, lo, hi)

def step_variants(words_t, deltas):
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

def rel_polish_signed(signed_int, w_np, allowed_mask, deltas, sweeps=12):
    """Rank-2 discrete descent keeping ALL angles inside [-32, 31] (bit5==bit6!)."""
    r, b, c = w_np.shape
    n = r * b
    s_cur = it(signed_int.reshape(n, 75)) # in [-32, 31]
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
        u, v = step_variants(s_cur % 128, deltas)
        # Disallow moves leaving [-32, 31]
        cand_s = (s_cur[:, :, None] + d_t).reshape(n, -1)
        oob = (cand_s < -32) | (cand_s > 31)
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
        change[(d2 < 1e-13) | oob] = T.inf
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
                s_cur[chosen, q // nd] = s_cur[chosen, q // nd] + d_t[q % nd]
                accepted = count
                total_acc += count
                break
            count //= 2
        if accepted == 0: break
    return s_cur.cpu().numpy().reshape(signed_int.shape), total_acc

# First compute a clean continuous warm-start at reg=3e-6 (Lambda ~ 282!)
print("\n=== Computing continuous warm-start (reg=3e-6) ===", flush=True)
t_warm, w_warm = t0_signed.copy(), w0.copy()
free_all = np.ones_like(t_warm, dtype=bool)
ts = time.time()
for cyc in range(4):
    obj = Objective(G, t_warm, w_warm, e, free_all, 0.0, 3e-6)
    t_warm, w_warm, iters, f = obj.fit(160)
# Re-gauge continuous warm-start into exact (-pi/2, pi/2] chart!
t_warm = cont_signed(decode(t_warm, e), e)
print(f"Warm-start ({time.time()-ts:.1f}s): cont e2={exact(decode(t_warm, e), w_warm, G_np)*1000:.4f} mHa "
      f"W_L1sq/4={0.25*(np.abs(w_warm).sum(1)**2).sum():.3f} "
      f"t_range=[{t_warm.min()/step:.2f}, {t_warm.max()/step:.2f}]", flush=True)

def run_codesign(name, chains, m1_list, reg=3e-6, steps_per_batch=60, polish_cycles=3):
    ts0 = time.time()
    t_cur = t_warm.copy()
    w_cur = w_warm.copy()
    free = np.ones_like(t_cur, dtype=bool)
    free_none = np.zeros_like(t_cur, dtype=bool)

    # Map batch -> chain index & chain start
    chain_of = {}
    for ci, ch in enumerate(chains):
        for k in ch:
            chain_of[k] = (ci, ch)

    locked_int = np.zeros((9, 127, 75), dtype=int)
    chain_b0 = {} # ci -> (9, 127, 5) parity in {0, 1}

    # Lock batches in order k = 1, 2, ..., 14, keeping k = 0 CONTINUOUS to absorb error, then lock k = 0!
    lock_order = list(range(1, 15)) + [0]
    for k in lock_order:
        # Compute diagonal Hessian weights for exact minimum-energy coset choice
        u_cur = decode(t_cur, e)
        p_cur = pack(u_cur)
        x_cur = w_cur.transpose(0, 2, 1) @ p_cur
        strength = np.sum((w_cur @ x_cur) ** 2, axis=-1, keepdims=True)
        diag = 2.0 * strength * amplitude(t_cur, e) ** 2 # (9, 127, 75)

        ci, ch = chain_of[k]
        x_k = t_cur[:, :, 5*k:5*k+5] / step # (9, 127, 5)
        d_k = diag[:, :, 5*k:5*k+5] + 1e-12

        m1 = m1_list[k]
        is_b0_locked = (k != ch[0])

        if not is_b0_locked and len(ch) > 1:
            # k is the HEAD of a multi-batch chain! Pick bit-0 parity p in {0,1}
            # minimizing total Hessian-weighted distance across the ENTIRE chain ch!
            cost0 = np.zeros((9, 127, 5))
            cost1 = np.zeros((9, 127, 5))
            for km in ch:
                xm = t_cur[:, :, 5*km:5*km+5] / step
                dm = diag[:, :, 5*km:5*km+5] + 1e-12
                q0 = snap_signed_mod(xm, 0, 2)
                q1 = snap_signed_mod(xm, 1, 2)
                cost0 += dm * (q0 - xm) ** 2
                cost1 += dm * (q1 - xm) ** 2
            p_best = (cost1 < cost0).astype(int)
            chain_b0[ci] = p_best
            # Snap k with step 2 to parity p_best (assuming m1 == 0 on chain head)
            assert m1 == 0, "chain head should have m1 == 0"
            q_k = snap_signed_mod(x_k, p_best, 2).astype(int)
        elif not is_b0_locked and len(ch) == 1:
            # Uncoded singleton (k=0)
            q_k = snap_signed_mod(x_k, 0, 1).astype(int)
        else:
            # Coded batch! bit-0 MUST equal chain_b0[ci] == locked_int[k-1] & 1
            p_b0 = chain_b0[ci]
            prev_b1 = (locked_int[:, :, 5*(k-1):5*(k-1)+5] >> 1) & 1
            code = CODES[m1] # (K, 5)
            best_cost = np.full((9, 127), np.inf)
            q_k = np.zeros((9, 127, 5), dtype=int)
            for cw in code:
                # Required bit-1 of word[k] is prev_b1 ^ cw
                req_b1 = prev_b1 ^ cw[None, None, :]
                r4 = p_b0 | (req_b1 << 1)
                qc = snap_signed_mod(x_k, r4, 4)
                c_val = np.sum(d_k * (qc - x_k) ** 2, axis=-1) # (9, 127)
                better = c_val < best_cost
                best_cost = np.where(better, c_val, best_cost)
                q_k = np.where(better[:, :, None], qc.astype(int), q_k)

        locked_int[:, :, 5*k:5*k+5] = q_k
        t_cur[:, :, 5*k:5*k+5] = q_k * step
        free[:, :, 5*k:5*k+5] = False

        # Relax all still-free batches + W!
        if free.any():
            obj = Objective(G, t_cur, w_cur, e, free, 0.0, reg)
            tn, w_cur, _, _ = obj.fit(steps_per_batch)
            t_cur = np.where(free, tn, t_cur)
        else:
            obj = Objective(G, t_cur, w_cur, e, free_none, 0.0, reg)
            _, w_cur, _, _ = obj.fit(140)

    e2_pre = exact(decode(t_cur, e), w_cur, G_np)

    # Relation-preserving discrete polish!
    # Legal moves: ±1 on k=0, ±4 on ALL 75 angles (preserves bit-0, bit-1, and signed range [-32, 31]!)
    allow_k0 = np.zeros(75, bool); allow_k0[:5] = True
    allow_all = np.ones(75, bool)
    for pc in range(polish_cycles):
        locked_int, a1 = rel_polish_signed(locked_int, w_cur, allow_k0, [-1, 1], sweeps=15)
        locked_int, a4 = rel_polish_signed(locked_int, w_cur, allow_all, [-4, 4], sweeps=12)
        t_cur = locked_int * step
        obj = Objective(G, t_cur, w_cur, e, free_none, 0.0, reg)
        _, w_cur, _, _ = obj.fit(120)

    # Final W fit with reg=0 and reg=reg to see exact e2 floor vs Lambda!
    e2_reg = exact(decode(t_cur, e), w_cur, G_np)
    obj0 = Objective(G, t_cur, w_cur, e, free_none, 0.0, 0.0)
    _, w_noreg, _, _ = obj0.fit(150)
    e2_noreg = exact(decode(t_cur, e), w_noreg, G_np)

    # Verify exact GF(2) column rank per batch on the 1,143 two-body rows!
    aw_mod = locked_int.reshape(-1, 15, 5) % 128
    assert np.all(((aw_mod >> 5) & 1) == ((aw_mod >> 6) & 1))
    dlt = aw_mod.copy()
    dlt[:, 1:, :] ^= dlt[:, :-1, :]
    ranks = [gf2_rank_cols(dlt[:, k, :]) for k in range(15)]
    sum_r = sum(ranks)
    # Estimate CCX/pass with our ALREADY-PROVED 3|8 (250) & 4|7 C-4 compiler!
    est_ccx = 0
    for k, rk in enumerate(ranks):
        if rk >= 28: est_ccx += (252 if k == 0 else 250)
        elif rk == 24: est_ccx += 226
        elif rk == 23: est_ccx += 222
        elif rk == 22: est_ccx += 215
        elif rk == 21: est_ccx += 209
        elif rk == 20: est_ccx += 203
        elif rk == 19: est_ccx += 197
        elif rk == 18: est_ccx += 191
        else: est_ccx += 79 + int(round(6.1 * rk))
    est_score = 405 * 46.8621 * (6422 + 2 * est_ccx) / 1e6
    w_l1_reg = 0.25 * (np.abs(w_cur).sum(1) ** 2).sum()
    w_l1_0 = 0.25 * (np.abs(w_noreg).sum(1) ** 2).sum()

    print(f"\n[{name}] ({time.time()-ts0:.1f}s)", flush=True)
    print(f"  ranks={ranks}  sum_r={sum_r}  est_CCX={est_ccx}  est_Score={est_score:.2f}M", flush=True)
    print(f"  e2_pre={e2_pre*1000:.4f} -> e2_reg={e2_reg*1000:.4f} mHa (W_L1/4={w_l1_reg:.2f}) | "
          f"e2_noreg={e2_noreg*1000:.4f} mHa (W_L1/4={w_l1_0:.2f})", flush=True)

    # Save checkpoint if e2_noreg < 0.022!
    if e2_noreg < 0.022:
        np.savez(WAVE2 / f"codesign_{name}.npz",
                 w=w_cur, w_noreg=w_noreg, t=t_cur, signed_int=locked_int, edges=e,
                 ranks=np.array(ranks))
    return dict(name=name, sum_r=sum_r, ranks=ranks, est_ccx=est_ccx, est_score=est_score,
                e2_pre=float(e2_pre), e2_reg=float(e2_reg), e2_noreg=float(e2_noreg),
                w_l1_reg=float(w_l1_reg), w_l1_0=float(w_l1_0))

results = []
# Case 0: Baseline 65 relations (sum_r=385)
results.append(run_codesign("ref_385",
    [[0], [1,2,3,4], [5,6], [7,8,9,10], [11,12,13,14]],
    [0, 0,1,2,1, 0,1, 0,1,2,2, 0,1,2,2]))

# Case 1: Merge k=11->7 + 25 b1 rels (sum_r=370, ~3402 CCX -> BEATS 251.51M!)
results.append(run_codesign("target_370",
    [[0], [1,2,3,4], [5,6], [7,8,9,10,11,12,13,14]],
    [0, 0,1,2,1, 0,2, 0,3,3,2, 2,3,3,3]))

# Case 2: Merge k=7,11->5 + 30 b1 rels (sum_r=360, ~3335 CCX -> ~248.5M!)
results.append(run_codesign("target_360",
    [[0], [1,2,3,4], [5,6,7,8,9,10,11,12,13,14]],
    [0, 0,1,2,2, 0,2,2,3,3,2, 3,3,3,4]))

# Case 3: Merge k=5..14->1 + 35 b1 rels (sum_r=350, ~3270 CCX -> ~246.0M!)
results.append(run_codesign("target_350",
    [[0], [1,2,3,4,5,6,7,8,9,10,11,12,13,14]],
    [0, 0,1,2,2, 2,2,2,3,3,3, 3,4,4,4]))

# Case 4: Aggressive sum_r=336 (~3185 CCX -> ~242.8M, OVERALL PUBLIC SOTA!)
results.append(run_codesign("target_336",
    [[0], [1,2,3,4,5,6,7,8,9,10,11,12,13,14]],
    [0, 0,2,3,3, 3,3,4,4,4,4, 4,5,5,5]))

(WAVE2 / "codesign_sweep1.json").write_text(json.dumps(results, indent=2) + "\n")
print("\nDONE! Summary saved to codesign_sweep1.json", flush=True)
