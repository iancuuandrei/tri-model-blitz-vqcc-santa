# SPDX-License-Identifier: Apache-2.0
"""Fast 45s test: (1) Diagnose snap_all_legal_v2 on base_65, (2) Plant-then-Repair
starting ALREADY ON THE LEGAL COSET (e2 ~ 22.7 mHa), testing both discrete
relation-preserving repair (incl. ker(b1) ±2 moves & projected compensation!) AND
continuous coset-locked QAT repair!"""
import os, sys, time
from pathlib import Path
import numpy as np

ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
SRC = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\src")
WAVE2 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\wave2")
sys.path.insert(0, str(ASTRA))
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(WAVE2))
os.chdir(str(SRC))

import torch as T
from chem import N, P, scale, i, j, step, pack, exact, problem, decode
from train import arr, cpu, it, D, Objective
from synth import Cache, wordcols, basis, add, solve
from rank2 import Grid

ref = problem()
G_np = ref["G"]
G = arr(G_np)
z0 = dict(np.load(ASTRA / "guarded.npz"))
e = z0["tree_edges"]
w0 = z0["W"].copy()
aw0 = z0["angle_words"].astype(np.int64).copy()
c0 = Cache()
grid = Grid(e, G)

aw2 = aw0[N:].reshape(9, 127, 75)
wire2 = ((aw2 >> 5) ^ (aw2 >> 6)) & 1
lo_box = np.where(wire2 == 0, -32, 32).astype(np.int64)
hi_box = np.where(wire2 == 0, 31, 95).astype(np.int64)
q0_box = np.where((wire2 == 0) & (aw2 >= 64), aw2 - 128, aw2).astype(np.int64)

# Step 0: Check exact base relations AND diagnose why snap_all_legal_v2 gave 408 mHa!
def extract_base_rels(aw_all):
    b0_t = {}; b1_r = {}
    for k in range(1, 15):
        dk = aw_all[:, 5*k:5*k+5] ^ aw_all[:, 5*k-5:5*k]
        t = wordcols(dk)
        for s in range(5):
            if solve(c0.S, t[7*s + 0]) is not None:
                b0_t[(k, s)] = (dk[:, s] & 1).astype(np.int64)
        S = c0.S.copy(); rl = []
        for s in range(5):
            res = add(S, t[7*s + 1], 1 << (130 + s))
            if res is not None:
                m = res >> 130
                par = np.zeros(len(aw_all), dtype=np.int64)
                for u in range(5):
                    if (m >> u) & 1: par ^= (dk[:, u] >> 1) & 1
                rl.append((m, par))
        if rl: b1_r[k] = rl
    return b0_t, b1_r

base_b0, base_b1 = extract_base_rels(aw0)

# Quick test of snap_box_mod on q0_box!
def snap_box_mod(x, r_mod, m, lo, hi):
    q = m * np.rint((x - r_mod) / m) + r_mod
    lo_v = lo + r_mod
    hi_v = hi - ((hi - r_mod) % m)
    return np.clip(q, lo_v, hi_v)

# Check if q0_box is a FIXED POINT of snap_box_mod(..., m=4)!
r4_0 = q0_box % 4
q_chk = snap_box_mod(q0_box.astype(float), r4_0, 4, lo_box, hi_box)
print(f"snap_box_mod fixed-point mismatches on q0_box: {int(np.sum(q_chk != q0_box))}", flush=True)

# Check if snap_all_legal_v2 on base_65 reproduces q0_box!
def check_snap_base():
    from diff_qat_v2 import snap_all_legal_v2, diag0
    q_b = snap_all_legal_v2(q0_box * step, base_b0, base_b1, diag0.reshape(9, 127, 75))
    diff = int(np.sum(q_b != q0_box))
    e2_b = exact(decode(q_b * step, e), w0, G_np)
    print(f"snap_all_legal_v2 on base_65: diff={diff} angles, e2={e2_b*1000:.6f} mHa", flush=True)
    if diff > 0:
        # Print per-batch diff!
        d3 = (q_b != q0_box).reshape(-1, 15, 5).sum(axis=(0, 2))
        print("  per-batch diffs:", d3.tolist(), flush=True)
        # Show first mismatch
        idx = np.argwhere(q_b != q0_box)[0]
        r, b, c = idx
        print(f"  first mismatch at r={r}, b={b}, k={c//5}, s={c%5}: q0={q0_box[r,b,c]} q_b={q_b[r,b,c]} lo={lo_box[r,b,c]} hi={hi_box[r,b,c]}", flush=True)

# Don't import diff_qat_v2 (it executes top-level code!); inline snap_all_legal_v2 check!
def snap_check(t_in, b0_targets, b1_rels):
    b0_batches = sorted(set(k for (k, _) in b0_targets))
    b0_set = set(b0_batches)
    chains = []
    k = 0
    while k < 15:
        ch = [k]
        while k + 1 < 15 and (k + 1) in b0_set:
            k += 1; ch.append(k)
        chains.append(ch); k += 1
    q_out = np.zeros((9, 127, 75), dtype=np.int64)
    for ch in chains:
        if len(ch) == 1:
            k0 = ch[0]; x0 = t_in[:, :, 5*k0:5*k0+5] / step
            q_out[:, :, 5*k0:5*k0+5] = snap_box_mod(x0, 0, 1, lo_box[:, :, 5*k0:5*k0+5], hi_box[:, :, 5*k0:5*k0+5]).astype(int)
            continue
        cum_p = {ch[0]: np.zeros((9, 127, 5), dtype=np.int64)}
        for idx_c in range(1, len(ch)):
            km = ch[idx_c]
            step_p = np.stack([b0_targets[(km, sl)][N:].reshape(9, 127) for sl in range(5)], axis=-1)
            cum_p[km] = cum_p[ch[idx_c - 1]] ^ step_p
        c0_e = np.zeros((9, 127, 5)); c1_e = np.zeros((9, 127, 5))
        for km in ch:
            xm = t_in[:, :, 5*km:5*km+5] / step
            lo_m = lo_box[:, :, 5*km:5*km+5]; hi_m = hi_box[:, :, 5*km:5*km+5]
            c0_e += (snap_box_mod(xm, cum_p[km], 2, lo_m, hi_m) - xm) ** 2
            c1_e += (snap_box_mod(xm, cum_p[km] ^ 1, 2, lo_m, hi_m) - xm) ** 2
        p_head = (c1_e < c0_e).astype(np.int64)
        k0 = ch[0]; x0 = t_in[:, :, 5*k0:5*k0+5] / step
        q_out[:, :, 5*k0:5*k0+5] = snap_box_mod(x0, p_head, 2, lo_box[:, :, 5*k0:5*k0+5], hi_box[:, :, 5*k0:5*k0+5]).astype(int)
        for km in ch[1:]:
            xm = t_in[:, :, 5*km:5*km+5] / step
            lo_m = lo_box[:, :, 5*km:5*km+5]; hi_m = hi_box[:, :, 5*km:5*km+5]
            req_b0 = p_head ^ cum_p[km]
            prev_b1 = (q_out[:, :, 5*(km-1):5*(km-1)+5] >> 1) & 1
            rlist = b1_rels.get(km, [])
            if not rlist:
                q_out[:, :, 5*km:5*km+5] = snap_box_mod(xm, req_b0, 2, lo_m, hi_m).astype(int)
            else:
                best_c = np.full((9, 127), np.inf)
                best_q = np.zeros((9, 127, 5), dtype=np.int64)
                targ_stack = [tb[N:].reshape(9, 127) for _, tb in rlist]
                masks_k = [m for m, _ in rlist]
                for cw_int in range(32):
                    valid = np.ones((9, 127), dtype=bool)
                    for m, tb in zip(masks_k, targ_stack):
                        cw_par = (cw_int & m).bit_count() & 1
                        valid &= (tb == cw_par)
                    if not np.any(valid): continue
                    cw_vec = np.array([(cw_int >> sl) & 1 for sl in range(5)], dtype=np.int64)
                    r4 = req_b0 | ((prev_b1 ^ cw_vec[None, None, :]) << 1)
                    qc = snap_box_mod(xm, r4, 4, lo_m, hi_m)
                    cv = np.sum((qc - xm) ** 2, axis=-1)
                    bt = valid & (cv < best_c)
                    best_c = np.where(bt, cv, best_c)
                    best_q = np.where(bt[:, :, None], qc.astype(np.int64), best_q)
                q_out[:, :, 5*km:5*km+5] = best_q
    return q_out

q_b = snap_check(q0_box * step, base_b0, base_b1)
print(f"snap_check on base_65: diff={int(np.sum(q_b != q0_box))}, e2={exact(decode(q_b*step, e), w0, G_np)*1000:.6f} mHa", flush=True)

# Step 1: Test PLANT-THEN-REPAIR starting from k=6 (+1 rel -> r=384) and k=14 (+1 -> r=383)!
# Use exact legal planting on k=6 (m=00111 -> preserves 11111) and k=14 (m=01001 -> preserves 01111, 10101)!
A_IDX = np.arange(1219); L_IDX = A_IDX % 16; H_IDX = A_IDX // 16
w_norm2 = np.sum(w0**2, axis=2).reshape(-1)

def plant_b1_preserving_box(q_all, k, existing_masks, new_mask):
    """Plant new_mask on batch k (all 1219 rows), returning new q_all (1219, 75) in box & target_1219!"""
    valid_f = [f for f in range(1, 32)
               if not any(((f & r).bit_count() & 1) for r in existing_masks)
               and ((f & new_mask).bit_count() & 1) and f.bit_count() <= 3]
    u_base = decode((q_all % 128) * step, e)
    wire_all = ((q_all % 128 >> 5) ^ (q_all % 128 >> 6)) & 1
    lo_a = np.where(wire_all == 0, -32, 32)
    hi_a = np.where(wire_all == 0, 31, 95)
    cands = []; costs = []
    for f in valid_f:
        slots = [s for s in range(5) if (f >> s) & 1]
        for smask in range(1 << len(slots)):
            dvs = [2 if ((smask >> i) & 1) else -2 for i in range(len(slots))]
            cols = [5*k + s for s in slots]
            qf = q_all.copy()
            bad = np.zeros(1219, dtype=bool)
            for col, dv in zip(cols, dvs):
                nv = qf[:, col] + dv
                bad |= (nv < lo_a[:, col]) | (nv > hi_a[:, col])
                qf[:, col] = nv
            uf = decode((qf % 128) * step, e)
            du2 = np.sum((uf - u_base) ** 2, axis=1)
            c_row = np.zeros(1219)
            c_row[:76] = du2[:76]
            c_row[76:] = du2[76:] * w_norm2 * 5.0
            c_row[bad] = 1e9
            cands.append((cols, dvs))
            costs.append(c_row)
    costs = np.stack(costs, axis=1)
    best_m = np.argmin(costs, axis=1)
    row_wt = costs[np.arange(1219), best_m]

    cur_p = np.zeros(1219, dtype=np.int64)
    for s in range(5):
        if (new_mask >> s) & 1:
            cur_p ^= ((q_all[:, 5*k+s] ^ q_all[:, 5*k-5+s]) >> 1) & 1
    g = np.zeros(16, dtype=np.int64); h = np.zeros(77, dtype=np.int64)
    for _ in range(15):
        for H in range(77):
            m = H_IDX == H
            h[H] = 1 if row_wt[m & (cur_p != (g[L_IDX] ^ 1))].sum() < row_wt[m & (cur_p != (g[L_IDX] ^ 0))].sum() else 0
        for l in range(16):
            m = L_IDX == l
            g[l] = 1 if row_wt[m & (cur_p != (1 ^ h[H_IDX]))].sum() < row_wt[m & (cur_p != (0 ^ h[H_IDX]))].sum() else 0
    targ = g[L_IDX] ^ h[H_IDX]
    flips = cur_p != targ
    qn = q_all.copy()
    for a in np.flatnonzero(flips):
        cols, dvs = cands[best_m[a]]
        for col, dv in zip(cols, dvs):
            qn[a, col] += dv
    return qn, targ, int(flips.sum())

# Build full q_all (1219, 75) in box
wire_all0 = ((aw0 >> 5) ^ (aw0 >> 6)) & 1
q_all0 = np.where((wire_all0 == 0) & (aw0 >= 64), aw0 - 128, aw0).astype(np.int64)

# Plant 1 relation on k=6 (m=0b00111), check e2 BEFORE repair, then run:
# (A) Continuous L-BFGS repair with ONLY k=0 free + W!
# (B) Continuous L-BFGS repair with ALL angles free + STRONG b0/b1 barrier (keeping it on the LEGAL coset!)
#     and progressively annealing grid barrier ONLY!
# (C) Discrete ±4 + k=0 ±1 + ker(b1) ±2 + W refit!
qn_k6, targ_k6, nfl_k6 = plant_b1_preserving_box(q_all0, 6, [0b11111], 0b00111)
t_k6 = qn_k6[N:].reshape(9, 127, 75) * step
e2_raw = exact(decode(t_k6, e), w0, G_np)
free_none = np.zeros_like(t_k6, dtype=bool)
obj_w = Objective(G, t_k6, w0, e, free_none, 0.0, 0.0)
_, w_k6, _, _ = obj_w.fit(150)
e2_w = exact(decode(t_k6, e), w_k6, G_np)
print(f"\nPlanted k=6 (m=00111, flips={nfl_k6}): raw e2={e2_raw*1000:.4f} -> W-only e2={e2_w*1000:.4f} mHa", flush=True)

# Repair Test A: Unfreeze ONLY k=0 continuously, then snap k=0 back to integer!
free_k0 = np.zeros_like(t_k6, dtype=bool); free_k0[:, :, :5] = True
obj_k0 = Objective(G, t_k6, w_k6, e, free_k0, 0.0, 2e-6)
t_a, w_a, _, _ = obj_k0.fit(120)
e2_ac = exact(decode(t_a, e), w_a, G_np)
# Snap k=0 with QAT barrier
for pen in [0.05, 0.5, 5.0, 50.0]:
    obj_q = Objective(G, t_a, w_a, e, free_k0, pen, 2e-6)
    t_a, w_a, _, _ = obj_q.fit(60)
t_a[:, :, :5] = np.clip(np.rint(t_a[:, :, :5] / step), lo_box[:, :, :5], hi_box[:, :, :5]) * step
obj_wf = Objective(G, t_a, w_a, e, free_none, 0.0, 0.0)
_, w_a, _, _ = obj_wf.fit(150)
print(f"  Repair A (k=0 free QAT + W): cont={e2_ac*1000:.4f} -> snapped={exact(decode(t_a, e), w_a, G_np)*1000:.4f} mHa", flush=True)

# Repair Test B: Unfreeze ALL UNCONSTRAINED directions!
# Specifically: what if we parameterize EVERY angle as t_legal + 4*step*m (NO, continuous!)
# Wait: test ALL 15 batches free in Objective with NO b0/b1 changes, ONLY k=0,1,5,7,11?
# Wait: changing k=1,5,7,11 changes delta[2,6,8,12]!
# What CAN move freely WITHOUT touching ANY b0 or b1 relation?!
#   1. ALL k=0..14 can move by ANY multiple of 4 (4*step)!
#   2. k=0 can move by ANY multiple of 1!
#   3. In k=4,6,10,14 (chain ends!), ANY move in ker(b1_k) * 2*step!
#   4. ANY chain [1..4], [5..6], [7..10], [11..14] can move ALL batches in the chain TOGETHER by +1/-1 (wait: carry into b1!)
#      OR by +2/-2 on ALL batches in a chain simultaneously -> NEVER changes delta[k] for k in ch[1:]!!
#      WAIT A SECOND!! STOP AND CHECK THAT!!
#      IF YOU ADD +2 TO BATCHES [1, 2, 3, 4] SIMULTANEOUSLY (SAME SLOT s):
#        - delta[2..4] = w[k] ^ w[k-1]: BOTH flip bit-1 -> bit-1(delta[2..4]) UNCHANGED!!
#        - delta[1] = w[1] ^ w[0]: UNCODED (r=30)!
#        - delta[5] = w[5] ^ w[4]: UNCODED (r=30)!
#      SO SHIFTING ANY CHAIN [1..4], [5..6], [7..10], [11..14] TOGETHER BY ±2 (OR ANY INDIVIDUAL SLOT BY ±4!)
#      IS 100% RELATION-PRESERVING!!
#      AND EVEN BETTER: SHIFTING [k..ch_end] TOGETHER BY ±2 FOR A VECTOR v IN ker(b1_k)
#      ONLY TOUCHES delta[k] BY v (WHICH IS IN ker(b1_k)!) AND LEAVES delta[k+1..ch_end] UNCHANGED!!
print("\nTesting discrete ALL-LEGAL-MOVES repair on k=6 planted (starting at 22.72 mHa)...", flush=True)
# Test 1: Multi-step rank-2 with ±4 (all 75) + ±1 (k=0) + ±2 on chain ends k=4,6,10,14 in ker(b1) + W refit!
# Plus: check what happens if we unfreeze ALL 75 angles continuously (just to measure the UPPER BOUND of how much
# continuous + W can absorb the k=6 perturbation if we move only 1 batch vs all)!
free_all = np.ones_like(t_k6, dtype=bool)
# Keep k=6 locked at planted values, unfreeze ALL OTHER 14 batches?
free_not6 = np.ones_like(t_k6, dtype=bool); free_not6[:, :, 30:35] = False
obj_ub = Objective(G, t_k6, w_k6, e, free_not6, 0.0, 2e-6)
t_ub, w_ub, _, _ = obj_ub.fit(120)
print(f"  Continuous UB (k=6 locked, rest free): e2={exact(decode(t_ub, e), w_ub, G_np)*1000:.4f} mHa", flush=True)

# Now test DIRECT CONTINUOUS OPTIMIZATION OF (t, W) WITH STRONG b0/b1 + ZERO-TO-HIGH GRID BARRIER
# starting from t_k6 (ALREADY ON LEGAL COSET!!), AND compare!
b1_k6 = {k: [(m, tb.copy()) for m, tb in v] for k, v in base_b1.items()}
b1_k6[6].append((0b00111, targ_k6))

# Inline fast DiffGF2 test starting from ALREADY-LEGAL t_k6!
from train import chart, amplitude
class QuickDiff:
    def __init__(self, t_np, w_np, b0_t, b1_r, a_g, a_0, a_1, a_box, reg):
        u = decode(t_np, e); p = pack(u); x = w_np.transpose(0,2,1) @ p
        a, q = np.linalg.eigh(p @ p.transpose(0,2,1))
        b, v = np.linalg.eigh(x @ x.transpose(0,2,1))
        s = (np.maximum(a[...,None]*b[:,None,:], 0.) + 2e-5)**(-0.5)
        st = np.sum((w_np @ x)**2, axis=-1, keepdims=True)
        diag = 2.0 * st * amplitude(t_np, e)**2
        gain = 1.0 / np.sqrt(diag + np.maximum(1e-8, st * 0.0003))
        self.diag = diag
        self.q, self.v, self.s = arr(q), arr(v), arr(s)
        self.t, self.w, self.gain = arr(t_np), arr(w_np), arr(gain)
        self.lo_t, self.hi_t = arr(lo_box * step), arr(hi_box * step)
        sc = diag * 0.5 * (step / np.pi)**2
        self.c_grid = arr(sc * a_g)
        sc_b = sc.reshape(9, 127, 15, 5)
        self.b0_items = []
        by_k = {}
        for (kk, sl), tg in b0_t.items(): by_k.setdefault(kk, []).append((sl, tg))
        for kk, lst in sorted(by_k.items()):
            sls = [sl for sl, _ in lst]
            sgn = np.stack([1.0 - 2.0 * tg[N:].reshape(9, 127) for _, tg in lst], axis=-1)
            wm = 0.5 * (sc_b[:, :, kk, sls] + sc_b[:, :, kk-1, sls]) * a_0
            self.b0_items.append((kk, it(sls), arr(sgn), arr(wm)))
        self.b1_items = []
        for kk, rl in sorted(b1_r.items()):
            for m, tg in rl:
                sls = [sl for sl in range(5) if (m >> sl) & 1]
                sgn = 1.0 - 2.0 * tg[N:].reshape(9, 127)
                wm = np.min(sc_b[:, :, kk, sls], axis=-1) * a_1
                self.b1_items.append((kk, it(sls), arr(sgn), arr(wm)))
        self.a_box = a_box; self.reg = reg
        self.path = it(chart(e)); self.I, self.J, self.Sc = it(i), it(j), arr(scale)
        self.z = T.zeros(w_np.size + t_np.size, device=D)
        s0 = T.cuda.Stream(); s0.wait_stream(T.cuda.current_stream())
        with T.cuda.stream(s0):
            for _ in range(3): self.raw()
        T.cuda.current_stream().wait_stream(s0)
        self.graph = T.cuda.CUDAGraph()
        with T.cuda.graph(self.graph, stream=s0): self.out = self.raw()
    def values(self, z):
        dw = z[:self.w.numel()].reshape(self.w.shape)
        return self.t + z[self.w.numel():].reshape(self.t.shape)*self.gain, self.w + self.q@(dw*self.s)@self.v.mT
    def raw(self):
        z = self.z.detach().requires_grad_()
        t, w = self.values(z)
        ct = T.cat([T.cos(t), T.sin(t), T.ones_like(t[...,:1])], -1)
        lv = ct[..., self.path].unbind(-1)
        u = lv[0]
        for o in lv[1:]: u = u * o
        p = (u[..., self.I] * u[..., self.J]) * self.Sc
        x = (w.mT @ p).reshape(-1, P)
        with T.no_grad():
            res = x.T @ x - G; base = 0.25 * T.sum(res * res); g = x @ res
        pen = (self.c_grid * T.sin(64.0 * t).square()).sum()
        tb = t.reshape(9, 127, 15, 5)
        c64 = T.cos(64.0 * tb)
        for kk, sls, sgn, wm in self.b0_items:
            pen = pen + (wm * (sgn - c64[:,:,kk,sls]*c64[:,:,kk-1,sls]).square()).sum()
        f1 = 1.4142135623730951 * T.cos(32.0 * tb - 0.7853981633974483)
        for kk, sls, sgn, wm in self.b1_items:
            pr = (f1[:,:,kk,sls]*f1[:,:,kk-1,sls]).unbind(-1)
            p1 = pr[0]
            for o in pr[1:]: p1 = p1 * o
            pen = pen + (wm * (sgn - p1).square()).sum()
        ov = T.relu(t - self.hi_t).square() + T.relu(self.lo_t - t).square()
        pen = pen + self.a_box * ov.sum() + 0.25 * self.reg * T.sum(T.sqrt(w.square()+1e-9).sum(1).square())
        grad, = T.autograd.grad((x, pen), z, (g, T.ones_like(pen)))
        return T.stack([base + pen.detach(), base, pen.detach()]), grad
    def __call__(self, z):
        self.z.copy_(z); self.graph.replay()
        return self.out[0].tolist(), self.out[1].clone()
    def fit(self, steps, m=10):
        z = self.z.clone(); (val, f, pv), g = self(z)
        S = T.zeros((m, len(z)), device=D); Y = T.zeros_like(S); R = T.zeros(m, device=D)
        for _ in range(steps):
            v = -g; al = []
            for h in range(m-1,-1,-1): a = R[h]*T.dot(S[h], v); v = v - a*Y[h]; al.append(a)
            gam = 1.0/(R[-1]*T.dot(Y[-1],Y[-1])).clamp(min=1e-7)
            v = v * T.where(R[-1]>0, gam, 0.5)
            for h, alpha in enumerate(reversed(al)): v = v + S[h]*(alpha - R[h]*T.dot(Y[h], v))
            desc = float(T.dot(g, v))
            if desc >= 0: break
            rate = 1.0
            for _ in range(15):
                (nv, nf, npv), ng = self(z + rate*v)
                if nv < val + 1e-4*rate*desc: break
                rate *= max(0.05, min(0.5, -0.5*desc*rate/max(nv-val-desc*rate, 1e-32)))
            else: break
            s = rate*v; y = ng - g; sy = T.dot(s, y)
            if float(sy) > 1e-25:
                for B, val_b in ((S, s), (Y, y), (R, 1.0/sy)):
                    B.copy_(B.roll(-1, 0)); B[-1].copy_(val_b)
            z = z + s; g = ng; val = nv; f = nf; pv = npv
        t, w = self.values(z)
        return cpu(t), cpu(w), 2*np.sqrt(max(0., f)), pv

# Run 2-phase legal-start QAT: first let angles move FREELY (tiny grid/b0/b1!) from t_k6,
# then anneal barriers up!
t_c, w_c = t_k6.copy(), w_k6.copy()
for st, (ag, a0, a1) in enumerate([(0.0, 0.002, 0.002), (0.002, 0.02, 0.02), (0.02, 0.2, 0.2),
                                    (0.2, 2.0, 2.0), (2.0, 20.0, 20.0), (20.0, 200.0, 200.0)]):
    od = QuickDiff(t_c, w_c, base_b0, b1_k6, ag, a0, a1, 50.0, 2e-6)
    t_c, w_c, e2c, pv = od.fit(70)
    q_s = snap_check(t_c, base_b0, b1_k6)
    e2s = exact(decode(q_s * step, e), w_c, G_np)
    print(f"  LegalStart st={st}: cont={e2c*1000:6.3f} snap={e2s*1000:6.3f} mHa pen={pv:.2e} diff_from_start={int(np.sum(q_s!=qn_k6[N:].reshape(9,127,75)))}", flush=True)
obj_w2 = Objective(G, q_s * step, w_c, e, free_none, 0.0, 0.0)
_, w_f, _, _ = obj_w2.fit(150)
print(f"  >>> LegalStart FINAL + W: e2={exact(decode(q_s*step, e), w_f, G_np)*1000:.4f} mHa  W_L1/4={0.25*(np.abs(w_f).sum(1)**2).sum():.2f}", flush=True)
