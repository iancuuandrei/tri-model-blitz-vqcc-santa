# SPDX-License-Identifier: Apache-2.0
"""End-to-End Differentiable GF(2)-Relation-Constrained QAT on RTX 5050!
Starts DIRECTLY from guarded.npz in its exact wire-preserving box [lo, hi] (0.000 initial
penalty on all 65 existing relations, Lambda=282.4, e2=19.99999 mHa), adds new differentiable
bit-0 and bit-1 parity-check barriers:
  - Grid: sin^2(64 * t)
  - Bit-0 delta==0: sin^2(32 * (t_k - t_{k-1}))
  - Bit-1 parity check v: (1 - prod_{s in v} cos(32 * (t_{k,s} - t_{k-1,s})))^2
  - Box: ReLU(t - hi*h)^2 + ReLU(lo*h - t)^2
Anneals barriers smoothly with CUDA-accelerated L-BFGS, snaps to exact nearest legal
codewords, and finishes with relation-preserving rank-2 discrete polish + W refit!"""
import sys, time, json
from pathlib import Path
import numpy as np

ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
WAVE2 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\wave2")
sys.path.insert(0, str(ASTRA))

import torch as T
from chem import N, P, scale, i, j, step, pack, exact, problem, decode, factors
from train import arr, cpu, it, D, chart, amplitude
from rank2 import Grid

ref = problem()
G_np = ref["G"]
G = arr(G_np)
z0 = dict(np.load(ASTRA / "guarded.npz"))
e = z0["tree_edges"]
w0 = z0["W"].copy()
aw0 = z0["angle_words"].copy()
grid = Grid(e, G)

# Extract exact contiguous box [lo, hi] per (row, batch, slot) matching guarded.npz's wire gauge!
# wire = ((aw0 >> 5) ^ (aw0 >> 6)) & 1:
#   wire == 0 -> signed [-32, 31] ({0..31, 96..127})
#   wire == 1 -> [32, 95]
aw2 = aw0[N:].reshape(9, 127, 75)
wire2 = ((aw2 >> 5) ^ (aw2 >> 6)) & 1
# Verify wire is constant across k for each (r, b, s)!
w_check = wire2.reshape(9, 127, 15, 5)
assert np.all(w_check == w_check[:, :, :1, :]), "wire not constant across k!"
lo_box = np.where(wire2 == 0, -32, 32).astype(np.int64)
hi_box = np.where(wire2 == 0, 31, 95).astype(np.int64)
q0_box = np.where((wire2 == 0) & (aw2 >= 64), aw2 - 128, aw2).astype(np.int64)
assert np.all((q0_box >= lo_box) & (q0_box <= hi_box))
assert np.all((q0_box % 128) == aw2)
t0_box = q0_box * step
print(f"Box check PASS: e2={exact(decode(t0_box, e), w0, G_np)*1000:.6f} mHa", flush=True)

# Detect exact existing bit-0 and bit-1 parity checks on guarded.npz (all 1219 rows)
aw0_3 = aw0.reshape(-1, 15, 5)
dlt_all = aw0_3.copy()
dlt_all[:, 1:, :] = aw0_3[:, 1:, :] ^ aw0_3[:, :-1, :]
base_b0 = [] # list of k where all 5 bit-0 == 0
base_b1 = {} # k -> list of parity masks (int in 1..31)
for k in range(1, 15):
    if np.all((dlt_all[:, k, :] & 1) == 0):
        base_b0.append(k)
    b1 = (dlt_all[:, k, :] >> 1) & 1
    # find basis of parity checks on b1 (5 bits)
    checks = []
    for mask in range(1, 32):
        s_idx = [s for s in range(5) if (mask >> s) & 1]
        if np.all((b1[:, s_idx].sum(1) % 2) == 0):
            # check linear independence over GF(2)
            x = mask
            for c in checks:
                if x ^ c < x: x ^= c
            if x:
                checks.append(mask)
    base_b1[k] = checks
print("Base b0 batches:", base_b0, f"({5*len(base_b0)} rels)", flush=True)
print("Base b1 checks:", {k: [bin(m)[2:].zfill(5) for m in v] for k, v in base_b1.items() if v},
      f"({sum(len(v) for v in base_b1.values())} rels)", flush=True)

def gf2_rank_cols(delta_k):
    rows = [((delta_k[:, s] >> b) & 1).astype(np.uint8) for s in range(5) for b in range(6)]
    M = np.array(rows, dtype=np.uint8)
    rk = 0; nr, nc = M.shape
    for c in range(nc):
        piv = -1
        for r in range(rk, nr):
            if M[r, c]: piv = r; break
        if piv < 0: continue
        if piv != rk: M[[rk, piv]] = M[[piv, rk]]
        for r in range(rk + 1, nr):
            if M[r, c]: M[r] ^= M[rk]
        rk += 1
        if rk == nr: break
    return rk

def code_from_checks(checks):
    all5 = np.array([[(x >> s) & 1 for s in range(5)] for x in range(32)], dtype=int)
    ok = np.ones(32, dtype=bool)
    for m in checks:
        idx = [s for s in range(5) if (m >> s) & 1]
        ok &= (all5[:, idx].sum(1) % 2) == 0
    return all5[ok]

def snap_box_mod(x, r_mod, m, lo, hi):
    q = m * np.rint((x - r_mod) / m) + r_mod
    # Lowest valid >= lo: lo is -32 or 32 (both divisible by 4!), so lowest is lo + r_mod
    lo_v = lo + r_mod
    hi_v = hi - ((hi - r_mod) % m)
    return np.clip(q, lo_v, hi_v)

class DiffGF2Objective:
    def __init__(self, G_t, t_np, w_np, edges, b0_batches, b1_checks_dict,
                 a_grid, a_b0, a_b1, a_box, reg, free_np=None, ridge=2e-5):
        self.edges = edges
        self.h = G_t
        if free_np is None:
            free_np = np.ones_like(t_np, dtype=bool)
        u = decode(t_np, edges)
        p = pack(u)
        x = w_np.transpose(0, 2, 1) @ p
        a, q = np.linalg.eigh(p @ p.transpose(0, 2, 1))
        b, v = np.linalg.eigh(x @ x.transpose(0, 2, 1))
        s = (np.maximum(a[..., None] * b[:, None, :], 0.) + ridge) ** (-0.5)
        strength = np.sum((w_np @ x) ** 2, axis=-1, keepdims=True)
        diag = 2.0 * strength * amplitude(t_np, edges) ** 2
        gain = free_np / np.sqrt(diag + np.maximum(1e-8, strength * 0.0003))
        self.diag = diag
        self.q, self.v, self.s = arr(q), arr(v), arr(s)
        self.t, self.w, self.gain = arr(t_np), arr(w_np), arr(gain)
        self.lo_t = arr(lo_box * step)
        self.hi_t = arr(hi_box * step)
        # Weight penalties by diag * 0.5 * (step/pi)^2 (same Hessian scale as train.py!)
        sc = diag * 0.5 * (step / np.pi) ** 2
        self.c_grid = arr(sc * a_grid)
        self.a_b0 = a_b0
        self.a_b1 = a_b1
        self.a_box = a_box
        self.reg = reg
        self.b0_batches = list(b0_batches)
        # Precompute b0 edge weight (mean diag of k and k-1)
        if self.b0_batches:
            self.b0_k = it(self.b0_batches)
            sc_b = sc.reshape(9, 127, 15, 5)
            w_b0 = 0.5 * (sc_b[:, :, self.b0_batches, :] + sc_b[:, :, [k - 1 for k in self.b0_batches], :])
            self.c_b0 = arr(w_b0 * a_b0)
        # Precompute b1 checks list: tuples (k, slot_indices_tensor, weight_tensor)
        self.b1_items = []
        sc_b = sc.reshape(9, 127, 15, 5)
        for k, masks in b1_checks_dict.items():
            for m in masks:
                s_idx = [s_i for s_i in range(5) if (m >> s_i) & 1]
                # weight by min diag across participating slots (encourages shifting the cheapest slot!)
                w_m = np.min(sc_b[:, :, k, s_idx], axis=-1) * a_b1
                self.b1_items.append((k, it(s_idx), arr(w_m)))

        self.joint = bool(free_np.any())
        self.path = it(chart(edges))
        self.I, self.J, self.Sc = it(i), it(j), arr(scale)
        self.p = arr(p)
        self.z = T.zeros(w_np.size + int(self.joint) * t_np.size, device=D)
        self.graph = None
        if D == "cuda":
            s0 = T.cuda.Stream()
            s0.wait_stream(T.cuda.current_stream())
            with T.cuda.stream(s0):
                for _ in range(3): self.raw()
            T.cuda.current_stream().wait_stream(s0)
            self.graph = T.cuda.CUDAGraph()
            with T.cuda.graph(self.graph, stream=s0):
                self.out = self.raw()

    def values(self, z):
        dw = z[:self.w.numel()].reshape(self.w.shape)
        w = self.w + self.q @ (dw * self.s) @ self.v.mT
        if self.joint:
            t = self.t + z[self.w.numel():].reshape(self.t.shape) * self.gain
        else:
            t = self.t
        return t, w

    def raw(self):
        z = self.z.detach().requires_grad_()
        t, w = self.values(z)
        if self.joint:
            ct = T.cat([T.cos(t), T.sin(t), T.ones_like(t[..., :1])], -1)
            leaves = ct[..., self.path].unbind(-1)
            u = leaves[0]
            for other in leaves[1:]:
                u = u * other
            p = (u[..., self.I] * u[..., self.J]) * self.Sc
        else:
            p = self.p
        x = (w.mT @ p).reshape(-1, P)
        with T.no_grad():
            res = x.T @ x - self.h
            base = 0.25 * T.sum(res * res)
            g = x @ res
        pen = z[0] * 0.0
        if self.joint:
            if self.c_grid is not None:
                pen = pen + (self.c_grid * T.sin(64.0 * t).square()).sum()
            tb = t.reshape(9, 127, 15, 5)
            if self.b0_batches and self.a_b0 > 0:
                dt = tb[:, :, self.b0_k, :] - tb[:, :, self.b0_k - 1, :]
                pen = pen + (self.c_b0 * T.sin(32.0 * dt).square()).sum()
            if self.b1_items and self.a_b1 > 0:
                for k, s_idx, wm in self.b1_items:
                    dt = tb[:, :, k, s_idx] - tb[:, :, k - 1, s_idx]
                    cs = T.cos(32.0 * dt).unbind(-1)
                    prod = cs[0]
                    for other in cs[1:]:
                        prod = prod * other
                    pen = pen + (wm * (1.0 - prod).square()).sum()
            if self.a_box > 0:
                ov = T.relu(t - self.hi_t).square() + T.relu(self.lo_t - t).square()
                pen = pen + self.a_box * ov.sum()
        if self.reg > 0:
            pen = pen + 0.25 * self.reg * T.sum(T.sqrt(w.square() + 1e-9).sum(1).square())
        grad, = T.autograd.grad((x, pen), z, (g, T.ones_like(pen)))
        return T.stack([base + pen.detach(), base, pen.detach()]), grad

    def __call__(self, z):
        self.z.copy_(z)
        if self.graph:
            self.graph.replay()
            val, grad = self.out
        else:
            val, grad = self.raw()
        return val.tolist(), grad.clone()

    def fit(self, steps, m=10):
        z = self.z.clone()
        (val, f, pv), g = self(z)
        S = T.zeros((m, len(z)), device=D); Y = T.zeros_like(S)
        R = T.zeros(m, device=D)
        def direction(g):
            v = -g; al = []
            for h in range(m - 1, -1, -1):
                a = R[h] * T.dot(S[h], v)
                v = v - a * Y[h]
                al.append(a)
            gamma = 1.0 / (R[-1] * T.dot(Y[-1], Y[-1])).clamp(min=1e-7)
            v = v * T.where(R[-1] > 0, gamma, 0.5)
            for h, alpha in enumerate(reversed(al)):
                v = v + S[h] * (alpha - R[h] * T.dot(Y[h], v))
            return v, T.dot(g, v)
        static_g = g.clone()
        if D == "cuda":
            direction(static_g)
            graph = T.cuda.CUDAGraph()
            with T.cuda.graph(graph): pair = direction(static_g)
        k_done = 0
        for k_done in range(steps):
            if D == "cuda":
                static_g.copy_(g); graph.replay(); zdir, desc = pair
            else:
                zdir, desc = direction(g)
            rate = 1.0; desc = float(desc)
            if desc >= 0: break
            for _ in range(15):
                (nv, nf, npv), ng = self(z + rate * zdir)
                if nv < val + 1e-4 * rate * desc: break
                rate *= max(0.05, min(0.5, -0.5 * desc * rate / max(nv - val - desc * rate, 1e-32)))
            else:
                break
            s = rate * zdir; y = ng - g; sy = T.dot(s, y)
            if float(sy) > 1e-25:
                for B, value in ((S, s), (Y, y), (R, 1.0 / sy)):
                    B.copy_(B.roll(-1, 0)); B[-1].copy_(value)
            z = z + s; g = ng; val = nv; f = nf; pv = npv
        t, w = self.values(z)
        return cpu(t), cpu(w), k_done + 1, 2.0 * np.sqrt(max(0.0, f)), pv

# Sanity check: at t0_box with base_b0 & base_b1, penalty MUST be ~0!
obj_chk = DiffGF2Objective(G, t0_box, w0, e, base_b0, base_b1, 10.0, 10.0, 10.0, 10.0, 0.0)
(tot0, f0, pen0), _ = obj_chk(obj_chk.z)
print(f"Sanity check base65 penalty at t0_box: e2={2*np.sqrt(f0)*1000:.6f} mHa  pen={pen0:.3e}", flush=True)
assert pen0 < 1e-10, f"Expected 0 penalty, got {pen0}"

def snap_all_legal(t_in, b0_batches, b1_checks_dict, diag):
    """Exact minimum-energy projection of continuous t_in onto integer lattice in [lo_box, hi_box]
    satisfying ALL b0_batches and b1_checks_dict!"""
    b0_set = set(b0_batches)
    # Build contiguous chains of b0_batches
    chains = []
    k = 0
    while k < 15:
        ch = [k]
        while k + 1 < 15 and (k + 1) in b0_set:
            k += 1; ch.append(k)
        chains.append(ch); k += 1

    q_out = np.zeros((9, 127, 75), dtype=np.int64)
    for ch in chains:
        # Step 1: pick bit-0 parity per (r,b,s) minimizing Hessian-weighted distance across chain
        if len(ch) == 1:
            k0 = ch[0]
            x0 = t_in[:, :, 5*k0:5*k0+5] / step
            q_out[:, :, 5*k0:5*k0+5] = snap_box_mod(x0, 0, 1, lo_box[:, :, 5*k0:5*k0+5], hi_box[:, :, 5*k0:5*k0+5]).astype(int)
            continue
        c0 = np.zeros((9, 127, 5)); c1 = np.zeros((9, 127, 5))
        for km in ch:
            xm = t_in[:, :, 5*km:5*km+5] / step
            dm = diag[:, :, 5*km:5*km+5] + 1e-12
            lo_m = lo_box[:, :, 5*km:5*km+5]; hi_m = hi_box[:, :, 5*km:5*km+5]
            c0 += dm * (snap_box_mod(xm, 0, 2, lo_m, hi_m) - xm) ** 2
            c1 += dm * (snap_box_mod(xm, 1, 2, lo_m, hi_m) - xm) ** 2
        p_b0 = (c1 < c0).astype(int)
        # Snap chain head
        k0 = ch[0]
        x0 = t_in[:, :, 5*k0:5*k0+5] / step
        q_out[:, :, 5*k0:5*k0+5] = snap_box_mod(x0, p_b0, 2, lo_box[:, :, 5*k0:5*k0+5], hi_box[:, :, 5*k0:5*k0+5]).astype(int)
        # Snap rest of chain sequentially using exact minimum-energy codeword for b1_checks!
        for km in ch[1:]:
            xm = t_in[:, :, 5*km:5*km+5] / step
            dm = diag[:, :, 5*km:5*km+5] + 1e-12
            lo_m = lo_box[:, :, 5*km:5*km+5]; hi_m = hi_box[:, :, 5*km:5*km+5]
            prev_b1 = (q_out[:, :, 5*(km-1):5*(km-1)+5] >> 1) & 1
            checks = b1_checks_dict.get(km, [])
            if not checks:
                q_out[:, :, 5*km:5*km+5] = snap_box_mod(xm, p_b0, 2, lo_m, hi_m).astype(int)
            else:
                code = code_from_checks(checks)
                best_c = np.full((9, 127), np.inf)
                best_q = np.zeros((9, 127, 5), dtype=np.int64)
                for cw in code:
                    r4 = p_b0 | ((prev_b1 ^ cw[None, None, :]) << 1)
                    qc = snap_box_mod(xm, r4, 4, lo_m, hi_m)
                    cv = np.sum(dm * (qc - xm) ** 2, axis=-1)
                    bt = cv < best_c
                    best_c = np.where(bt, cv, best_c)
                    best_q = np.where(bt[:, :, None], qc.astype(np.int64), best_q)
                q_out[:, :, 5*km:5*km+5] = best_q
    return q_out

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

def box_polish(q_box, w_np, allowed_mask, deltas, sweeps=15):
    r, b, c = w_np.shape; n = r * b
    s_cur = it(q_box.reshape(n, 75))
    lo_t = it(lo_box.reshape(n, 75)); hi_t = it(hi_box.reshape(n, 75))
    W_t = arr(w_np); gram = W_t @ W_t.mT
    a2 = gram.diagonal(dim1=-1, dim2=-2).reshape(n, 1)
    ids = T.arange(n, device=D); nd = len(deltas); d_t = it(deltas)
    allow_t = T.as_tensor(allowed_mask, device=D).repeat_interleave(nd)
    def dot(a, b): return (a * b).sum(-1)
    tot = 0
    for _ in range(sweeps):
        u, v = step_variants(s_cur % 128, deltas)
        cand = (s_cur[:, :, None] + d_t).reshape(n, -1)
        oob = (cand < lo_t.repeat_interleave(nd, dim=1)) | (cand > hi_t.repeat_interleave(nd, dim=1))
        p = grid.packed(u).reshape(r, b, -1)
        x = W_t.mT @ p; y = x.reshape(-1, P)
        z_t = (W_t @ x).reshape(n, P); F = y.T @ y - G; fz = z_t @ F
        dv = v - u[:, None, :]
        def quadratic(a):
            m = (a / grid.S)[:, grid.index]
            return dot(dv @ m, v + u[:, None, :])
        dz = quadratic(z_t); dv2 = dot(dv, dv)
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
        proposal = sel[ids, idx]; d = d[ids, idx]
        order = best.argsort(); count = int((best < -1e-15).sum())
        if count == 0: break
        accepted = 0
        while count > 0:
            chosen = order[:count]
            dt = T.zeros_like(z_t); dt[chosen] = d[chosen]
            mid = z_t + 0.5 * (gram @ dt.reshape(r, b, P)).reshape(n, P)
            part = dt[chosen].T @ mid[chosen]; delta_m = part + part.T
            if float((delta_m * (2 * F + delta_m)).sum()) < -1e-15:
                q = proposal[chosen]
                s_cur[chosen, q // nd] = s_cur[chosen, q // nd] + d_t[q % nd]
                accepted = count; tot += count; break
            count //= 2
        if accepted == 0: break
    return s_cur.cpu().numpy().reshape(q_box.shape), tot

def run_diff_qat(name, b0_batches, b1_checks_dict, reg=2e-6, stages=14, steps_per_stage=80):
    ts0 = time.time()
    t_cur = t0_box.copy(); w_cur = w0.copy()
    print(f"\n=== [{name}] b0={len(b0_batches)*5} b1={sum(len(v) for v in b1_checks_dict.values())} ===", flush=True)
    # Anneal grid, b0, b1 barriers smoothly from weak to strong!
    # Keep a_b0 & a_b1 strong enough that angles slide into legal GF(2) cosets BEFORE hardening grid!
    for st in range(stages):
        ratio = (st + 1) / stages
        # Gentle start -> strong finish!
        a_grid = 0.02 * (2000.0 ** ratio)
        a_b0   = 0.05 * (3000.0 ** ratio)
        a_b1   = 0.08 * (4000.0 ** ratio)
        a_box  = 50.0 * (10.0 ** ratio)
        obj = DiffGF2Objective(G, t_cur, w_cur, e, b0_batches, b1_checks_dict,
                               a_grid, a_b0, a_b1, a_box, reg)
        t_cur, w_cur, iters, e2_c, pv = obj.fit(steps_per_stage)
        if st in (0, 3, 7, 10, stages - 1):
            # Also check exact snapped e2 at checkpoints!
            q_sn = snap_all_legal(t_cur, b0_batches, b1_checks_dict, obj.diag)
            e2_sn = exact(decode(q_sn * step, e), w_cur, G_np)
            max_dist = float(np.max(np.abs(t_cur / step - q_sn)))
            med_dist = float(np.median(np.abs(t_cur / step - q_sn)))
            print(f"  st={st:2d}/{stages} ({time.time()-ts0:5.1f}s) it={iters:2d} "
                  f"cont_e2={e2_c*1000:6.3f} snap_e2={e2_sn*1000:6.3f} mHa "
                  f"pen={pv:.2e} dist(med/max)={med_dist:.3f}/{max_dist:.2f}", flush=True)

    # Final exact snap + W refit + relation-preserving discrete polish!
    q_final = snap_all_legal(t_cur, b0_batches, b1_checks_dict, obj.diag)
    t_final = q_final * step
    free_none = np.zeros_like(t_final, dtype=bool)
    obj_w = DiffGF2Objective(G, t_final, w_cur, e, [], {}, 0, 0, 0, 0, reg, free_np=free_none)
    _, w_cur, _, _, _ = obj_w.fit(160)
    e2_snap_w = exact(decode(t_final, e), w_cur, G_np)

    allow_k0 = np.zeros(75, bool); allow_k0[:5] = True
    allow_all = np.ones(75, bool)
    for pc in range(4):
        q_final, a1 = box_polish(q_final, w_cur, allow_k0, [-1, 1], sweeps=15)
        q_final, a4 = box_polish(q_final, w_cur, allow_all, [-4, 4], sweeps=12)
        t_final = q_final * step
        obj_w = DiffGF2Objective(G, t_final, w_cur, e, [], {}, 0, 0, 0, 0, reg, free_np=free_none)
        _, w_cur, _, _, _ = obj_w.fit(120)
    e2_reg = exact(decode(t_final, e), w_cur, G_np)
    obj_w0 = DiffGF2Objective(G, t_final, w_cur, e, [], {}, 0, 0, 0, 0, 0.0, free_np=free_none)
    _, w_noreg, _, _, _ = obj_w0.fit(160)
    e2_noreg = exact(decode(t_final, e), w_noreg, G_np)

    # Verify exact GF(2) ranks!
    aw_mod = (q_final.reshape(-1, 15, 5) % 128)
    dlt = aw_mod.copy(); dlt[:, 1:, :] = aw_mod[:, 1:, :] ^ aw_mod[:, :-1, :]
    ranks = [gf2_rank_cols(dlt[:, k, :]) for k in range(15)]
    sum_r = sum(ranks)
    est_ccx = sum((252 if k == 0 else 250) if rk >= 28 else
                  (226 if rk == 24 else 222 if rk == 23 else 215 if rk == 22 else
                   209 if rk == 21 else 203 if rk == 20 else 79 + int(round(6.1 * rk)))
                  for k, rk in enumerate(ranks))
    est_score = 405 * 46.8621 * (6422 + 2 * est_ccx) / 1e6
    w_l1_r = 0.25 * (np.abs(w_cur).sum(1) ** 2).sum()
    w_l1_0 = 0.25 * (np.abs(w_noreg).sum(1) ** 2).sum()
    print(f"  >>> RESULT [{name}]: ranks={ranks} sum_r={sum_r} est_CCX={est_ccx} est_Score={est_score:.2f}M", flush=True)
    print(f"      e2_snap_w={e2_snap_w*1000:.4f} -> e2_reg={e2_reg*1000:.4f} (W_L1/4={w_l1_r:.2f}) | "
          f"e2_noreg={e2_noreg*1000:.4f} mHa (W_L1/4={w_l1_0:.2f}) ({time.time()-ts0:.1f}s)", flush=True)

    if e2_noreg < 0.022:
        np.savez(WAVE2 / f"diffqat_{name}.npz",
                 w=w_cur, w_noreg=w_noreg, t=t_final, q_box=q_final, edges=e,
                 ranks=np.array(ranks), b0_batches=np.array(b0_batches))
    return dict(name=name, sum_r=sum_r, ranks=ranks, est_ccx=est_ccx, est_score=est_score,
                e2_snap_w=float(e2_snap_w), e2_reg=float(e2_reg), e2_noreg=float(e2_noreg),
                w_l1_reg=float(w_l1_r), w_l1_0=float(w_l1_0))

# Construct target relation dictionaries extending base_b1 cleanly!
# Helper: extend existing checks for k to target count m
def extend_b1(k, target_m):
    cur = list(base_b1.get(k, []))
    # Add low-weight independent checks extending cur (preferring balanced 3-bit/2-bit checks)
    cands = [0b11111, 0b01111, 0b10101, 0b00111, 0b11001, 0b10011, 0b01011, 0b00011, 0b01100, 0b10000]
    for m in cands:
        if len(cur) >= target_m: break
        # check linear independence from cur
        x = m
        basis = []
        for c in cur:
            v = c
            for b in basis:
                if v ^ b < v: v ^= b
            if v: basis.append(v)
        for b in basis:
            if x ^ b < x: x ^= b
        if x:
            cur.append(m)
    return cur

results = []

# Test 1: Keep 50 b0 + add 10 new b1 on weakest coded batches (sum_r=375, -60 CCX -> ~3438 CCX)
b1_t1 = {k: extend_b1(k, m) for k, m in {2:1, 3:2, 4:2, 6:3, 8:3, 9:3, 10:3, 12:3, 13:3, 14:3}.items()}
results.append(run_diff_qat("b1_plus10_r375", base_b0, b1_t1, reg=2e-6, stages=14, steps_per_stage=70))

# Test 2: Keep 50 b0 + add 16 new b1 (sum_r=369, -96 CCX -> ~3402 CCX -> BEATS 251.51M!)
b1_t2 = {k: extend_b1(k, m) for k, m in {2:2, 3:3, 4:2, 6:3, 8:4, 9:3, 10:3, 12:4, 13:3, 14:4}.items()}
results.append(run_diff_qat("b1_plus16_r369", base_b0, b1_t2, reg=2e-6, stages=14, steps_per_stage=70))

# Test 3: Merge k=11->7 (55 b0) + 22 b1 (sum_r=373 -> -76 CCX + 11->coded -28 = ~3405 CCX -> BEATS 251.51M!)
b0_t3 = sorted(base_b0 + [11])
b1_t3 = {k: extend_b1(k, m) for k, m in {2:1, 3:2, 4:1, 6:2, 8:3, 9:3, 10:2, 11:2, 12:3, 13:3, 14:3}.items()}
results.append(run_diff_qat("merge11_r370", b0_t3, b1_t3, reg=2e-6, stages=14, steps_per_stage=70))

# Test 4: Merge k=7,11->5 (60 b0) + 30 b1 (sum_r=360 -> ~3340 CCX -> ~248.7M!)
b0_t4 = sorted(base_b0 + [7, 11])
b1_t4 = {k: extend_b1(k, m) for k, m in {2:1, 3:2, 4:2, 6:2, 7:2, 8:3, 9:3, 10:3, 11:3, 12:3, 13:3, 14:3}.items()}
results.append(run_diff_qat("merge7_11_r360", b0_t4, b1_t4, reg=2e-6, stages=14, steps_per_stage=70))

(WAVE2 / "diffqat_sweep1.json").write_text(json.dumps(results, indent=2) + "\n")
print("\nALL DONE!", flush=True)
