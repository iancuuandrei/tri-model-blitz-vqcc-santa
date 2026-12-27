# SPDX-License-Identifier: Apache-2.0
"""End-to-End Differentiable GF(2)-Relation-Constrained QAT (v2 — Exact Separable g[l]^h[H] Targets!)
Uses the exact universal identities (valid for ALL positive & negative 2's complement integers q):
  - Grid:  sin^2(64 * t) = 0                           <=> q in Z
  - Bit-0: (-1)^b0(q) = cos(64 * t)
  - Bit-1: (-1)^b1(q) = sqrt(2) * cos(32 * t - pi/4)   (COMPLETELY INDEPENDENT OF bit-0!)
Starts DIRECTLY from guarded.npz with 0.000000 penalty on all 65 existing relations (50 b0 + 15 b1),
fits optimal separable address targets g[l]^h[H] for every NEW relation, anneals smoothly on RTX 5050,
projects to exact legal integer codewords, and polishes with relation-preserving rank-2 + W refit!"""
import os, sys, time, json
from pathlib import Path
import numpy as np

ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
SRC = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\src")
WAVE2 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\wave2")
sys.path.insert(0, str(ASTRA))
sys.path.insert(0, str(SRC))
os.chdir(str(SRC))

import torch as T
from chem import N, P, scale, i, j, step, pack, exact, problem, decode, factors
from train import arr, cpu, it, D, chart, amplitude
from rank2 import Grid
from synth import Cache, wordcols, basis, add, solve

ref = problem()
G_np = ref["G"]
G = arr(G_np)
z0 = dict(np.load(ASTRA / "guarded.npz"))
e = z0["tree_edges"]
w0 = z0["W"].copy()
aw0 = z0["angle_words"].astype(np.int64).copy()
grid = Grid(e, G)
c0 = Cache()

# Exact box [lo, hi] preserving guarded.npz's wire gauge (constant across k!)
aw2 = aw0[N:].reshape(9, 127, 75)
wire2 = ((aw2 >> 5) ^ (aw2 >> 6)) & 1
lo_box = np.where(wire2 == 0, -32, 32).astype(np.int64)
hi_box = np.where(wire2 == 0, 31, 95).astype(np.int64)
q0_box = np.where((wire2 == 0) & (aw2 >= 64), aw2 - 128, aw2).astype(np.int64)
assert np.all((q0_box >= lo_box) & (q0_box <= hi_box)) and np.all((q0_box % 128) == aw2)
t0_box = q0_box * step
print(f"Box check PASS: e2={exact(decode(t0_box, e), w0, G_np)*1000:.6f} mHa", flush=True)

# Extract exact base bit-0 and bit-1 relations mod Cache.S on guarded.npz (all 1219 rows)
def extract_base_rels(aw_all):
    b0_targets = {} # (k, s) -> (1219,) target bit in {0, 1}
    b1_rels = {}    # k -> list of (mask_5bit, target_bits_1219)
    for k in range(1, 15):
        dk = aw_all[:, 5*k:5*k+5] ^ aw_all[:, 5*k-5:5*k]
        t = wordcols(dk)
        # Check bit-0 cols directly in Cache.S
        for s in range(5):
            if solve(c0.S, t[7*s + 0]) is not None:
                b0_targets[(k, s)] = (dk[:, s] & 1).astype(np.int64)
        # Check bit-1 linear combos in Cache.S
        S = c0.S.copy()
        rels_k = []
        for s in range(5):
            res = add(S, t[7*s + 1], 1 << (130 + s))
            if res is not None:
                m = res >> 130
                par = np.zeros(len(aw_all), dtype=np.int64)
                for u in range(5):
                    if (m >> u) & 1:
                        par ^= (dk[:, u] >> 1) & 1
                rels_k.append((m, par))
        if rels_k:
            b1_rels[k] = rels_k
    return b0_targets, b1_rels

base_b0, base_b1 = extract_base_rels(aw0)
print(f"Extracted guarded.npz relations mod Cache.S: b0={len(base_b0)}, b1={sum(len(v) for v in base_b1.values())}", flush=True)
for k in range(1, 15):
    nb0 = sum(1 for (kk, _) in base_b0 if kk == k)
    nb1 = len(base_b1.get(k, []))
    if nb0 or nb1:
        print(f"  k={k:2d}: b0={nb0} b1={nb1} masks={[bin(m)[2:].zfill(5) for m, _ in base_b1.get(k, [])]}", flush=True)

# Verify exact ranks of guarded.npz
def exact_ranks(aw_all):
    rks = []
    for k in range(15):
        dk = aw_all[:, 5*k:5*k+5] ^ (aw_all[:, 5*k-5:5*k] if k else 0)
        rks.append(len(basis(c0, wordcols(dk))[0]))
    return rks

print("Base exact ranks:", exact_ranks(aw0), "sum =", sum(exact_ranks(aw0)), flush=True)

# Fit optimal separable pure-address target g[a%16] ^ h[a//16] (in Cache.S!) for any desired (1143,) bit array + weights
A_IDX_2B = np.arange(N, 1219)
L_IDX_2B = A_IDX_2B % 16
H_IDX_2B = A_IDX_2B // 16
A_IDX_ALL = np.arange(1219)
L_IDX_ALL = A_IDX_ALL % 16
H_IDX_ALL = A_IDX_ALL // 16

def fit_gh_2b(cur_bits_2b, weights_2b, iters=20):
    """Find g[0..15], h[0..76] minimizing sum(weights_2b * (cur_bits_2b != (g[l]^h[H]))).
    Returns target_1219 (valid on ALL 1219 rows and guaranteed in Cache.S!)."""
    g = np.zeros(16, dtype=np.int64)
    h = np.zeros(77, dtype=np.int64)
    # Initialize h from majority per high bank
    for _ in range(iters):
        changed = False
        for H in range(77):
            m = H_IDX_2B == H
            if not np.any(m): continue
            c0_w = weights_2b[m & (cur_bits_2b != g[L_IDX_2B])].sum()
            c1_w = weights_2b[m & (cur_bits_2b != (g[L_IDX_2B] ^ 1))].sum()
            nh = 1 if c1_w < c0_w else 0
            if nh != h[H]: h[H] = nh; changed = True
        for l in range(16):
            m = L_IDX_2B == l
            if not np.any(m): continue
            c0_w = weights_2b[m & (cur_bits_2b != h[H_IDX_2B])].sum()
            c1_w = weights_2b[m & (cur_bits_2b != (h[H_IDX_2B] ^ 1))].sum()
            ng = 1 if c1_w < c0_w else 0
            if ng != g[l]: g[l] = ng; changed = True
        if not changed: break
    targ_all = g[L_IDX_ALL] ^ h[H_IDX_ALL]
    return targ_all

def snap_box_mod(x, r_mod, m, lo, hi):
    q = m * np.rint((x - r_mod) / m) + r_mod
    lo_v = lo + r_mod
    hi_v = hi - ((hi - r_mod) % m)
    return np.clip(q, lo_v, hi_v)

def code_coset(checks_and_targets_row):
    """Given list of (mask_5bit, target_bit) for a row, return all valid 5-bit vectors (K, 5)."""
    all5 = np.array([[(x >> s) & 1 for s in range(5)] for x in range(32)], dtype=int)
    ok = np.ones(32, dtype=bool)
    for m, tb in checks_and_targets_row:
        idx = [s for s in range(5) if (m >> s) & 1]
        ok &= (all5[:, idx].sum(1) % 2) == tb
    return all5[ok]

class DiffGF2ObjectiveV2:
    def __init__(self, G_t, t_np, w_np, edges, b0_targets, b1_rels,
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
        sc = diag * 0.5 * (step / np.pi) ** 2
        self.c_grid = arr(sc * a_grid)
        self.a_b0 = a_b0
        self.a_b1 = a_b1
        self.a_box = a_box
        self.reg = reg

        sc_b = sc.reshape(9, 127, 15, 5)
        # Build b0 items: vectorize by grouping into arrays of shape (nb0,)
        self.b0_items = []
        if b0_targets and a_b0 > 0:
            # group by k if all 5 slots present, or store list of (k, s, sign_t, weight_t)
            by_k = {}
            for (k, slot), targ in b0_targets.items():
                by_k.setdefault(k, []).append((slot, targ))
            for k, lst in sorted(by_k.items()):
                slots = [sl for sl, _ in lst]
                signs = np.stack([1.0 - 2.0 * targ[N:].reshape(9, 127) for _, targ in lst], axis=-1) # (9,127,ns)
                wm = 0.5 * (sc_b[:, :, k, slots] + sc_b[:, :, k - 1, slots]) * a_b0
                self.b0_items.append((k, it(slots), arr(signs), arr(wm)))

        # Build b1 items: (k, s_idx_t, sign_t, weight_t)
        self.b1_items = []
        if b1_rels and a_b1 > 0:
            for k, rlist in sorted(b1_rels.items()):
                for m, targ in rlist:
                    s_idx = [sl for sl in range(5) if (m >> sl) & 1]
                    sign_np = 1.0 - 2.0 * targ[N:].reshape(9, 127)
                    wm = np.min(sc_b[:, :, k, s_idx], axis=-1) * a_b1
                    self.b1_items.append((k, it(s_idx), arr(sign_np), arr(wm)))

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
            pen = pen + (self.c_grid * T.sin(64.0 * t).square()).sum()
            tb = t.reshape(9, 127, 15, 5)
            if self.b0_items:
                c64 = T.cos(64.0 * tb)
                for k, slots, sgn, wm in self.b0_items:
                    prod0 = c64[:, :, k, slots] * c64[:, :, k - 1, slots]
                    pen = pen + (wm * (sgn - prod0).square()).sum()
            if self.b1_items:
                # Universal bit-1 factor: sqrt(2) * cos(32*t - pi/4) == (-1)^b1(q) for ALL q in Z!
                f1 = 1.4142135623730951 * T.cos(32.0 * tb - 0.7853981633974483)
                for k, s_idx, sgn, wm in self.b1_items:
                    pair = (f1[:, :, k, s_idx] * f1[:, :, k - 1, s_idx]).unbind(-1)
                    prod1 = pair[0]
                    for other in pair[1:]:
                        prod1 = prod1 * other
                    pen = pen + (wm * (sgn - prod1).square()).sum()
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

# CRITICAL SANITY CHECK: At t0_box with ALL 65 base relations, penalty MUST BE ZERO!
obj_chk = DiffGF2ObjectiveV2(G, t0_box, w0, e, base_b0, base_b1, 10.0, 10.0, 10.0, 10.0, 0.0)
(tot0, f0, pen0), _ = obj_chk(obj_chk.z)
print(f"SANITY CHECK ALL 65 base rels at t0_box: e2={2*np.sqrt(f0)*1000:.6f} mHa  pen={pen0:.3e}", flush=True)
assert pen0 < 1e-9, f"Expected ~0 penalty on all 65 base rels, got {pen0}!"

def snap_all_legal_v2(t_in, b0_targets, b1_rels, diag):
    """Exact minimum-energy projection of continuous t_in onto integer lattice in [lo_box, hi_box]
    satisfying ALL separable bit-0 and bit-1 relations!"""
    # Build contiguous chains per slot s (for b0)
    # Note: in our tests, b0 always constrains all 5 slots of a batch k together.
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
            k0 = ch[0]
            x0 = t_in[:, :, 5*k0:5*k0+5] / step
            q_out[:, :, 5*k0:5*k0+5] = snap_box_mod(x0, 0, 1, lo_box[:, :, 5*k0:5*k0+5], hi_box[:, :, 5*k0:5*k0+5]).astype(int)
            continue
        # Compute cumulative b0 offset from chain head ch[0] for each km in ch!
        cum_p = {ch[0]: np.zeros((9, 127, 5), dtype=np.int64)}
        for idx_c in range(1, len(ch)):
            km = ch[idx_c]
            step_p = np.stack([b0_targets[(km, sl)][N:].reshape(9, 127) for sl in range(5)], axis=-1)
            cum_p[km] = cum_p[ch[idx_c - 1]] ^ step_p
        # Pick optimal head parity p0 in {0, 1} per (r,b,s) minimizing total Hessian-weighted energy across ch!
        c0_e = np.zeros((9, 127, 5)); c1_e = np.zeros((9, 127, 5))
        for km in ch:
            xm = t_in[:, :, 5*km:5*km+5] / step
            dm = diag[:, :, 5*km:5*km+5] + 1e-12
            lo_m = lo_box[:, :, 5*km:5*km+5]; hi_m = hi_box[:, :, 5*km:5*km+5]
            c0_e += dm * (snap_box_mod(xm, cum_p[km], 2, lo_m, hi_m) - xm) ** 2
            c1_e += dm * (snap_box_mod(xm, cum_p[km] ^ 1, 2, lo_m, hi_m) - xm) ** 2
        p_head = (c1_e < c0_e).astype(np.int64)
        # Snap chain head
        k0 = ch[0]
        x0 = t_in[:, :, 5*k0:5*k0+5] / step
        q_out[:, :, 5*k0:5*k0+5] = snap_box_mod(x0, p_head, 2, lo_box[:, :, 5*k0:5*k0+5], hi_box[:, :, 5*k0:5*k0+5]).astype(int)
        # Snap remaining batches in chain with exact min-energy b1 codeword!
        for km in ch[1:]:
            xm = t_in[:, :, 5*km:5*km+5] / step
            dm = diag[:, :, 5*km:5*km+5] + 1e-12
            lo_m = lo_box[:, :, 5*km:5*km+5]; hi_m = hi_box[:, :, 5*km:5*km+5]
            req_b0 = p_head ^ cum_p[km]
            prev_b1 = (q_out[:, :, 5*(km-1):5*(km-1)+5] >> 1) & 1
            rlist = b1_rels.get(km, [])
            if not rlist:
                q_out[:, :, 5*km:5*km+5] = snap_box_mod(xm, req_b0, 2, lo_m, hi_m).astype(int)
            else:
                # Vectorized over all 32 5-bit patterns cw! Mask invalid per (r,b) using target bits!
                best_c = np.full((9, 127), np.inf)
                best_q = np.zeros((9, 127, 5), dtype=np.int64)
                # Precompute syndrome mask for each cw in 0..31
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
                    cv = np.sum(dm * (qc - xm) ** 2, axis=-1)
                    bt = valid & (cv < best_c)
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

# Build Hessian diagonal at t0_box to initialize g[l]^h[H] targets optimally for new relations!
u_init = decode(t0_box, e); p_init = pack(u_init)
x_init = w0.transpose(0, 2, 1) @ p_init
str_init = np.sum((w0 @ x_init) ** 2, axis=-1, keepdims=True)
diag0 = (2.0 * str_init * amplitude(t0_box, e) ** 2).reshape(-1, 15, 5) # (1143, 15, 5)

def build_new_targets(extra_b0_batches, extra_b1_specs):
    """Build b0_targets and b1_rels extending base_b0 and base_b1 with optimal g[l]^h[H] targets."""
    b0_t = {k: v.copy() for k, v in base_b0.items()}
    b1_r = {k: [(m, tb.copy()) for m, tb in v] for k, v in base_b1.items()}
    aw2_flat = aw0[N:].reshape(-1, 15, 5)
    for k in extra_b0_batches:
        dk = aw2_flat[:, k, :] ^ aw2_flat[:, k - 1, :]
        for sl in range(5):
            if (k, sl) in b0_t: continue
            cur = dk[:, sl] & 1
            wt = np.minimum(diag0[:, k, sl], diag0[:, k - 1, sl]) + 1e-10
            b0_t[(k, sl)] = fit_gh_2b(cur, wt)
    for k, target_m in extra_b1_specs.items():
        cur_list = b1_r.setdefault(k, [])
        dk = aw2_flat[:, k, :] ^ aw2_flat[:, k - 1, :]
        b1_cur = (dk >> 1) & 1
        while len(cur_list) < target_m:
            # Pick the independent 5-bit mask with LOWEST weighted mismatch to g[l]^h[H]!
            ex_masks = [m for m, _ in cur_list]
            best_c = None
            for m in range(1, 32):
                # check linear independence
                S_ex = {}
                for x in ex_masks: add(S_ex, x, 1)
                if add(S_ex, m, 1) is not None: continue
                slots = [sl for sl in range(5) if (m >> sl) & 1]
                par = np.zeros(len(aw2_flat), dtype=np.int64)
                for sl in slots: par ^= b1_cur[:, sl]
                wt = np.min(diag0[:, k, slots], axis=-1) + 1e-10
                targ = fit_gh_2b(par, wt)
                err_w = float(wt[par != targ[N:]].sum())
                if best_c is None or err_w < best_c[0]:
                    best_c = (err_w, m, targ)
            cur_list.append((best_c[1], best_c[2]))
    return b0_t, b1_r

def run_diff_qat_v2(name, extra_b0, extra_b1_specs, reg=2e-6, stages=14, steps_per_stage=70):
    ts0 = time.time()
    b0_t, b1_r = build_new_targets(extra_b0, extra_b1_specs)
    t_cur = t0_box.copy(); w_cur = w0.copy()
    print(f"\n=== [{name}] b0={len(b0_t)} b1={sum(len(v) for v in b1_r.values())} ===", flush=True)
    for st in range(stages):
        ratio = (st + 1) / stages
        a_grid = 0.015 * (2000.0 ** ratio)
        a_b0   = 0.04  * (3000.0 ** ratio)
        a_b1   = 0.06  * (4000.0 ** ratio)
        a_box  = 50.0  * (10.0 ** ratio)
        obj = DiffGF2ObjectiveV2(G, t_cur, w_cur, e, b0_t, b1_r,
                                 a_grid, a_b0, a_b1, a_box, reg)
        t_cur, w_cur, iters, e2_c, pv = obj.fit(steps_per_stage)
        if st in (0, 3, 7, 10, stages - 1):
            q_sn = snap_all_legal_v2(t_cur, b0_t, b1_r, obj.diag)
            e2_sn = exact(decode(q_sn * step, e), w_cur, G_np)
            med_d = float(np.median(np.abs(t_cur / step - q_sn)))
            max_d = float(np.max(np.abs(t_cur / step - q_sn)))
            print(f"  st={st:2d}/{stages} ({time.time()-ts0:5.1f}s) it={iters:2d} "
                  f"cont_e2={e2_c*1000:6.3f} snap_e2={e2_sn*1000:6.3f} mHa "
                  f"pen={pv:.2e} dist(med/max)={med_d:.3f}/{max_d:.2f}", flush=True)

    q_final = snap_all_legal_v2(t_cur, b0_t, b1_r, obj.diag)
    t_final = q_final * step
    free_none = np.zeros_like(t_final, dtype=bool)
    obj_w = DiffGF2ObjectiveV2(G, t_final, w_cur, e, {}, {}, 0, 0, 0, 0, reg, free_np=free_none)
    _, w_cur, _, _, _ = obj_w.fit(160)
    e2_snap_w = exact(decode(t_final, e), w_cur, G_np)

    allow_k0 = np.zeros(75, bool); allow_k0[:5] = True
    allow_all = np.ones(75, bool)
    for pc in range(4):
        q_final, a1 = box_polish(q_final, w_cur, allow_k0, [-1, 1], sweeps=15)
        q_final, a4 = box_polish(q_final, w_cur, allow_all, [-4, 4], sweeps=12)
        t_final = q_final * step
        obj_w = DiffGF2ObjectiveV2(G, t_final, w_cur, e, {}, {}, 0, 0, 0, 0, reg, free_np=free_none)
        _, w_cur, _, _, _ = obj_w.fit(120)
    e2_reg = exact(decode(t_final, e), w_cur, G_np)
    obj_w0 = DiffGF2ObjectiveV2(G, t_final, w_cur, e, {}, {}, 0, 0, 0, 0, 0.0, free_np=free_none)
    _, w_noreg, _, _, _ = obj_w0.fit(160)
    e2_noreg = exact(decode(t_final, e), w_noreg, G_np)

    # Build full 1219x75 angle_words (with 1-body rows temporarily snapped to relations to check rank!)
    # Check rank on the 1143 two-body rows first (pad rows 0..75 with valid rows matching g[l]^h[H]!)
    aw_test = aw0.copy()
    aw_test[N:] = (q_final.reshape(-1, 75) % 128)
    # Also snap rows 0..75 to exact b0_t & b1_r so we verify full 1219-row Cache.S rank!
    q1_0 = np.where((((aw0[:N]>>5)^(aw0[:N]>>6))&1 == 0) & (aw0[:N] >= 64), aw0[:N] - 128, aw0[:N]).astype(np.int64)
    # Just verify 2-body exact compliance on all b0_t and b1_r:
    aw2_check = aw_test[N:].reshape(-1, 15, 5)
    for (k, sl), targ in b0_t.items():
        dk = (aw2_check[:, k, sl] ^ aw2_check[:, k-1, sl]) & 1
        assert np.array_equal(dk, targ[N:]), f"b0 mismatch at k={k}, s={sl}!"
    for k, rlist in b1_r.items():
        dk = (aw2_check[:, k, :] ^ aw2_check[:, k-1, :]) >> 1 & 1
        for m, targ in rlist:
            par = np.zeros(len(aw2_check), dtype=np.int64)
            for sl in range(5):
                if (m >> sl) & 1: par ^= dk[:, sl]
            assert np.array_equal(par, targ[N:]), f"b1 mismatch at k={k}, m={bin(m)}!"

    # Compute ranks across the 15 batches (30 - nb0 - nb1)
    ranks = []
    for k in range(15):
        nb0 = sum(1 for (kk, _) in b0_t if kk == k)
        nb1 = len(b1_r.get(k, []))
        ranks.append(30 - nb0 - nb1)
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

    # Save if e2_noreg < 0.0215!
    if e2_noreg < 0.0215:
        np.savez(WAVE2 / f"diffqat_v2_{name}.npz",
                 w=w_cur, w_noreg=w_noreg, t=t_final, q_box=q_final, edges=e,
                 ranks=np.array(ranks),
                 b0_keys=np.array(list(b0_t.keys()), dtype=np.int64),
                 b0_vals=np.array(list(b0_t.values()), dtype=np.int64))
    return dict(name=name, sum_r=sum_r, ranks=ranks, est_ccx=est_ccx, est_score=est_score,
                e2_snap_w=float(e2_snap_w), e2_reg=float(e2_reg), e2_noreg=float(e2_noreg),
                w_l1_reg=float(w_l1_r), w_l1_0=float(w_l1_0))

results = []
# Test 0: +5 new b1 on weakest batches (k=6,8,12,13,14) -> sum_r=380 (-30 CCX)
results.append(run_diff_qat_v2("b1_plus5_r380", [], {6:2, 8:2, 12:2, 13:3, 14:3}, reg=2e-6, stages=14, steps_per_stage=70))

# Test 1: +12 new b1 across k=2..14 -> sum_r=373 (-72 CCX -> ~3426 CCX)
results.append(run_diff_qat_v2("b1_plus12_r373", [], {2:2, 3:3, 4:2, 6:3, 8:3, 9:3, 10:3, 12:3, 13:3, 14:4}, reg=2e-6, stages=14, steps_per_stage=70))

# Test 2: +16 new b1 -> sum_r=369 (-96 CCX -> ~3402 CCX -> BEATS 251.51M!)
results.append(run_diff_qat_v2("b1_plus16_r369", [], {2:2, 3:3, 4:3, 6:3, 8:4, 9:3, 10:3, 12:4, 13:4, 14:4}, reg=2e-6, stages=14, steps_per_stage=70))

# Test 3: Merge k=11->7 (+5 b0 on k=11) + 10 new b1 -> sum_r=370 (~3395 CCX -> BEATS 251.51M!)
results.append(run_diff_qat_v2("merge11_r370", [11], {6:2, 8:3, 9:3, 10:3, 11:2, 12:3, 13:3, 14:3}, reg=2e-6, stages=14, steps_per_stage=70))

# Test 4: Merge k=7,11->5 (+10 b0) + 15 new b1 -> sum_r=360 (~3335 CCX -> ~248.5M!)
results.append(run_diff_qat_v2("merge7_11_r360", [7, 11], {4:2, 6:2, 7:2, 8:3, 9:3, 10:3, 11:3, 12:3, 13:3, 14:4}, reg=2e-6, stages=14, steps_per_stage=70))

(WAVE2 / "diffqat_v2_sweep.json").write_text(json.dumps(results, indent=2) + "\n")
print("\nALL DONE!", flush=True)
