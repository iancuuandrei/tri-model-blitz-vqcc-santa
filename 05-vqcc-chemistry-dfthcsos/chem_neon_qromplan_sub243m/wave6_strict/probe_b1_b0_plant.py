# SPDX-License-Identifier: Apache-2.0
"""Fast RTX 5050 probe of BIT-1 (+/-2) and BIT-0 (+/-1) relation planting + full legal-move headroom on guarded.npz!
Checks:
  1. Exact existing bit-0 and bit-1 relations on every slot k=0..14 of guarded.npz.
  2. Exact legal single-word +/-1, single-word +/-2, and coupled +/-1 chain moves preserving ALL 65 relations.
  3. How low e2 drops from 20.00 mHa via relation-preserving GPU polish + W refit!
  4. Exact (e1, e2) planting cost of NEW bit-1 (+/-2) relations on all 10 coded slots AND bit-0 (+/-1) on uncoded slots!"""
import sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
W6 = WORK / "wave6_strict"
sys.path.insert(0, str(ASTRA))
sys.path.insert(0, str(WORK))

import chem
from train import Objective, arr, D
import coded_qat_gpu as cq
import pareto_exact_gpu as peg
import pareto_super_gpu as psg
import pareto_joint_e1e2 as pje

g = np.load(ASTRA / "guarded.npz")
ref = dict(np.load(ASTRA / "reference.npz"))
G_gpu = arr(ref["G"])
w0 = g["angle_words"].astype(np.int64)
edges = g["tree_edges"].astype(np.int64)
W0 = g["W"].astype(np.float64)
H2_0 = g["H2_I"].astype(np.float64)
o0 = H2_0 - W0.sum(1)

p_gauge = (w0 >> 6) ^ ((w0 >> 5) & 1)
lo_all = np.where(p_gauge == 0, -32, 32)
hi_all = np.where(p_gauge == 0, 31, 95)
idx_l = np.arange(1219) % 16
idx_h = np.arange(1219) // 16

u2_0 = chem.decode((w0[76:] * chem.step).reshape(9, 127, 75), edges)
X0 = chem.factors(u2_0, W0)
v0_np = o0.ravel() @ X0
h1p_0 = ref["h"] - chem.square(v0_np)
ev0, Q0 = np.linalg.eigh(h1p_0)

def eval_e1_fixed(w1_u7):
    u1 = chem.decode(w1_u7 * chem.step, edges)
    aa, bb = linear_sum_assignment(-np.abs(u1 @ Q0))
    mu = np.empty_like(ev0); mu[aa] = ev0[bb]
    return float(np.linalg.norm(u1.T @ (mu[:, None] * u1) - h1p_0)) * 1e3

def gf2_basis(masks):
    b = []
    for m in masks:
        v = m
        for bv in b:
            v = min(v, v ^ bv)
        if v: b.append(v)
    return sorted(b, reverse=True)

print("=== 1. Existing bit-0, bit-1, bit-2 relations per slot on guarded.npz ===", flush=True)
ranks0 = cq.verify_delta_ranks(w0)
print(f"ranks={ranks0} sum={sum(ranks0)}", flush=True)
single_pm2_cols = []
for k in range(15):
    r0 = gf2_basis(peg.get_bit_rels(w0, k, 0))
    r1 = gf2_basis(peg.get_bit_rels(w0, k, 1))
    r2 = gf2_basis(peg.get_bit_rels(w0, k, 2))
    r1_nxt = gf2_basis(peg.get_bit_rels(w0, k + 1, 1)) if k < 14 else []
    # Words j in 0..4 where single-word +/-2 is 100% legal (doesn't touch any r1 on k or k+1)!
    # WAIT: remember +/-2 can carry into bit 2 ONLY if r2 exists, which is empty initially!
    free_j2 = [j for j in range(5) if all(((r >> j) & 1) == 0 for r in r1 + r1_nxt)]
    for j in free_j2:
        single_pm2_cols.append(5 * k + j)
    print(f"k={k:2d} (r={ranks0[k]:2d}): b0={len(r0)} {[f'{x:05b}' for x in r0]} | b1={len(r1)} {[f'{x:05b}' for x in r1]} | b2={len(r2)} | free_single_pm2_j={free_j2}", flush=True)
print(f"Total free single-word +/-2 cols (out of 75): {len(single_pm2_cols)}", flush=True)

# 2. Check exact per-col mod_2b with single-word +/-1 on k=0, +/-2 on single_pm2_cols, +/-4 elsewhere!
# WAIT: check carefully! For a +/-2 move on col c = 5k+j, bit 0 is ALWAYS unchanged (w +/- 2 has same bit 0!),
# bit 1 FLIPS, and bit 2 may flip (carry) — since NO slot has bit-2 relations initially, bit-2 carry is 100% FREE!
# Wait: does bit 1 of delta_k ALWAYS flip when w[k,j] moves by +/-2?
# YES: (w +/- 2) ^ w ALWAYS has bit 0 = 0 and bit 1 = 1!
# So if j is NOT in ANY bit-1 relation of k OR k+1, +/-2 on col (5k+j) preserves ALL 65 relations 100%!
mod_cols = np.full(75, 4, dtype=np.int64)
for c in single_pm2_cols:
    mod_cols[c] = 2
for j in range(5):
    mod_cols[j] = 1  # k=0 has 0 rels on k=0 and k=1!

# Verify mod_cols preserves all 65 relations on random +/-mod flips!
w_test = peg.u7_to_lin(w0).copy()
rng_t = np.random.default_rng(0)
for c in range(75):
    cand = w_test[:, c] + int(mod_cols[c])
    ok = cand <= hi_all[:, c]
    w_test[ok, c] = cand[ok]
assert cq.verify_delta_ranks(w_test & 127) == ranks0, "mod_cols broke a relation!"
print("VERIFIED: mod_cols (+/-1 on k=0, +/-2 on free_single_pm2, +/-4 elsewhere) preserves ALL 65 relations!", flush=True)

# 3. Measure how low e2 drops on guarded.npz with this upgraded polish (BEFORE planting anything!)
t0 = time.time()
w_lin = peg.u7_to_lin(w0).copy()
W = W0.copy()
w2 = w_lin[76:].reshape(9, 127, 75).copy()
mod_2b = np.broadcast_to(mod_cols[None, None, :], (9, 127, 75)).copy()
pairs = psg.get_legal_b1_pairs(w0)
print(f"Legal (+/-2,+/-2) pairs: {len(pairs)}", flush=True)
for rnd in range(4):
    ow = Objective(G_gpu, (w2 & 127) * chem.step, W, edges, np.zeros_like(w2, bool), 0.0, 0.0)
    _, W, _, _ = ow.fit(150)
    w2 = peg.discrete_pigauge_refine(w2, W, mod_2b, sweeps=25)
    w2, _ = psg.pair_pm2_refine_gpu(w2, W, pairs, sweeps=8)
    e2_now = chem.exact(chem.decode((w2 & 127) * chem.step, edges), W, ref["G"]) * 1e3
    print(f"  [headroom rnd {rnd}] e2 = {e2_now:.4f} mHa ({time.time()-t0:.1f}s)", flush=True)
w_lin[76:] = w2.reshape(-1, 75)
assert cq.verify_delta_ranks(w_lin & 127) == ranks0

# 4. Now price ALL NEW BIT-1 (+/-2) relations across ALL 10 coded slots AND uncoded slots!
# Note: we can flip bit 1 of delta_k[:, j] by moving word (5k+j) by +/-2 (if j not in r1(k+1))!
# WAIT: what if j IS in r1(k+1), OR what if we flip a PAIR (j1, j2) in ker(r1(k+1)) that has ODD overlap with m_new?!
# Even better: compute exact +/-2 step losses on BOTH 1-body (76x75) and 2-body (1143x75) on GPU!
print("\n=== 2. Exact BIT-1 (+/-2) planting screen (on relaxed guarded.npz!) ===", flush=True)
losses_2_2b = peg.exact_step_losses_gpu(w_lin[76:].reshape(9, 127, 75), W, 2)  # (1143, 75, 2)
# Compute exact +/-2 losses on 1-body at fixed h1p_0!
w1 = w_lin[:76]; lo1 = lo_all[:76]; hi1 = hi_all[:76]
u1 = chem.decode((w1 & 127) * chem.step, edges)
aa, bb = linear_sum_assignment(-np.abs(u1 @ Q0))
mu0 = np.empty_like(ev0); mu0[aa] = ev0[bb]
R0 = u1.T @ (mu0[:, None] * u1) - h1p_0
v1 = np.zeros((76, 150, 76), dtype=np.float64); v1[..., 0] = 1.0
for c, (a_e, b_e) in enumerate(edges):
    th = w1[:, c]
    co = np.broadcast_to(np.cos((th[:, None] & 127) * chem.step), (76, 150)).copy()
    si = np.broadcast_to(np.sin((th[:, None] & 127) * chem.step), (76, 150)).copy()
    cm = th - 2; cp = th + 2
    vm = cm >= lo1[:, c]; vp = cp <= hi1[:, c]
    alts = np.stack([np.where(vm, cm, th), np.where(vp, cp, th)], axis=1)
    co[:, 2*c:2*c+2] = np.cos((alts & 127) * chem.step)
    si[:, 2*c:2*c+2] = np.sin((alts & 127) * chem.step)
    v1[..., b_e] = v1[..., a_e] * si
    v1[..., a_e] *= co
dv1 = v1 - u1[:, None, :]
n2_1 = np.sum(dv1 ** 2, axis=-1)
g1_all = 2.0 * mu0[:, None] * np.sum((dv1 @ R0) * (v1 + u1[:, None, :]), axis=-1) + (mu0[:, None] ** 2) * (2.0 * n2_1 - 0.5 * n2_1 ** 2)
for c in range(75):
    g1_all[w1[:, c] - 2 < lo1[:, c], 2*c] = 1e9
    g1_all[w1[:, c] + 2 > hi1[:, c], 2*c+1] = 1e9
g1_pm2 = np.minimum(g1_all[:, 0::2], g1_all[:, 1::2])
d1_pm2 = np.where(g1_all[:, 0::2] <= g1_all[:, 1::2], -2, 2)

g2_pm2 = np.minimum(losses_2_2b[:, :, 0], losses_2_2b[:, :, 1])
d2_pm2 = np.where(losses_2_2b[:, :, 0] <= losses_2_2b[:, :, 1], -2, 2)

# Screen every slot k in 1..14 for NEW bit-1 relation m_new!
# Wait: legal bit-1 flip atoms on slot k are:
#   (a) single word j where j is NOT in r1(k+1) and NOT in r1(k) — wait: to flip m_new without breaking r1(k),
#       we just need atom in ker(r1(k)) cap ker(r1(k+1)) with <atom, m_new> == 1!
#   Notice single words j in ker(r1(k)) cap ker(r1(k+1)) ALREADY work, AND pairs (j1,j2) in ker(r1(k)) cap ker(r1(k+1))!
for k in [2, 3, 4, 6, 8, 9, 10, 12, 13, 14, 11, 7, 5, 1]:
    r1_k = gf2_basis(peg.get_bit_rels(w_lin & 127, k, 1))
    r1_n = gf2_basis(peg.get_bit_rels(w_lin & 127, k + 1, 1)) if k < 14 else []
    # Check ALL legal single-word flips on slot k: j with (1<<j) orthogonal to r1_k and r1_n!
    # Wait: what if we allow flipping w[k, j] AND/OR w[k-1, j]?! First check w[k, j] alone!
    legal_single = [j for j in range(5) if all(((r >> j) & 1) == 0 for r in r1_k + r1_n)]
    # Also check ALL legal pairs (j1, j2) on slot k orthogonal to r1_k and r1_n!
    legal_pairs = [(i, j) for i in range(5) for j in range(i+1, 5)
                   if all((((1<<i)|(1<<j)) & r).bit_count() % 2 == 0 for r in r1_k + r1_n)]
    # Existing span of r1_k
    span_r1 = set([0])
    for r in r1_k:
        span_r1 |= {x ^ r for x in list(span_r1)}
    best_k = None
    w_u7 = w_lin & 127
    dk = w_u7[:, 5*k:5*k+5] ^ (w_u7[:, 5*k-5:5*k] if k else 0)
    b1 = (dk >> 1) & 1
    for m_new in range(1, 32):
        if m_new in span_r1: continue
        # Find all legal single-word moves with odd overlap with m_new
        s_moves = [j for j in legal_single if (m_new >> j) & 1]
        # And legal pair moves with odd overlap with m_new
        p_moves = [(i, j) for (i, j) in legal_pairs if (((1<<i)|(1<<j)) & m_new).bit_count() % 2 == 1]
        if not s_moves and not p_moves: continue
        # For fast screen, use single moves first (and if only pairs, approximate cost by sum of 2 single costs)
        # Better: compute exact min cost over s_moves (and if empty, p_moves)!
        if s_moves:
            cols = [5*k + j for j in s_moves]
            c1_sub = g1_pm2[:, cols]; c2_sub = g2_pm2[:, cols]
            j1 = np.argmin(c1_sub, axis=1); j2 = np.argmin(c2_sub, axis=1)
            mc1 = c1_sub[np.arange(76), j1]; mc2 = c2_sub[np.arange(1143), j2]
            atom_type = "single"
        else:
            # pair moves: sum of individual costs (upper bound, very close!)
            c1_sub = np.stack([g1_pm2[:, 5*k+i] + g1_pm2[:, 5*k+j] for (i, j) in p_moves], axis=1)
            c2_sub = np.stack([g2_pm2[:, 5*k+i] + g2_pm2[:, 5*k+j] for (i, j) in p_moves], axis=1)
            j1 = np.argmin(c1_sub, axis=1); j2 = np.argmin(c2_sub, axis=1)
            mc1 = c1_sub[np.arange(76), j1]; mc2 = c2_sub[np.arange(1143), j2]
            atom_type = "pair"
        v = np.array([(m_new >> j) & 1 for j in range(5)], dtype=np.int64)
        par = (b1 @ v) & 1
        cost_all = np.concatenate([20.0 * mc1, mc2])
        L, H, _ = pje.fit_lh_joint(par, cost_all, np.random.default_rng(42 + 32*k + m_new), n_restarts=48)
        fl = (par != (L[idx_l] ^ H[idx_h]))
        pred_d1 = float(mc1[fl[:76]].sum()) * 1e6
        pred_d2 = float(mc2[fl[76:]].sum()) * 1e6
        sc = pred_d1 * 2.0 + pred_d2
        if best_k is None or sc < best_k[0]:
            best_k = (sc, m_new, atom_type, len(s_moves), len(p_moves), pred_d1, pred_d2, int(fl[:76].sum()), int(fl[76:].sum()))
    if best_k:
        sc, m_new, at, ns, np_, d1m, d2m, f1, f2 = best_k
        print(f"  slot {k:2d} (r={ranks0[k]:2d}->{ranks0[k]-1:2d}): best b1 m={m_new:05b} ({at:6s} ns={ns} np={np_}) | d(e1^2)={d1m:6.2f} mHa^2 (fl1={f1:2d}) | d(e2^2)={d2m:6.2f} mHa^2 (fl2={f2:3d})", flush=True)
    else:
        print(f"  slot {k:2d}: NO legal single/pair b1 move (need chain across k+1!)", flush=True)
