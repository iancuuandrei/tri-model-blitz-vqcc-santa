# SPDX-License-Identifier: Apache-2.0
"""Decisive constructive synthesis probe for:
  1) Exact 8-seg AFFINE + eps(v) for Q_0(v) (check if eps(v) is tiny!)
  2) Real multi-output Boyar-Peralta / greedy nonlinear-basis synthesizer for:
     - Q_0(v)[0..5] (6 outputs, 7 inputs)
     - R_0(v)[0..9] (10 outputs, 7 inputs)
     - END (P_0, P_1) and (w20, w21)
  3) Exact Tape(36) & Tape(35) cost of 10-bit streaming adder + controlled +p(v)*d!
  4) Exact check of 16-entry / 8-entry QROM + affine residual for R_0(v)!
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, json, time, random
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
bd = json.loads((HERE / "q0_bounds.json").read_text())
Q_lo = np.array(bd["Q_lo"], dtype=np.int64)
Q_hi = np.array(bd["Q_hi"], dtype=np.int64)
Q_lo_6 = np.maximum(Q_lo, 64)
Q_hi_6 = np.minimum(Q_hi, 127)
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs

# ========================================================================
# PART 1: EXACT 8-SEG AFFINE + TINY eps(v) CHECK
# ========================================================================
print("=== 1. EXACT 8-SEG AFFINE + eps(v) IN {0, 1} CHECK ===")
ls4 = [np.array([(i >> b) & 1 for i in range(16)]) for b in range(4)]
total_nz = 0
eps_all = np.zeros(128, dtype=np.int64)
Q_8aff = np.zeros(128, dtype=np.int64)
for seg in range(8):
    lo_s = Q_lo[16*seg:16*seg+16]
    hi_s = Q_hi[16*seg:16*seg+16]
    best = (999, None)
    for b3 in range(9):
        for b2 in range(5):
            for b1 in range(3):
                for b0 in range(2):
                    base = -(b3*ls4[3] + b2*ls4[2] + b1*ls4[1] + b0*ls4[0])
                    # pick A minimizing max |eps| and count of nonzero eps (preferring eps in {0, 1}!)
                    a_cand_lo = int((lo_s - base).min())
                    a_cand_hi = int((hi_s - base).max())
                    for a in range(a_cand_lo - 1, a_cand_hi + 2):
                        pred = a + base
                        # eps = Q - pred in [lo_s - pred, hi_s - pred]
                        elo = lo_s - pred; ehi = hi_s - pred
                        # check if eps in {0, 1} everywhere!
                        if np.all(elo <= 1) and np.all(ehi >= 0):
                            # choose eps=0 whenever 0 in [elo, ehi], else 1!
                            ep = np.where((elo <= 0) & (ehi >= 0), 0, 1)
                            nz = int(ep.sum())
                            if nz < best[0]:
                                best = (nz, (a, b3, b2, b1, b0, ep, pred + ep))
    nz, info = best
    a, b3, b2, b1, b0, ep, qv = info
    total_nz += nz
    eps_all[16*seg:16*seg+16] = ep
    Q_8aff[16*seg:16*seg+16] = qv
    print(f"  seg {seg} (v={16*seg:3d}..{16*seg+15:3d}): A={a:3d}, b=({b3},{b2},{b1},{b0}), eps=1 on {nz:2d}/16 pts -> {np.flatnonzero(ep).tolist()}")
print(f"  TOTAL eps=1 points across all 128 v: {total_nz}/128!")

# ========================================================================
# PART 2: EXACT GREEDY SHARED-AND SYNTHESIS OF Q_0[0..5] AND R_0[0..9]
#   (WITH BOTH FIXED Q AND FREE DON'T-CARES!)
# ========================================================================
print("\n=== 2. GREEDY MULTI-OUTPUT SHARED-AND SYNTHESIS (BOYAR-PERALTA STYLE) ===")
# Represent every 128-bit truth table as a Python int!
ONE128 = (1 << 128) - 1
V128 = [sum(((v >> b) & 1) << v for v in range(128)) for b in range(7)]

def pack_bits(arr):
    out = 0
    for i, b in enumerate(arr):
        if b & 1: out |= (1 << i)
    return out

def gf2_rref(vecs):
    pivs = {}
    for w in vecs:
        x = w
        while x:
            p = x.bit_length() - 1
            if p not in pivs:
                pivs[p] = x; break
            x ^= pivs[p]
    return pivs

def project_residual(pivs, y):
    r = y
    while r:
        p = r.bit_length() - 1
        if p not in pivs:
            return r
        r ^= pivs[p]
    return 0

def greedy_synth(targets, care_masks=None, max_gates=80, n_samples=2000, seed=42):
    """Multi-output greedy Boyar-Peralta XOR-AND synthesizer over 128-bit truth tables!
    At each step, searches random/structured pairs of linear combinations (L, R) from current basis
    to produce a new AND gate g = L & R that maximizes reduction in total residual rank/distance
    across ALL unsolved target outputs!
    """
    rng = random.Random(seed)
    basis = [ONE128] + list(V128)
    m = len(targets)
    if care_masks is None:
        care_masks = [ONE128] * m

    def solve_check(bas, t_idx):
        cm = care_masks[t_idx]
        pivs = gf2_rref([w & cm for w in bas])
        return project_residual(pivs, targets[t_idx] & cm) == 0

    def unsolved_list(bas):
        return [j for j in range(m) if not solve_check(bas, j)]

    # Better heuristic: for each unsolved target j, find minimum Hamming weight vector in (t_j ^ span(basis))
    # by projecting onto RREF and trying random/small perturbations, OR simply use residual weight on care_mask!
    # Actually: exact residual weight is fast; even better: test if ANY single AND (L & R) solves a target directly!
    def check_direct_and(bas, t_idx):
        """Check if target t_idx can be solved by ONE MORE AND gate L & R (exact rank-1 check on random L!)."""
        cm = care_masks[t_idx]
        tgt = targets[t_idx] & cm
        # Build RREF of bas on cm
        pivs = gf2_rref([w & cm for w in bas])
        if project_residual(pivs, tgt) == 0:
            return ("ALREADY", None)
        # Try random L in span(bas), solve tgt in span(bas + [L & w for w in bas])!
        nb = len(bas)
        bm = [w & cm for w in bas]
        for _ in range(120):
            lm = rng.randrange(1, 1 << nb)
            L = 0
            for i in range(nb):
                if (lm >> i) & 1: L ^= bm[i]
            if L == 0 or L == cm: continue
            p2 = dict(pivs)
            for w in bm:
                x = L & w
                while x:
                    p = x.bit_length() - 1
                    if p not in p2: p2[p] = x; break
                    x ^= p2[p]
            if project_residual(p2, tgt) == 0:
                return ("SOLVABLE_1", lm)
        return ("NO", None)

    gates = []
    # Also pre-generate structured candidates (products of existing basis elements!)
    for step in range(max_gates):
        uns = unsolved_list(basis)
        if not uns:
            return len(gates), gates
        # Check if any unsolved target is solvable in 1 AND!
        solved_one = False
        for j in uns:
            st, lm = check_direct_and(basis, j)
            if st == "SOLVABLE_1":
                # Recover exact R via GF(2) solve!
                cm = care_masks[j]; tgt = targets[j] & cm; nb = len(basis)
                bm = [w & cm for w in basis]
                L_full = 0; L_m = 0
                for i in range(nb):
                    if (lm >> i) & 1: L_full ^= basis[i]; L_m ^= bm[i]
                cols = bm + [L_m & w for w in bm]
                # Solve cols @ x = tgt
                bmap = {}
                for ci, w in enumerate(cols):
                    wm = w; cmask = 1 << ci
                    while wm:
                        p = wm.bit_length() - 1
                        if p not in bmap: bmap[p] = (wm, cmask); break
                        bw, bcm = bmap[p]; wm ^= bw; cmask ^= bcm
                z = tgt; sol = 0
                while z:
                    p = z.bit_length() - 1
                    bw, bcm = bmap[p]; z ^= bw; sol ^= bcm
                rm = sol >> nb
                R_full = 0
                for i in range(nb):
                    if (rm >> i) & 1: R_full ^= basis[i]
                g_val = L_full & R_full
                basis.append(g_val); gates.append((lm, rm))
                solved_one = True
                break
        if solved_one:
            continue

        # Otherwise: pick best AND gate g = L & R reducing total ANF degree / Hamming residual across ALL unsolved targets!
        # Fast scoring: project each unsolved target onto RREF(basis), compute Hamming weight of residuals
        # Wait: standard RREF pivot order biases residual weight; use exact min-distance on 24 random projections or
        # better: score by how many target-bits agree on a random subset of cares, OR directly minimize ANF degree!
        # Actually: compute the exact XOR-residual after standard RREF on care_masks, AND check how many
        # unsolved targets become 1-AND solvable or reduce residual weight!
        pivs_per_j = {j: gf2_rref([w & care_masks[j] for w in basis]) for j in uns}
        res_per_j = {j: project_residual(pivs_per_j[j], targets[j] & care_masks[j]) for j in uns}
        # Score a candidate g by max correlation / min residual weight with res_per_j (using best linear combo a*g ^ res_j)
        # Better: for each j, adding g to pivs_per_j eliminates its leading bit if g's residual shares leading bit,
        # OR simply: how well does g approximate (tgt_j mod span)?
        # Even better: compute exact min(popcount(r), popcount(r ^ rg)) over ALL unsolved j!
        nb = len(basis)
        best_g = (-1, None, None, None)
        # Include all pairwise basis products + random linear combos
        cands = []
        for i in range(1, nb):
            for k in range(i + 1, nb):
                cands.append((1 << i, 1 << k))
        if len(cands) > n_samples // 2:
            cands = rng.sample(cands, n_samples // 2)
        for _ in range(n_samples - len(cands)):
            lm = rng.randrange(1, 1 << nb)
            rm = rng.randrange(1, 1 << nb)
            if lm != rm: cands.append((lm, rm))
        for lm, rm in cands:
            L = 0; R = 0
            mm = lm
            while mm:
                lsb = mm & -mm; L ^= basis[lsb.bit_length() - 1]; mm ^= lsb
            mm = rm
            while mm:
                lsb = mm & -mm; R ^= basis[lsb.bit_length() - 1]; mm ^= lsb
            g = L & R
            if g == 0 or g == ONE128: continue
            # Check how much g reduces distance to span(basis) across unsolved targets!
            gain = 0
            for j in uns:
                cm = care_masks[j]
                rg = project_residual(pivs_per_j[j], g & cm)
                if rg == 0: continue
                r0 = res_per_j[j]
                # Gain = reduction in Hamming weight of (r0 ^ rg) vs r0!
                w0 = r0.bit_count()
                w1 = (r0 ^ rg).bit_count()
                if w1 < w0:
                    gain += (w0 - w1)
            if gain > best_g[0]:
                best_g = (gain, lm, rm, g)
        if best_g[3] is None:
            break
        _, lm, rm, g = best_g
        basis.append(g); gates.append((lm, rm))
    return len(gates), gates

# Test on Q_mid (6 bits), Q_8aff (6 bits), and R0_mid (10 bits), R0_8aff (10 bits)!
Q_mid = np.clip(np.round(32768.0 / ds).astype(np.int64), Q_lo_6, Q_hi_6)
R0_mid = (32768 - Q_mid * ds) & 1023
Q_8aff_6 = np.minimum(Q_8aff, 127)
R0_8aff = (32768 - Q_8aff_6 * ds) & 1023

for name, arr, nbits in [
    ("Q_mid (6b, exact)", Q_mid - 64, 6),
    ("Q_8aff (6b, exact)", Q_8aff_6 - 64, 6),
    ("R0_mid (10b, exact)", R0_mid, 10),
    ("R0_8aff (10b, exact)", R0_8aff, 10),
]:
    tgts = [pack_bits(((arr >> b) & 1)) for b in range(nbits)]
    t0 = time.time()
    k, _ = greedy_synth(tgts, max_gates=75, n_samples=1200, seed=42)
    print(f"  {name:24s}: greedy shared-AND count = {k:2d} ANDs ({time.time()-t0:.2f}s)")

# Also test Q_0[0..5] WITH INDEPENDENT DON'T-CARES (lower bound on coupled Q_0)!
tgts_qdc = []
masks_qdc = []
for b in range(6):
    tv = np.zeros(128, dtype=np.uint8)
    cm = np.zeros(128, dtype=np.uint8)
    for v in range(128):
        s = {((Q >> b) & 1) for Q in range(int(Q_lo_6[v]), int(Q_hi_6[v]) + 1)}
        if len(s) == 1:
            cm[v] = 1; tv[v] = next(iter(s))
    tgts_qdc.append(pack_bits(tv))
    masks_qdc.append(pack_bits(cm))
t0 = time.time()
k_dc, _ = greedy_synth(tgts_qdc, care_masks=masks_qdc, max_gates=60, n_samples=1500, seed=42)
print(f"  Q_0 (6b, indep DC LB)   : greedy shared-AND count = {k_dc:2d} ANDs ({time.time()-t0:.2f}s)")

# Test JUST (Q_0[0], Q_0[1]) with DC (for END recode w20, w21!):
k_01, _ = greedy_synth(tgts_qdc[:2], care_masks=masks_qdc[:2], max_gates=30, n_samples=1500, seed=42)
print(f"  Q_0[0..1] (2b, indep DC): greedy shared-AND count = {k_01:2d} ANDs")
k_0, _ = greedy_synth(tgts_qdc[:1], care_masks=masks_qdc[:1], max_gates=30, n_samples=1500, seed=42)
print(f"  Q_0[0]    (1b, DC)      : greedy shared-AND count = {k_0:2d} ANDs")
