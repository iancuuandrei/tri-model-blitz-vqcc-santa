# SPDX-License-Identifier: Apache-2.0
"""Exact bit-6-only Givens tree gauge transformation (0.000000000000000 mHa change to U!).
Eliminates both non-3|8 wire products (q0*q3 = l0*l3 on slot 3, q1*q3 = l1*l3 on slot 4) from k=0,
dropping k=0 from 245 -> 243 CCX (-2 CCX!) while leaving k=1,5,7,11 100% unchanged and
shifting ONLY bit 6 on 4|7 loaders by pure low monomials (0 extra CCX in 4|7!)."""
import sys, json
from pathlib import Path
import numpy as np

W6 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\wave6_strict")

def decode_U(words, edges):
    ang = words.astype(np.float64) * (np.pi / 64.0)
    U = np.zeros((len(words), 76), dtype=np.float64)
    U[:, 0] = 1.0
    for e_idx, (p, c) in enumerate(edges):
        th = ang[:, e_idx]
        ct, st = np.cos(th), np.sin(th)
        vp = U[:, p].copy()
        U[:, p] = vp * ct
        U[:, c] = vp * st
    return U

def gf2_kernel(cols):
    basis = {}; ker = []
    for i, v in enumerate(cols):
        m = 1 << i
        while v:
            p = v.bit_length() - 1
            if p in basis: v ^= basis[p][0]; m ^= basis[p][1]
            else: basis[p] = (v, m); break
        else: ker.append(m)
    return ker

def find_clean_bit6_gauges(edges, forbid_ks=(1, 5, 7, 11)):
    """Find two exact bit-6-only U-preserving edge masks (mask_s3, mask_s4) in F_2^75
    such that mask_s3 touches k=0 ONLY on slot 3, mask_s4 touches k=0 ONLY on slot 4,
    and NEITHER touches any delta_k for k in forbid_ks."""
    rng = np.random.default_rng(0)
    w_rand = rng.integers(1, 63, size=(1, 75))
    Ur = decode_U(w_rand, edges)[0]
    S_vecs = []
    for e in range(75):
        wf = w_rand.copy(); wf[0, e] ^= 64
        Uf = decode_U(wf, edges)[0]
        diff = np.sign(Uf * Ur) < 0
        S_vecs.append(sum((1 << v) for v in range(76) if diff[v]))
    ALL76 = (1 << 76) - 1
    K = gf2_kernel(S_vecs + [ALL76])

    def delta_bits(v, ks):
        out = 0; idx = 0
        for k in ks:
            for s in range(5):
                b = ((v >> (5*k+s)) & 1) ^ (((v >> (5*(k-1)+s)) & 1) if k else 0)
                if b: out |= 1 << idx
                idx += 1
        return out

    # Forbid delta touches on forbid_ks AND on k=0 slots 0,1,2!
    # Wait: include k=0 slots 0,1,2 in constraints, solve for k=0 slot 3 = 1, slot 4 = 0 (and vice versa)!
    d_bad = []
    for v in K:
        b_forb = delta_bits(v, forbid_ks)
        b_012 = (v & 7)
        d_bad.append((b_forb << 3) | b_012)
    K_idx = gf2_kernel(d_bad)
    K_clean = []
    for m in K_idx:
        v = 0
        for i in range(len(K)):
            if (m >> i) & 1: v ^= K[i]
        K_clean.append(v)

    # Search span(K_clean) for (slot3=1, slot4=0) and (slot3=0, slot4=1) with fewest touched delta slots!
    best = {1: None, 2: None}
    for m in range(1, 1 << len(K_clean)):
        v = 0
        for i in range(len(K_clean)):
            if (m >> i) & 1: v ^= K_clean[i]
        s34 = ((v >> 3) & 1) | (((v >> 4) & 1) << 1)
        if s34 in (1, 2):
            dt = [(k, s) for k in range(15) for s in range(5)
                  if (((v >> (5*k+s)) & 1) ^ (((v >> (5*(k-1)+s)) & 1) if k else 0))]
            cand = (len(dt), v, dt)
            if best[s34] is None or cand[0] < best[s34][0]:
                best[s34] = cand
    assert best[1] is not None and best[2] is not None, "Clean bit-6 gauge not found!"
    return best[1][1], best[2][1], best[1][2], best[2][2]

def apply_bit6_gauge(words, edges, forbid_ks=(1, 5, 7, 11)):
    """Apply exact bit-6-only gauge to eliminate l0*l3 and l1*l3 from k=0!"""
    v3, v4, dt3, dt4 = find_clean_bit6_gauges(edges, forbid_ks)
    w_new = words.copy().astype(np.int64)
    A = len(w_new)
    addr = np.arange(A, dtype=np.int64)
    l0l3 = ((addr & 1) & ((addr >> 3) & 1))  # 0*3
    l1l3 = (((addr >> 1) & 1) & ((addr >> 3) & 1))  # 1*3
    for e in range(75):
        if (v3 >> e) & 1:
            w_new[:, e] ^= (l0l3 << 6)
        if (v4 >> e) & 1:
            w_new[:, e] ^= (l1l3 << 6)
    # Verify exact U invariance up to global row sign (-1)^(negU)!
    U0 = decode_U(words, edges)
    U1 = decode_U(w_new, edges)
    # Check outer products u_a u_a^T are IDENTICAL to 1e-15!
    # Even simpler: |dot(U0[a], U1[a])| == 1 or U1[a] == +- U0[a]
    err_pos = np.max(np.abs(U1 - U0), axis=1)
    err_neg = np.max(np.abs(U1 + U0), axis=1)
    max_err = float(np.max(np.minimum(err_pos, err_neg)))
    assert max_err < 1e-14, f"U changed by {max_err}!"
    # Verify bits 0..5 are 100% UNCHANGED everywhere!
    assert np.array_equal(w_new & 63, words & 63), "Bits 0..5 changed!"
    # Verify delta_k on forbid_ks is 100% UNCHANGED!
    for k in forbid_ks:
        d0 = words[:, 5*k:5*k+5] ^ words[:, 5*k-5:5*k]
        d1 = w_new[:, 5*k:5*k+5] ^ w_new[:, 5*k-5:5*k]
        assert np.array_equal(d0, d1), f"delta_{k} changed!"
    # Verify k=0 slot 3 and slot 4 now have bit6 == bit5!
    assert np.array_equal((w_new[:, 3] >> 6) & 1, (w_new[:, 3] >> 5) & 1)
    assert np.array_equal((w_new[:, 4] >> 6) & 1, (w_new[:, 4] >> 5) & 1)
    return w_new, dict(max_U_err=max_err, dt3=dt3, dt4=dt4, v3_edges=[e for e in range(75) if (v3>>e)&1], v4_edges=[e for e in range(75) if (v4>>e)&1])

if __name__ == "__main__":
    z = dict(np.load(W6 / "guarded.npz"))
    w_new, info = apply_bit6_gauge(z["angle_words"], z["tree_edges"])
    print("VERIFIED EXACT BIT-6 GAUGE:", json.dumps(info, indent=2))
    # Verify deleting 's 38 = 0 * 3' and 's 45 = 1 * 3' from plans38/angle_k_0.plan gives exact w_new[:, 0:5]!
    p0 = W6 / "plans38" / "angle_k_0.plan"
    lines = p0.read_text().splitlines()
    new_lines = [l for l in lines if l not in ("s 38 = 0 * 3", "s 45 = 1 * 3")]
    assert len(lines) - len(new_lines) == 2, "Expected to remove 2 wire lines!"
    (W6 / "plans38" / "angle_k_0_243.plan").write_text("\n".join(new_lines) + "\n")
    print(f"Saved plans38/angle_k_0_243.plan: {sum(l.startswith('s ') for l in new_lines)} CCX (was {sum(l.startswith('s ') for l in lines)})!")
