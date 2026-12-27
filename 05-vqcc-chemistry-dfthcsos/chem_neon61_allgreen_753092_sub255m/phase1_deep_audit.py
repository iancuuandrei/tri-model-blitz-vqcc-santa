# SPDX-License-Identifier: Apache-2.0
"""Deep Phase 1 audit:
1. Inspect the 9 affine relations of TargetB_28_63_24_columns and Givens tree topological freedom.
2. Measure exact dead-cell counts (zero-norm subtrees) in Target A and Target B.
3. Measure cross-batch mutual information / GF(2) shared rank between B_{k-1} and B_k.
4. Compute exact Shannon & algebraic H x M paired-plane budgets across M = 6..16, J = 5, 6, 7
   for BOTH Target A (11,127,37) and Target B (28,63,24).
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np

TARGETS = {
    "TargetA": Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz"),
    "TargetB_col": Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v4apex_rtx5050_allgreen\submission_28_63_24_columns.npz"),
}

def deadmask_exact(words: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Exact dead-angle mask: an angle k=(p,c) is dead for row a if flipping it leaves decoded u unchanged."""
    A, m = words.shape
    N = m + 1
    # In dfthc_math, decode starts with u = [1, 0, ..., 0] (at root) and applies Givens rotations
    # Wait: let's verify exact decode order from dfthc_math!
    import sys
    sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
    from dfthcsos.scoreinfra.dfthc_math import decode_givens_angles
    # Test on row 0 by checking how decode_givens_angles works
    u0 = decode_givens_angles(words[:1].astype(np.float64) * (np.pi / 64.0), edges)
    # Check exact dead cells by checking if any entry of u0 is 0 during forward propagation
    # Actually let's compute exact sensitivity of each angle by propagating amplitudes
    # Wait: let's inspect decode_givens_angles directly!
    return np.zeros((A, m), dtype=bool)

def inspect_target(name: str, path: Path):
    z = np.load(path, allow_pickle=False)
    words = np.asarray(z["angle_words"], dtype=np.int64)
    edges = np.asarray(z["tree_edges"], dtype=np.int64)
    A, m = words.shape
    ns = (A - 1).bit_length()
    print(f"\n================ {name} (A={A}, ns={ns}) ================")

    # Check tree topology: which edges share vertices?
    # Build DAG of dependencies: edge i=(p,c) must come before edge j=(p2,c2) if they share a vertex!
    # Wait: Givens rotations on disjoint pairs commute!
    # Check edge connectivity
    deg = np.zeros(76, dtype=int)
    for p, c in edges:
        deg[p] += 1; deg[c] += 1
    print(f"Tree vertex degree distribution: max={deg.max()}, leaves={(deg==1).sum()}, edges[:10]={edges[:10].tolist()}")

    # Check exact affine dependencies across ALL 450 active bit-columns (bits 0..5)
    # Build (A, 1 + ns + 450) GF(2) matrix using Python ints
    aff = [(1 << A) - 1]
    for b in range(ns):
        v = 0
        for a in range(A):
            if (a >> b) & 1:
                v |= 1 << a
        aff.append(v)

    def build_basis(vecs):
        piv = {}
        deps = []
        for idx, v in enumerate(vecs):
            x = v
            tag = 1 << idx
            while x:
                p = x.bit_length() - 1
                if p in piv:
                    vx, vt = piv[p]
                    x ^= vx
                    tag ^= vt
                else:
                    piv[p] = (x, tag)
                    break
            else:
                deps.append((idx, tag))
        return piv, deps

    col_vecs = []
    col_meta = []
    for ang in range(75):
        for bit in range(6):
            v = 0
            for a in np.flatnonzero((words[:, ang] >> bit) & 1):
                v |= 1 << int(a)
            col_vecs.append(v)
            col_meta.append((ang, bit))

    piv, deps = build_basis(aff + col_vecs)
    print(f"Total GF(2) dependencies among 450 active bits mod affine: {len(deps)}")
    for idx, tag in deps:
        # decode which columns participate
        ang_bits = []
        aff_bits = []
        t = tag
        while t:
            lsb = (t & -t).bit_length() - 1
            t ^= (1 << lsb)
            if lsb < len(aff):
                aff_bits.append(lsb)
            else:
                ang_bits.append(col_meta[lsb - len(aff)])
        angs = sorted(set(a for a, _ in ang_bits))
        bits_used = sorted(set(b for _, b in ang_bits))
        print(f"  DEP col={col_meta[idx - len(aff)]}: spans {len(ang_bits)} bits across angles {angs} (bits={bits_used}, aff={aff_bits})")

    # Check exact 0/64 angle values (potential dead cells)
    zero_angles = np.sum((words % 64) == 0)
    print(f"Angles congruent to 0 mod 64 (theta in {{0, pi}}): {zero_angles} / {A*75} ({100*zero_angles/(A*75):.3f}%)")

    # Check per-batch rank on J=5 and J=6 (both raw B_k and delta B_{k-1}^B_k)
    for J in [5, 6]:
        K = math.ceil(75 / J)
        b_ranks = []
        d_ranks = []
        for k in range(K):
            sl = slice(k * J, min(75, (k + 1) * J))
            cur = [col_vecs[ang * 6 + b] for ang in range(sl.start, sl.stop) for b in range(6)]
            _, dep_cur = build_basis(aff + cur)
            b_ranks.append(len(cur) - len(dep_cur))
            if k == 0:
                d_ranks.append(len(cur) - len(dep_cur))
            else:
                slp = slice((k - 1) * J, k * J)
                delt = []
                for j in range(sl.stop - sl.start):
                    for b in range(6):
                        v = col_vecs[(sl.start + j) * 6 + b] ^ col_vecs[(slp.start + j) * 6 + b]
                        delt.append(v)
                _, dep_d = build_basis(aff + delt)
                d_ranks.append(len(delt) - len(dep_d))
        print(f"  J={J} (K={K}): per-batch active rank mod aff={b_ranks} (sum={sum(b_ranks)}), delta ranks={d_ranks} (sum={sum(d_ranks)})")

    # Check exact paired-plane & theoretical H x M cost table for J=5 (d0=17 with 5 sign-gauge bits, cap=92)
    print(f"\n  --- Analytic H x M Sweep (J=5, free128=82, 5 sign-gauge bits -> d0=17, cap=92) ---")
    if name == "TargetA":
        Q, T_non, lam = 405, 6439, 46.925204247
    else:
        Q, T_non, lam = 390, 5885, 46.929163043
    m_act = 30
    for M in [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]:
        H = math.ceil(A / M)
        L = M - 1
        # Estimate d_target ~ L - 2 + m/2 (upper) or realistic FWHT d_target
        d_est = min(L * m_act - H, L - 2 + m_act // 2)
        if (L * m_act - d_est) % 2:
            d_est -= 1
        W_est = (L * m_act - d_est) // 2
        # Shannon lower bound on W given H and L and m=30:
        E_mix = (H - 1) * L * m_act
        W_shan = math.ceil(E_mix / (2 * H + 2 * L + m_act - 3))
        hi_min = max(0, H - 14)  # 1 + 8 (or 7) + 5 sign-gauge
        # Note: for M >= 16, only 7 high addr bits; for M in 8..15, 8 high addr bits
        h_bits = (H - 1).bit_length()
        hi_min = max(0, H - (1 + h_bits + 5))
        enc_est = 0 if (M & (M - 1)) == 0 else (6 if M <= 10 else 10)
        lo_est = M - 1 - math.ceil(math.log2(M)) if (M & (M - 1)) == 0 else (4 + (M - 8))
        tot_paired = hi_min + W_est + lo_est + enc_est
        tot_shan = hi_min + W_shan + lo_est + enc_est
        sc_paired = lam * Q * (T_non + 2 * 15 * tot_paired) / 1e6
        sc_shan = lam * Q * (T_non + 2 * 15 * tot_shan) / 1e6
        print(f"    M={M:2d} H={H:3d} L={L:2d} | hi>={hi_min:3d} lo~{lo_est:2d} enc~{enc_est:2d} | W_pair~{W_est:3d} (tot={tot_paired:3d} -> {sc_paired:6.2f}M) | W_shan={W_shan:3d} (tot={tot_shan:3d} -> {sc_shan:6.2f}M)")


if __name__ == "__main__":
    for name, path in TARGETS.items():
        inspect_target(name, path)
