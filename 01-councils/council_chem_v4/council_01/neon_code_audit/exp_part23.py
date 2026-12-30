# SPDX-License-Identifier: Apache-2.0
"""Parts 2 & 3 verification: Cross-batch conditional entropy H(B_k|B_{k-1}, a) + circuits.py:465 audit."""
import itertools
import json
import lzma
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

R83 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v7apex_rtx5050_allgreen")
R86 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra86_certify_f10_274m_allgreen")
P83 = R83 / "submission_best_v7.npz"
P86 = R86 / "release" / "submission.npz"
P78 = R83 / "submission_base_11_127_37.npz"

def pack_bits(x: np.ndarray) -> int:
    return int.from_bytes(np.packbits(np.asarray(x, dtype=np.uint8), bitorder="little").tobytes(), "little")

def dbits(q: np.ndarray) -> np.ndarray:
    return ((q[:, :, None] >> np.arange(6)) & 1).astype(np.uint8).reshape(len(q), 30)

def rawbits(q: np.ndarray) -> np.ndarray:
    return ((q[:, :, None] >> np.arange(7)) & 1).astype(np.uint8).reshape(len(q), 35)

def mixes(v: np.ndarray, M: int) -> np.ndarray:
    a = np.arange(len(v))
    return v ^ v[a % M] ^ v[(a // M) * M] ^ v[0]

def gf2_rank_cols(V: np.ndarray) -> int:
    piv = {}
    for c in V.T:
        v = pack_bits(c)
        while v:
            p = v.bit_length() - 1
            if p in piv: v ^= piv[p]
            else: piv[p] = v; break
    return len(piv)

def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-15, 1.0 - 1e-15)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))

def discrete_entropy_mm(x: np.ndarray, n_states: int):
    """Plug-in and Miller-Madow bias-corrected entropy in bits."""
    counts = np.bincount(x, minlength=n_states).astype(np.float64)
    n = counts.sum()
    nz = counts[counts > 0]
    p = nz / n
    h_plug = float(-np.sum(p * np.log2(p)))
    m_nz = len(nz)
    h_mm = h_plug + (m_nz - 1.0) / (2.0 * n * math.log(2.0))
    return h_plug, h_mm, m_nz

def pairwise_mi_mm(x: np.ndarray, y: np.ndarray, nx: int, ny: int):
    """Exact plug-in & Miller-Madow bias-corrected MI I(X; Y) in bits."""
    hx_p, hx_m, _ = discrete_entropy_mm(x, nx)
    hy_p, hy_m, _ = discrete_entropy_mm(y, ny)
    joint = x.astype(np.int64) * ny + y.astype(np.int64)
    hxy_p, hxy_m, m_xy = discrete_entropy_mm(joint, nx * ny)
    return max(0.0, hx_p + hy_p - hxy_p), max(0.0, hx_m + hy_m - hxy_m), hx_p, hy_p

def tree_edge_dag_and_parents(edges: np.ndarray, J: int = 5):
    n_edges = len(edges)
    # Track which edge last created/touched each vertex
    creator = {0: -1}
    parent_edge = [-1] * n_edges
    for idx, (p, c) in enumerate(edges):
        p, c = int(p), int(c)
        parent_edge[idx] = creator.get(p, -1)
        creator[c] = idx
    # Batch DAG
    edge_deps = [set() for _ in range(n_edges)]
    for i in range(n_edges):
        si = {int(edges[i, 0]), int(edges[i, 1])}
        for j in range(i + 1, n_edges):
            if si & {int(edges[j, 0]), int(edges[j, 1])}:
                edge_deps[j].add(i)
    K = n_edges // J
    reach = [set() for _ in range(K)]
    for b2 in range(K):
        for j in range(b2 * J, (b2 + 1) * J):
            for i in edge_deps[j]:
                if i // J != b2:
                    reach[b2].add(i // J)
    changed = True
    while changed:
        changed = False
        for b in range(K):
            new = set(reach[b])
            for p in list(reach[b]):
                new |= reach[p]
            if len(new) > len(reach[b]):
                reach[b] = new
                changed = True
    dep_mask = [0] * K
    for b in range(K):
        for p in reach[b]:
            dep_mask[b] |= 1 << p
    return parent_edge, dep_mask

def gray_encode(x: np.ndarray) -> np.ndarray:
    return x ^ (x >> 1)

def sm_encode(x: np.ndarray) -> np.ndarray:
    """Bijection mapping signed 7-bit [-64..63] (stored mod 128) to sign-magnitude [0..127]."""
    # x in 0..127: if x < 64 -> x; if x == 64 -> 64; if x > 64 -> 64 + (128 - x) = 192 - x (bijection!)
    out = x.astype(np.int32).copy()
    mask = out > 64
    out[mask] = 192 - out[mask]
    return out.astype(np.uint8)

def analyze_table_part2(name: str, path: Path, rng_seed: int = 2026):
    t0 = time.time()
    z = np.load(path, allow_pickle=False)
    aw = z["angle_words"].astype(np.uint8)  # (1473, 75)
    edges = z["tree_edges"]
    A = len(aw)
    K = 15
    J = 5
    # Post-sign 6-bit words (low 6 bits, since bit 6 = bit 5 ^ gauge)
    pw = aw & 63  # (1473, 75), values in 0..63
    parent_edge, dep_mask = tree_edge_dag_and_parents(edges, J)

    # 1. Word-level marginal entropy & 75x75 MI matrix (post-sign 6-bit words)
    word_H = [discrete_entropy_mm(pw[:, e], 64)[1] for e in range(75)]
    batch_word_H = [float(sum(word_H[5*k:5*k+5])) for k in range(K)]

    mi_word = np.zeros((75, 75), dtype=np.float64)
    mi_word_plug = np.zeros((75, 75), dtype=np.float64)
    # Shuffle null baseline on 200 random pairs
    rng = np.random.default_rng(rng_seed)
    null_mm = []; null_plug = []
    for _ in range(200):
        e1 = int(rng.integers(0, 75)); e2 = int(rng.integers(0, 75))
        p_val, m_val, _, _ = pairwise_mi_mm(pw[:, e1], rng.permutation(pw[:, e2]), 64, 64)
        null_plug.append(p_val); null_mm.append(m_val)

    for i in range(75):
        for j in range(i + 1, 75):
            mp, mm, _, _ = pairwise_mi_mm(pw[:, i], pw[:, j], 64, 64)
            mi_word_plug[i, j] = mi_word_plug[j, i] = mp
            mi_word[i, j] = mi_word[j, i] = mm

    # Compare tree parent->child vs same-lane adjacent batch vs all other pairs
    tree_pc_mi = [mi_word[parent_edge[e], e] for e in range(75) if parent_edge[e] >= 0]
    same_lane_adj_mi = [mi_word[5*(k-1)+j, 5*k+j] for k in range(1, K) for j in range(J)]
    # Also compute ALL 15x15 pairwise batch MI (aligned sum, Hungarian optimal lane-match sum, total 25-pair sum)
    batch_mi_aligned = np.zeros((K, K), dtype=np.float64)
    batch_mi_hung = np.zeros((K, K), dtype=np.float64)
    batch_mi_all25 = np.zeros((K, K), dtype=np.float64)
    for b1 in range(K):
        for b2 in range(b1 + 1, K):
            sub = mi_word[5*b1:5*b1+5, 5*b2:5*b2+5]
            al = float(np.trace(sub))
            ri, ci = linear_sum_assignment(-sub)
            hu = float(sub[ri, ci].sum())
            s25 = float(sub.sum())
            batch_mi_aligned[b1, b2] = batch_mi_aligned[b2, b1] = al
            batch_mi_hung[b1, b2] = batch_mi_hung[b2, b1] = hu
            batch_mi_all25[b1, b2] = batch_mi_all25[b2, b1] = s25

    # Held-Karp exact DP over commuting DAG maximizing total adjacent-batch Hungarian MI!
    NEG_INF = -1e18
    dp_mi = np.full((1 << K, K), NEG_INF, dtype=np.float64)
    for b in range(K):
        if dep_mask[b] == 0:
            dp_mi[1 << b, b] = 0.0
    for mask in range(1, 1 << K):
        for last in range(K):
            v = dp_mi[mask, last]
            if v <= NEG_INF / 2:
                continue
            for nxt in range(K):
                if not ((mask >> nxt) & 1) and (dep_mask[nxt] & mask) == dep_mask[nxt]:
                    nv = v + batch_mi_hung[last, nxt]
                    nm = mask | (1 << nxt)
                    if nv > dp_mi[nm, nxt]:
                        dp_mi[nm, nxt] = nv
    full = (1 << K) - 1
    opt_comm_mi = float(np.max(dp_mi[full]))
    orig_comm_mi = float(sum(batch_mi_hung[k-1, k] for k in range(1, K)))
    orig_aligned_mi = float(sum(batch_mi_aligned[k-1, k] for k in range(1, K)))

    # 2. Bit-level entropies & nonlinear involution transforms across k=1..14
    transforms = {
        "raw_B_k": [],
        "xor_B": [],
        "gray_xor": [],
        "sm_xor": [],
        "mod_sum_inv": [],
        "mod_diff_noninv": [],
    }
    for k in range(1, K):
        x = aw[:, 5*k-5:5*k]
        y = aw[:, 5*k:5*k+5]
        # Raw 7-bit transforms and post-sign 6-bit transforms
        cand = {
            "raw_B_k": y,
            "xor_B": x ^ y,
            "gray_xor": gray_encode(x) ^ gray_encode(y),
            "sm_xor": sm_encode(x) ^ sm_encode(y),
            "mod_sum_inv": ((x.astype(np.int32) + y.astype(np.int32)) & 127).astype(np.uint8),
            "mod_diff_noninv": ((y.astype(np.int32) - x.astype(np.int32)) & 127).astype(np.uint8),
        }
        for tname, arr in cand.items():
            rb = rawbits(arr)  # (1473, 35)
            pb = dbits(arr)    # (1473, 30)
            h35 = float(binary_entropy(rb.mean(axis=0)).sum())
            h30 = float(binary_entropy(pb.mean(axis=0)).sum())
            m16_30 = gf2_rank_cols(mixes(pb, 16))
            m16_35 = gf2_rank_cols(mixes(rb, 16))
            m8_30 = gf2_rank_cols(mixes(pb, 8))
            comp_bits = len(lzma.compress(arr.tobytes())) * 8.0 / A
            transforms[tname].append(dict(k=k, h35=h35, h30=h30, m16_30=m16_30, m16_35=m16_35, m8_30=m8_30, lzma_bpr=comp_bits))

    # 3. Out-of-sample 5-fold CV Nonlinear Predictability of B_k (30 post-sign bits) from B_{k-1} and (B_{k-1}, a)!
    idx_perm = rng.permutation(A)
    folds = np.array_split(idx_perm, 5)
    # Address features: rho one-hot (12 cols: 1-body + 11 rho) + lane l=a%16 one-hot (16 cols) + h normalized (1 col)
    a_idx = np.arange(A)
    rho_id = np.where(a_idx < 76, 0, 1 + (a_idx - 76) // 127)
    X_rho = np.eye(12, dtype=np.float64)[rho_id]
    X_lane = np.eye(16, dtype=np.float64)[a_idx % 16]

    def bce_bits(y_true, p_pred):
        p = np.clip(p_pred, 1e-4, 1.0 - 1e-4)
        return float(-np.mean(y_true * np.log2(p) + (1.0 - y_true) * np.log2(1.0 - p)))

    def cv_ridge_bce(X_feat, Y_bits, lam=10.0):
        """5-fold CV multi-output ridge probability predictor (exact closed-form, ultra-fast!)."""
        # Add intercept column
        X = np.hstack([np.ones((len(X_feat), 1)), X_feat])
        d = X.shape[1]
        reg = lam * np.eye(d); reg[0, 0] = 1e-6
        preds = np.zeros_like(Y_bits, dtype=np.float64)
        for f in range(5):
            te = folds[f]
            tr = np.concatenate([folds[j] for j in range(5) if j != f])
            Xtr = X[tr]; Ytr = Y_bits[tr]
            W = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Ytr)
            preds[te] = X[te] @ W
        # Also evaluate per-bit BCE
        return float(sum(bce_bits(Y_bits[:, c], preds[:, c]) for c in range(Y_bits.shape[1])))

    def cv_knn_bce(Z_feat, Y_bits, k_nn=25):
        """5-fold CV nonparametric kNN in feature space (cosine/Euclidean)."""
        # Normalize rows or use Euclidean on (cos, sin)
        preds = np.zeros_like(Y_bits, dtype=np.float64)
        for f in range(5):
            te = folds[f]
            tr = np.concatenate([folds[j] for j in range(5) if j != f])
            # Squared Euclidean distance matrix (len(te) x len(tr))
            A_te = Z_feat[te]; A_tr = Z_feat[tr]
            d2 = np.sum(A_te ** 2, axis=1, keepdims=True) + np.sum(A_tr ** 2, axis=1)[None, :] - 2.0 * (A_te @ A_tr.T)
            nn_idx = np.argpartition(d2, k_nn, axis=1)[:, :k_nn]
            # Laplace smoothing: (sum + 1) / (k_nn + 2)
            preds[te] = (Y_bits[tr][nn_idx].sum(axis=1) + 1.0) / (k_nn + 2.0)
        return float(sum(bce_bits(Y_bits[:, c], preds[:, c]) for c in range(Y_bits.shape[1])))

    def cv_gf2_deg2_best_parity(X_bits, Y_bits):
        """For each target bit in Y_bits (30 bits), find best single GF(2) degree-<=2 monomial or affine XOR over X_bits (30 bits), 5-fold CV."""
        # Build all 30 linear + C(30,2)=435 degree-2 AND monomials = 465 features
        n = len(X_bits)
        feats = [X_bits]
        pairs = list(itertools.combinations(range(30), 2))
        quad = np.empty((n, len(pairs)), dtype=np.uint8)
        for idx_p, (u, v) in enumerate(pairs):
            quad[:, idx_p] = X_bits[:, u] & X_bits[:, v]
        F = np.hstack([X_bits, quad]).astype(np.float64)  # (1473, 465)
        preds = np.zeros_like(Y_bits, dtype=np.float64)
        for f in range(5):
            te = folds[f]
            tr = np.concatenate([folds[j] for j in range(5) if j != f])
            Ftr = F[tr]; Ytr = Y_bits[tr].astype(np.float64)
            # Compute agreement rate (mean of 1 - |F - Y|) via matrix multiply!
            # F_signed = 2*F - 1, Y_signed = 2*Y - 1 -> corr = (F_s^T @ Y_s) / n_tr
            Fs = 2.0 * Ftr - 1.0; Ys = 2.0 * Ytr - 1.0
            corr = (Fs.T @ Ys) / len(tr)  # (465, 30)
            best_f = np.argmax(np.abs(corr), axis=0)  # (30,)
            for c in range(30):
                bf = best_f[c]
                # Conditional prob P(Y=1 | F_bf = 0) and P(Y=1 | F_bf = 1) with Laplace smoothing
                m1 = Ftr[:, bf] > 0.5
                p1 = (Ytr[m1, c].sum() + 1.0) / (m1.sum() + 2.0)
                p0 = (Ytr[~m1, c].sum() + 1.0) / ((~m1).sum() + 2.0)
                preds[te, c] = np.where(F[te, bf] > 0.5, p1, p0)
        return float(sum(bce_bits(Y_bits[:, c], preds[:, c]) for c in range(30)))

    cv_rows = []
    for k in range(1, K):
        x = aw[:, 5*k-5:5*k]
        y = aw[:, 5*k:5*k+5]
        Xb = dbits(x).astype(np.float64)
        Yb = dbits(y).astype(np.float64)
        # Marginal CV baseline
        h_marg_cv = cv_ridge_bce(np.zeros((A, 0)), Yb, lam=1.0)
        # Linear on 30 bits of B_{k-1}
        h_lin_bits = cv_ridge_bce(Xb, Yb, lam=25.0)
        # Nonlinear trig + degree-2 interactions of angles in B_{k-1}
        th = (x.astype(np.float64) / 64.0) * math.pi  # (1473, 5)
        trig1 = np.hstack([np.cos(th), np.sin(th)])  # 10 cols
        trig2 = np.hstack([np.cos(2 * th), np.sin(2 * th)])  # 10 cols
        inter = np.column_stack([trig1[:, u] * trig1[:, v] for u, v in itertools.combinations(range(10), 2)])  # 45 cols
        X_poly2 = np.hstack([trig1, trig2, inter])  # 65 cols
        h_poly2 = cv_ridge_bce(X_poly2, Yb, lam=50.0)
        # Nonparametric kNN in circular angle space (cos, sin)
        h_knn_ang = cv_knn_bce(trig1, Yb, k_nn=25)
        # Nonparametric kNN in 30-bit Hamming space
        h_knn_bit = cv_knn_bce(Xb, Yb, k_nn=25)
        # Best single GF(2) degree-<=2 monomial per bit
        h_gf2_d2 = cv_gf2_deg2_best_parity(dbits(x), dbits(y))
        # Address-only (rho + lane) vs Address + B_{k-1}
        h_addr_only = cv_ridge_bce(np.hstack([X_rho, X_lane]), Yb, lam=25.0)
        h_addr_plus_B = cv_ridge_bce(np.hstack([X_rho, X_lane, Xb, trig1]), Yb, lam=50.0)
        cv_rows.append(dict(
            k=k, h_marg=round(h_marg_cv, 3), h_lin_bits=round(h_lin_bits, 3),
            h_poly2=round(h_poly2, 3), h_knn_ang=round(h_knn_ang, 3),
            h_knn_bit=round(h_knn_bit, 3), h_gf2_d2=round(h_gf2_d2, 3),
            h_addr_only=round(h_addr_only, 3), h_addr_B=round(h_addr_plus_B, 3),
        ))

    # Also check bitwise MI on adjacent batches (30x30)
    adj_bit_mi_max = []
    adj_bit_mi_sum = []
    for k in range(1, K):
        Xb = dbits(aw[:, 5*k-5:5*k]); Yb = dbits(aw[:, 5*k:5*k+5])
        max_m = 0.0; s_m = 0.0
        for j in range(30):
            best_j = 0.0
            for i in range(30):
                _, mm, _, _ = pairwise_mi_mm(Xb[:, i], Yb[:, j], 2, 2)
                if mm > best_j: best_j = mm
            if best_j > max_m: max_m = best_j
            s_m += best_j
        adj_bit_mi_max.append(round(max_m, 4))
        adj_bit_mi_sum.append(round(s_m, 4))

    summary = dict(
        name=name,
        mean_word_H_6bit=round(float(np.mean(word_H)), 4),
        min_word_H_6bit=round(float(np.min(word_H)), 4),
        max_word_H_6bit=round(float(np.max(word_H)), 4),
        batch_word_H=[round(v, 3) for v in batch_word_H],
        shuffle_null_word_MI_mm_mean=round(float(np.mean(null_mm)), 4),
        shuffle_null_word_MI_mm_p95=round(float(np.percentile(null_mm, 95)), 4),
        shuffle_null_word_MI_plug_mean=round(float(np.mean(null_plug)), 4),
        tree_parent_child_MI_mm_mean=round(float(np.mean(tree_pc_mi)), 4),
        tree_parent_child_MI_mm_max=round(float(np.max(tree_pc_mi)), 4),
        same_lane_adj_MI_mm_mean=round(float(np.mean(same_lane_adj_mi)), 4),
        same_lane_adj_MI_mm_max=round(float(np.max(same_lane_adj_mi)), 4),
        all_pairs_MI_mm_mean=round(float(np.mean(mi_word[np.triu_indices(75, 1)])), 4),
        orig_adj_aligned_word_MI_sum=round(orig_aligned_mi, 3),
        orig_adj_hungarian_word_MI_sum=round(orig_comm_mi, 3),
        dag_opt_hungarian_word_MI_sum=round(opt_comm_mi, 3),
        adj_bit_max_MI_per_k=adj_bit_mi_max,
        adj_bit_best1_MI_sum_per_k=adj_bit_mi_sum,
        transform_means={
            tname: dict(
                h35=round(float(np.mean([r["h35"] for r in rows])), 3),
                h30=round(float(np.mean([r["h30"] for r in rows])), 3),
                m16_30_mean=round(float(np.mean([r["m16_30"] for r in rows])), 2),
                m16_30_min=int(min(r["m16_30"] for r in rows)),
                m16_35_mean=round(float(np.mean([r["m16_35"] for r in rows])), 2),
                lzma_bpr=round(float(np.mean([r["lzma_bpr"] for r in rows])), 3),
            )
            for tname, rows in transforms.items()
        },
        cv_means={
            key: round(float(np.mean([r[key] for r in cv_rows])), 3)
            for key in ["h_marg", "h_lin_bits", "h_poly2", "h_knn_ang", "h_knn_bit", "h_gf2_d2", "h_addr_only", "h_addr_B"]
        },
        cv_per_k=cv_rows,
        elapsed_s=round(time.time() - t0, 2),
    )
    return summary

# ============================================================================
# PART 3: EXACT KICKMIX V2 CONDITIONED-GATE SIMULATOR & CIRCUITS.PY:465 AUDIT
# ============================================================================

class KickmixCondSim:
    """Exact branch-enumerating Kickmix v2 simulator matching circuits.py:465 & SPEC_VQCC.md."""
    TOFFOLI_OPS = frozenset({"CCX", "CCZ", "CSWAP"})

    def __init__(self, nq: int, nb: int):
        self.nq = nq
        self.nb = nb

    def run_all_branches(self, ops: list[tuple], n_in: int, target_fn, expect_phase_zero: bool = True):
        """Exhaustively simulate EVERY (2^n_in inputs) x (2^n_hmr measurement outcomes)!"""
        hmr_count = sum(1 for op in ops if op[0] == "HMR")
        n_states = 1 << n_in
        n_meas = 1 << hmr_count
        total_toffoli_exec = 0
        total_branches = n_states * n_meas
        output_errors = 0
        ancilla_errors = 0
        phase_errors = 0

        for x in range(n_states):
            for meas in range(n_meas):
                q = [(x >> i) & 1 for i in range(n_in)] + [0] * (self.nq - n_in)
                b = [0] * self.nb
                cond_stack = []
                phase = 0  # mod 2 half-turns
                hmr_idx = 0
                tof_this = 0

                for op in ops:
                    name = op[0]
                    if name == "PUSH_CONDITION":
                        cond_stack.append(b[op[1]])
                        continue
                    if name == "POP_CONDITION":
                        cond_stack.pop()
                        continue
                    # Extract optional inline condition ('if', b_id) at end of op
                    c_bit = None
                    args = op[1:]
                    if len(args) >= 2 and args[-2] == "if":
                        c_bit = args[-1]
                        args = args[:-2]
                    active = all(cond_stack) and (c_bit is None or b[c_bit] == 1)
                    if not active:
                        if name == "HMR":
                            hmr_idx += 1  # still consume bit index consistently if static
                        continue

                    if name in self.TOFFOLI_OPS:
                        tof_this += 1

                    if name == "X":
                        q[args[0]] ^= 1
                    elif name == "CX":
                        q[args[1]] ^= q[args[0]]
                    elif name == "SWAP":
                        q[args[0]], q[args[1]] = q[args[1]], q[args[0]]
                    elif name == "CCX":
                        q[args[2]] ^= (q[args[0]] & q[args[1]])
                    elif name == "CSWAP":
                        if q[args[0]]:
                            q[args[1]], q[args[2]] = q[args[2]], q[args[1]]
                    elif name == "NEG":
                        phase ^= 1
                    elif name == "Z":
                        phase ^= q[args[0]]
                    elif name == "CZ":
                        phase ^= (q[args[0]] & q[args[1]])
                    elif name == "CCZ":
                        phase ^= (q[args[0]] & q[args[1]] & q[args[2]])
                    elif name == "HMR":
                        qv = q[args[0]]
                        m_bit = (meas >> hmr_idx) & 1
                        hmr_idx += 1
                        b[args[1]] = m_bit
                        phase ^= (qv & m_bit)
                        q[args[0]] = 0
                    elif name == "BIT_STORE0":
                        b[args[0]] = 0
                    elif name == "BIT_STORE1":
                        b[args[0]] = 1
                    elif name == "BIT_INVERT":
                        b[args[0]] ^= 1
                    else:
                        raise ValueError(f"Unsupported op {op}")

                total_toffoli_exec += tof_this
                exp_q = target_fn(x)
                if q[:n_in] != exp_q:
                    output_errors += 1
                if any(q[n_in:]):
                    ancilla_errors += 1
                if expect_phase_zero and phase != 0:
                    phase_errors += 1

        return dict(
            n_in=n_in, n_hmr=hmr_count, total_branches=total_branches,
            mean_toffoli=total_toffoli_exec / total_branches,
            static_toffoli=sum(1 for op in ops if op[0] in self.TOFFOLI_OPS),
            output_errors=output_errors, ancilla_errors=ancilla_errors, phase_errors=phase_errors,
        )

def audit_part3():
    results = {}

    # Gadget 1: Degree-3 early-eviction uncompute via CCZ if b (0.5 mean T!)
    # Inputs: x0=q0, x1=q1, x2=q2, out=q3 (compute out ^= x0 & x1 & x2, evict u=x0&x1 early while t=u&x2 lives!)
    # Qubits: q0,q1,q2,q3 (in/out), q4=u, q5=t -> wait: after evicting u (q4), q4 is FREE while t (q5) stays live!
    ops_g1 = [
        ("CCX", 0, 1, 4),             # u = x0 & x1 (1.0 T)
        ("CCX", 4, 2, 5),             # t = u & x2  (1.0 T)
        ("HMR", 4, 0),                # evict u early! -> b0 (0 T)
        ("CZ", 0, 1, "if", 0),        # repair u kickback (0 T) -> q4 is NOW CLEAN & FREE while t=q5 lives!
        ("CX", 5, 3),                 # use t on output (0 T)
        ("HMR", 5, 1),                # uncompute t -> b1 (0 T)
        ("CCZ", 0, 1, 2, "if", 1),    # degree-3 repair! (0.5 mean T!)
    ]
    sim1 = KickmixCondSim(6, 2)
    res_g1 = sim1.run_all_branches(
        ops_g1, 4,
        lambda x: [(x >> 0) & 1, (x >> 1) & 1, (x >> 2) & 1, ((x >> 3) & 1) ^ (((x >> 0) & 1) & ((x >> 1) & 1) & ((x >> 2) & 1))]
    )
    assert res_g1["output_errors"] == 0 and res_g1["ancilla_errors"] == 0 and res_g1["phase_errors"] == 0
    assert abs(res_g1["mean_toffoli"] - 2.5) < 1e-12
    results["gadget1_deg3_ccz_if"] = res_g1

    # Gadget 2: Batched K-ancilla shared-factor degree-3 uncompute (mean uncompute = 1 - 2^{-K} T!)
    batched = {}
    for K_anc in (1, 2, 3, 4):
        # Inputs: x0=q0, x1=q1, z_0..z_{K-1} = q2..q_{K+1}, out_0..out_{K-1} = q_{K+2}..q_{2K+1}
        # Scratch: u = q_{2K+2}, t_0..t_{K-1} = q_{2K+3}..q_{3K+2}
        # Wait: keep n_in small by just checking phase-free identity on inputs (x0, x1, z_0..z_{K-1})!
        # n_in = 2 + K; scratch: u = 2+K, t_0..t_{K-1} = 3+K .. 2+2K
        u_q = 2 + K_anc
        t_qs = [3 + K_anc + j for j in range(K_anc)]
        ops = [("CCX", 0, 1, u_q)]  # 1.0 T
        for j in range(K_anc):
            ops.append(("CCX", u_q, 2 + j, t_qs[j]))  # K_anc T
        # Evict u early (0 T)
        ops.append(("HMR", u_q, 0))
        ops.append(("CZ", 0, 1, "if", 0))
        # Now uncompute all K_anc cubic ancillas t_j = x0 & x1 & z_j simultaneously!
        # b_1..b_K = HMR outcomes; b_any = b_{K+1} = OR(b_1..b_K)
        b_any = K_anc + 1
        ops.append(("BIT_STORE0", b_any))
        for j in range(K_anc):
            ops.append(("HMR", t_qs[j], j + 1))
            ops.append(("BIT_STORE1", b_any, "if", j + 1))
        # Accumulate Z_sum = XOR_{j: b_{j+1}=1} z_j onto t_qs[0] (which was just reset to |0>!)
        for j in range(K_anc):
            ops.append(("CX", 2 + j, t_qs[0], "if", j + 1))
        ops.append(("CCZ", 0, 1, t_qs[0], "if", b_any))
        for j in range(K_anc):
            ops.append(("CX", 2 + j, t_qs[0], "if", j + 1))
        sim_b = KickmixCondSim(3 + 2 * K_anc, K_anc + 2)
        res_b = sim_b.run_all_branches(ops, 2 + K_anc, lambda x, n=2+K_anc: [(x >> i) & 1 for i in range(n)])
        uncomp_T = res_b["mean_toffoli"] - (1 + K_anc)
        expected_uncomp = 1.0 - 2.0 ** (-K_anc)
        assert res_b["output_errors"] == 0 and res_b["ancilla_errors"] == 0 and res_b["phase_errors"] == 0
        assert abs(uncomp_T - expected_uncomp) < 1e-12
        res_b["uncompute_mean_toffoli"] = uncomp_T
        res_b["expected_1_minus_2mK"] = expected_uncomp
        batched[f"K={K_anc}"] = res_b
    results["gadget2_batched_shared_factor"] = batched

    # Gadget 3: Degree-4 phase repair via PUSH_CONDITION if b (1.0 mean T vs 2.0 deterministic!)
    # Inputs: x0..x3 = q0..q3; scratch: u=q4 (x0&x1), v=q5 (x2&x3), t=q6 (u&v)
    # Evict u and v early (0 T), then uncompute t via PUSH_CONDITION if b_t: CCX x0,x1,q4; CCZ q4,x2,x3; HMR q4 b3; CZ x0,x1 if b3; POP!
    ops_g3 = [
        ("CCX", 0, 1, 4),          # u = x0&x1 (1.0 T)
        ("CCX", 2, 3, 5),          # v = x2&x3 (1.0 T)
        ("CCX", 4, 5, 6),          # t = u&v   (1.0 T)
        ("HMR", 4, 0), ("CZ", 0, 1, "if", 0),
        ("HMR", 5, 1), ("CZ", 2, 3, "if", 1),
        ("HMR", 6, 2),             # b2: kickback x0&x1&x2&x3
        ("PUSH_CONDITION", 2),
        ("CCX", 0, 1, 4),          # 0.5 mean T!
        ("CCZ", 4, 2, 3),          # 0.5 mean T!
        ("HMR", 4, 3),             # executed only when b2=1 -> kickback b3*(x0&x1)
        ("CZ", 0, 1, "if", 3),     # cancels kickback when b2=1 & b3=1
        ("POP_CONDITION",),
    ]
    sim3 = KickmixCondSim(7, 4)
    res_g3 = sim3.run_all_branches(ops_g3, 4, lambda x: [(x >> i) & 1 for i in range(4)])
    assert res_g3["output_errors"] == 0 and res_g3["ancilla_errors"] == 0 and res_g3["phase_errors"] == 0
    assert abs((res_g3["mean_toffoli"] - 3.0) - 1.0) < 1e-12
    res_g3["uncompute_mean_toffoli"] = res_g3["mean_toffoli"] - 3.0
    results["gadget3_deg4_push_condition"] = res_g3

    # Negative Control: dropping CCZ_IF fails phase on exact 2/32 = 1/16 branches (inputs with x0=x1=x2=1 and b1=1)
    ops_bad = ops_g1[:-1]
    res_bad = sim1.run_all_branches(
        ops_bad, 4,
        lambda x: [(x >> 0) & 1, (x >> 1) & 1, (x >> 2) & 1, ((x >> 3) & 1) ^ (((x >> 0) & 1) & ((x >> 1) & 1) & ((x >> 2) & 1))]
    )
    assert res_bad["phase_errors"] > 0
    results["negative_control_dropped_ccz_if"] = res_bad

    # Exact k=0 terminal cubic-span audit on H=185 (base9 = {1, a3..a10})
    H = 185
    base = [(1 << H) - 1] + [sum((((h >> j) & 1) << h) for h in range(H)) for j in range(8)]
    def span_dim(vecs):
        S = {}
        for v in vecs:
            x = v
            while x:
                p = x.bit_length() - 1
                if p in S: x ^= S[p]
                else: S[p] = x; break
        return len(S)
    nc = base[1:]  # 8 non-constant address bits
    quad_vecs = list(base) + [a & b for a, b in itertools.combinations(nc, 2)]
    cubic_vecs = list(quad_vecs) + [a & b & c for a, b, c in itertools.combinations(nc, 3)]
    quart_vecs = list(cubic_vecs) + [a & b & c & d for a, b, c, d in itertools.combinations(nc, 4)]
    results["k0_H185_base9_spans"] = dict(
        H=H, n_base=9, n_pending=78,
        dim_linear=span_dim(base),
        dim_quad=span_dim(quad_vecs),
        dim_cubic=span_dim(cubic_vecs),
        dim_quartic=span_dim(quart_vecs),
        pending_plus_quad=78 + span_dim(quad_vecs),
        pending_plus_cubic=78 + span_dim(cubic_vecs),
        pending_plus_quartic=78 + span_dim(quart_vecs),
        zero_anchor_cubic_peel_possible=(78 + span_dim(cubic_vecs) > H),
    )
    return results

def main():
    t0 = time.time()
    print("=== PART 2: CROSS-BATCH CONDITIONAL ENTROPY & NONLINEAR PREDICTABILITY ===")
    p2 = {}
    for name, path in [("#78_base", P78), ("#86_f10", P86), ("#83_v7best", P83)]:
        res = analyze_table_part2(name, path)
        p2[name] = res
        print(f"\n--- {name} (t={res['elapsed_s']}s) ---")
        print(f"  Word H (6-bit post-sign): mean={res['mean_word_H_6bit']}, range=[{res['min_word_H_6bit']}, {res['max_word_H_6bit']}]")
        print(f"  Word MI (MM): null_mean={res['shuffle_null_word_MI_mm_mean']} (p95={res['shuffle_null_word_MI_mm_p95']}), "
              f"tree_parent_child_mean={res['tree_parent_child_MI_mm_mean']} (max={res['tree_parent_child_MI_mm_max']}), "
              f"same_lane_adj_mean={res['same_lane_adj_MI_mm_mean']} (max={res['same_lane_adj_MI_mm_max']}), "
              f"all_pairs_mean={res['all_pairs_MI_mm_mean']}")
        print(f"  14-transition Word MI sum: aligned={res['orig_adj_aligned_word_MI_sum']}, hungarian_orig={res['orig_adj_hungarian_word_MI_sum']}, hungarian_DAG_opt={res['dag_opt_hungarian_word_MI_sum']}")
        print(f"  CV 30-bit BCE means (bits/batch): {res['cv_means']}")
        print(f"  Transforms (mean over k=1..14):")
        for tn, tv in res["transform_means"].items():
            print(f"    {tn:16s}: h35={tv['h35']:6.3f} h30={tv['h30']:6.3f} m16_30={tv['m16_30_mean']:5.2f} (min={tv['m16_30_min']:2d}) m16_35={tv['m16_35_mean']:5.2f} lzma={tv['lzma_bpr']:6.3f} b/row")

    print("\n=== PART 3: CIRCUITS.PY:465 MEAN-SHOT CONDITIONAL GATE AUDIT ===")
    p3 = audit_part3()
    for k, v in p3.items():
        print(f"  {k}: {v}")
    print(f"\nTotal Part 2+3 elapsed: {time.time() - t0:.2f}s")

if __name__ == "__main__":
    main()
