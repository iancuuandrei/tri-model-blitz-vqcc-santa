"""Deep audit of guarded.npz structure, mixed-precision Givens sensitivity, and FeMoCo76o113e FCIDUMP spectral/sparse/low-R structure."""
import json
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.dfthc_math import (
    evaluate_dfthc_angle_words,
    reconstruct_u_vectors,
    symmetric_from_lower,
)
from dfthcsos.scoreinfra.reference import (
    UPPER_ENERGY,
    check_fcidump,
    load_factorization,
    load_fixed_shifts,
    load_reference,
)
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

def load_inputs_pure(path):
    params = load_factorization(path)
    params.update(load_fixed_shifts())
    ref = load_reference(check_fcidump())
    w = np.asarray(params["W"], dtype=np.float64)
    W = np.asarray(params["H2_I"], dtype=np.float64) - np.sum(w, axis=1)
    S = np.asarray(symmetric_from_lower(params["Hsym_lower"], 76), dtype=np.float64)
    beta_1 = float(params["H1_I"]) - 0.5 * float(np.trace(S))
    return {"params": params, "ref": ref, "w": w, "W": W, "S": S, "beta_1": beta_1, "energy_upper": UPPER_ENERGY}

def evaluate_words_pure(inp, words, edges, brot):
    return evaluate_dfthc_angle_words(
        words, inp["w"], inp["W"], inp["S"], inp["beta_1"], inp["ref"],
        brot=brot, tree_edges=edges, energy_upper=inp["energy_upper"],
    )

GUARDED = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_dualsubspace_sub3250\guarded.npz")
OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_chem_neon_xhigh_paradigm")


def gf2_rref_relations(mat: np.ndarray):
    """Find all row dependencies (left nullspace) of binary matrix mat (m, n)."""
    m, n = mat.shape
    # Pack each row into a Python int!
    rows = []
    for i in range(m):
        packed = np.packbits(mat[i].astype(np.uint8), bitorder="little").tobytes()
        rows.append((int.from_bytes(packed, "little"), 1 << i))
    pivots = {}  # bit -> (val, comb_mask)
    rels = []
    for val, comb in rows:
        while val:
            p = val.bit_length() - 1
            entry = pivots.get(p)
            if entry is None:
                pivots[p] = (val, comb)
                break
            pval, pcomb = entry
            val ^= pval
            comb ^= pcomb
        else:
            # Dependency found!
            idxs = [i for i in range(m) if (comb >> i) & 1]
            rels.append(idxs)
    return len(pivots), rels


def compute_edge_amplitudes(words: np.ndarray, edges: np.ndarray, brot: int = 7):
    """Compute incoming parent amplitude |v[parent]| at each of the 75 Givens edges across all 1219 rows."""
    A, M = words.shape
    N = M + 1
    angles = words / float(1 << (brot - 1))
    vectors = np.zeros((A, N), dtype=np.float64)
    vectors[:, 0] = 1.0
    amp_rms = np.zeros(M, dtype=np.float64)
    amp_max = np.zeros(M, dtype=np.float64)
    amp_zero_count = np.zeros(M, dtype=np.int64)
    for k, (p, c) in enumerate(edges):
        pv = vectors[:, p].copy()
        cv = vectors[:, c].copy()
        # Incoming amplitude of (p, c): note child c is 0 before this edge!
        assert np.all(cv == 0.0), f"Child {c} nonzero at edge {k}!"
        amp_rms[k] = float(np.sqrt(np.mean(pv ** 2)))
        amp_max[k] = float(np.max(np.abs(pv)))
        amp_zero_count[k] = int(np.sum(np.abs(pv) < 1e-12))
        th = np.pi * angles[:, k]
        co = np.cos(th)
        si = np.sin(th)
        vectors[:, p] = co * pv
        vectors[:, c] = si * pv
    return amp_rms, amp_max, amp_zero_count, vectors


def main():
    d = np.load(GUARDED, allow_pickle=False)
    words = d["angle_words"].astype(np.int64)
    edges = d["tree_edges"].astype(np.int64)
    A, M = words.shape
    brot = 7

    print("=== 1. EXACT ANATOMY OF ALL 140 LINEAR RELATIONS IN guarded.npz (525 -> 385) ===")
    # Extract mixed matrix of all 525 raw bits (complete banks 0..75, 1216 rows)
    n_banks = A // 16
    raw_bits = np.zeros((A, M * brot), dtype=np.uint8)
    for col in range(M):
        for b in range(brot):
            raw_bits[:, col * brot + b] = (words[:, col] >> b) & 1
    Br = raw_bits[:n_banks * 16].reshape(n_banks, 16, M * brot)
    Mr = Br[1:, 1:, :] ^ Br[1:, :1, :] ^ Br[:1, 1:, :] ^ Br[:1, :1, :]
    Mflat = Mr.transpose(2, 0, 1).reshape(M * brot, -1)

    rk, rels = gf2_rref_relations(Mflat)
    print(f"Global mixed rank = {rk}, total relations = {len(rels)} (525 - {rk} = {525 - rk})")
    # Classify relations!
    same_col_56 = []
    two_col_same_bit = []
    multi_bit_rels = []
    for rel in rels:
        pairs = [(idx // 7, idx % 7) for idx in rel]
        if len(pairs) == 2 and pairs[0][0] == pairs[1][0] and {pairs[0][1], pairs[1][1]} == {5, 6}:
            same_col_56.append(pairs)
        elif len(pairs) == 2 and pairs[0][1] == pairs[1][1]:
            two_col_same_bit.append(pairs)
        else:
            multi_bit_rels.append(pairs)
    print(f"  bit5==bit6 same-col relations: {len(same_col_56)}")
    print(f"  2-col same-bit relations:      {len(two_col_same_bit)}")
    for p in two_col_same_bit[:20]:
        print("    2-col:", p)
    print(f"  multi-bit / other relations:   {len(multi_bit_rels)}")
    for p in multi_bit_rels:
        print("    multi:", p)

    # Also check WITHIN EACH BATCH k=0..14 (on B_k ^ B_{k-1}) what exact relations drop rank from 30 -> 24 or 23!!
    print("\n--- Per-batch delta (B_k ^ B_{k-1}) exact relations beyond bit5==bit6 ---")
    for k in range(15):
        cur = words[:, k * 5:(k + 1) * 5]
        delta = cur.copy() if k == 0 else (cur ^ words[:, (k - 1) * 5:k * 5])
        bits = np.zeros((A, 35), dtype=np.uint8)
        for j in range(5):
            for b in range(7):
                bits[:, j * 7 + b] = (delta[:, j] >> b) & 1
        Bb = bits[:n_banks * 16].reshape(n_banks, 16, 35)
        Mb = Bb[1:, 1:, :] ^ Bb[1:, :1, :] ^ Bb[:1, 1:, :] ^ Bb[:1, :1, :]
        Mf = Mb.transpose(2, 0, 1).reshape(35, -1)
        brk, brels = gf2_rref_relations(Mf)
        nontriv = []
        for rel in brels:
            pairs = [(idx // 7, idx % 7) for idx in rel]
            if len(pairs) == 2 and pairs[0][0] == pairs[1][0] and {pairs[0][1], pairs[1][1]} == {5, 6}:
                continue
            nontriv.append(pairs)
        print(f"  Batch {k:2d} (cols {k*5:2d}..{k*5+4:2d}): rank={brk:2d}, non-(b5=b6) rels ({len(nontriv)}): {nontriv}")

    # =========================================================================
    # 2. EDGE AMPLITUDE PROFILE & QUANTIZATION SENSITIVITY OF ALL 75 EDGES!
    # =========================================================================
    print("\n=== 2. INCOMING AMPLITUDE PROFILE OF ALL 75 EDGES IN guarded.npz ===")
    amp_rms, amp_max, amp_zero, vecs = compute_edge_amplitudes(words, edges, brot)
    print(f"Total dead cells (incoming amp == 0): {int(amp_zero.sum())} / {A*M} ({100*amp_zero.sum()/(A*M):.2f}%)")
    print("Per-batch mean RMS incoming amplitude (cols 5k..5k+4):")
    for k in range(15):
        sl = slice(k * 5, (k + 1) * 5)
        print(f"  Batch {k:2d} (cols {k*5:2d}..{k*5+4:2d}): rms={[round(x, 3) for x in amp_rms[sl]]}  dead={amp_zero[sl].tolist()}")
    order_amp = np.argsort(amp_rms)
    print("\n15 LOWEST RMS-amplitude edges:", [(int(i), round(float(amp_rms[i]), 4), int(amp_zero[i])) for i in order_amp[:15]])
    print("15 HIGHEST RMS-amplitude edges:", [(int(i), round(float(amp_rms[i]), 4), int(amp_zero[i])) for i in order_amp[-15:]])

    # Load real FeMoCo76o113e FCIDUMP and measure EXACT baseline + sensitivity to dropping bit 0 (6-bit) on subsets of edges!
    print("\n=== 3. REAL FeMoCo76o113e FCIDUMP: EXACT MIXED-PRECISION & SPECTRAL ANALYSIS ===")
    inputs = load_inputs_pure(GUARDED)
    m0 = evaluate_words_pure(inputs, words, edges, brot)
    print(f"Baseline guarded.npz: e1={1e3*m0['error_1']:.6f} mHa, e2={1e3*m0['error_2']:.6f} mHa, lam_eff={m0['lambda_eff']:.6f}")

    # Measure exact Delta-e2 when rounding EACH individual column col to 6-bit (even integer) or 5-bit (mult of 4)!
    # Fast incremental check? No, let's build the exact shifted target M (2926 x 2926) in packed symmetric form!
    N = 76
    tei = inputs["ref"]["tei"]
    S = inputs["S"]
    # M[p,q,r,s] = tei[p,q,r,s] + 0.5*(S[p,q]*I[r,s] + I[p,q]*S[r,s])
    # Pack symmetric pairs (i >= j) with off-diag * sqrt(2) -> exact isometric Frobenius norm!
    ri, ci = np.tril_indices(N)
    n_pairs = len(ri)  # 2926
    scale = np.where(ri == ci, 1.0, math.sqrt(2.0))

    # Build M_pack (2926, 2926) in float64 using vectorized indexing!
    M_pack = tei[ri[:, None], ci[:, None], ri[None, :], ci[None, :]].astype(np.float64)
    # Add S (x) I / 2 + I (x) S / 2
    s_vec = S[ri, ci]
    i_vec = (ri == ci).astype(np.float64)
    M_pack += 0.5 * (np.outer(s_vec, i_vec) + np.outer(i_vec, s_vec))
    M_pack *= np.outer(scale, scale)

    # Check exact eigenvalues of M_pack (2926 x 2926) -> takes ~1.5 seconds!
    evals = np.linalg.eigvalsh(M_pack)
    evals_desc = evals[::-1]
    norm_M2 = float(np.sum(evals ** 2))
    pos_evals = evals_desc[evals_desc > 0]
    neg_evals = evals[evals < 0]
    print(f"\nExact FeMoCo76o113e shifted M (2926 x 2926): ||M||_F = {math.sqrt(norm_M2):.6f} Ha")
    print(f"  #pos evals = {len(pos_evals)}, #neg evals = {len(neg_evals)}, min eval = {evals[0]:.6e}, neg norm = {math.sqrt(float(np.sum(neg_evals**2)))*1e3:.4f} mHa")
    print("  Exact PSD rank floor ||M - M_k^+||_F (mHa):")
    for rk_k in [150, 200, 250, 275, 290, 300, 320, 340, 360, 380, 405, 450, 500]:
        rem = norm_M2 - float(np.sum(pos_evals[:rk_k] ** 2))
        print(f"    rank {rk_k:3d}: {math.sqrt(max(0.0, rem))*1e3:7.4f} mHa")

    # =========================================================================
    # 4. TEST PURE-THC (R=1) & SPARSE/LOCALIZED BASIS CAPACITY ON REAL FeMoCo76o113e!
    # =========================================================================
    print("\n=== 4. PURE-THC (R=1) & SPARSE/LOCALIZED BASIS CAPACITY TEST ON REAL FeMoCo76o113e ===")
    # Extract the top-405 eigenvectors of M_pack! Each eigenvector v_c (len 2926) unpacks to a 76x76 symmetric matrix E_c!
    # Inspect:
    #   (a) How sparse/localized are the eigenvectors of E_c (in the FIXED FCIDUMP orbital basis!)?
    #   (b) What is the effective rank of each E_c?
    #   (c) If we take the top K eigenvectors of M_pack, diagonalize each E_c -> vectors u, OR do pivoted Cholesky /
    #       shared THC basis of size B (R=1!!), how small can B be to cover the 405-dim subspace of M_pack to < 15 mHa?!
    evals_full, evecs_full = np.linalg.eigh(M_pack)
    idx_top = np.argsort(evals_full)[::-1]
    top_ev = evals_full[idx_top[:405]]
    top_V = evecs_full[:, idx_top[:405]]  # (2926, 405)

    # Check orbital localization (participation ratio / sparsity of eigenmatrices E_c in fixed FCIDUMP basis!)
    # Unpack top 50 eigenmatrices E_c (76x76) and check their eigenvector sparsity!
    nnz_thresh_1e2 = []
    nnz_thresh_5e2 = []
    eff_ranks_99 = []
    for c in range(100):
        mat = np.zeros((N, N), dtype=np.float64)
        v = top_V[:, c] / scale
        mat[ri, ci] = v
        mat[ci, ri] = v
        ev_m, U_m = np.linalg.eigh(mat)
        # How many eigenvalues capture 99% of ||E_c||_F^2?
        ev_sq = np.sort(ev_m ** 2)[::-1]
        cs = np.cumsum(ev_sq) / np.sum(ev_sq)
        eff_ranks_99.append(int(np.searchsorted(cs, 0.99) + 1))
        # Participation ratio (inverse sum u_i^4) of top 5 eigenvectors of E_c
        top_idx = np.argsort(np.abs(ev_m))[::-1][:5]
        for ti in top_idx:
            u = U_m[:, ti]
            nnz_thresh_1e2.append(int(np.sum(np.abs(u) > 0.01)))
            nnz_thresh_5e2.append(int(np.sum(np.abs(u) > 0.05)))
    print(f"Top-100 eigenmatrices E_c of M: median 99%-energy rank = {np.median(eff_ranks_99):.1f}, mean = {np.mean(eff_ranks_99):.1f}, max = {np.max(eff_ranks_99)}")
    print(f"Eigenvectors of E_c in FIXED FCIDUMP basis: median #entries>|0.01| = {np.median(nnz_thresh_1e2):.1f}/76, >|0.05| = {np.median(nnz_thresh_5e2):.1f}/76")

    # Also check sparsity of guarded.npz's OWN U vectors in the fixed FCIDUMP basis!
    U_pub = d["U"].reshape(-1, N)  # (1143, 76)
    U_pub = U_pub / np.linalg.norm(U_pub, axis=1, keepdims=True)
    pub_gt01 = [int(np.sum(np.abs(u) > 0.01)) for u in U_pub]
    pub_gt05 = [int(np.sum(np.abs(u) > 0.05)) for u in U_pub]
    pub_pr = [float(1.0 / np.sum(u ** 4)) for u in U_pub]
    print(f"guarded.npz U vectors (1143 rows): median #entries>|0.01| = {np.median(pub_gt01):.1f}/76, >|0.05| = {np.median(pub_gt05):.1f}/76, median IPR = {np.median(pub_pr):.1f}/76")

    # CRITICAL TEST FOR R=1 (PURE SINGLE-GROUP THC)!!
    # Take the 1143 vectors of guarded.npz -> form their packed projectors P (1143, 2926)!
    # Check what error ||M - Q Q^T M Q Q^T||_F is achieved by:
    #   (a) Top B vectors selected by pivoted QR on P (R=1 THC with B = 200, 250, 300, 350, 400, 450, 500, 600, 800, 1143!)
    #   (b) Even better: take ALL 76 standard basis vectors e_i PLUS pairwise (e_i +/- e_j)/sqrt(2) OR eigenvectors of top E_c!
    #   WAIT: A pure R=1 THC of size B has span of B rank-1 projectors {u_b u_b^T}, which has dimension <= B in Sym^2(R^76) (dim 2926)!
    #   And for ANY B rank-1 matrices spanning subspace Q of dim <= B, the MINIMUM POSSIBLE e2 of ANY R=1 THC using those B vectors
    #   (with ANY C <= B!) is lower-bounded by ||M - (Q Q^T M Q Q^T)_C^+||_F!
    print("\n--- PURE-THC (R=1) SUBSPACE CAPACITY TEST (using guarded.npz U + eigenmatrix pool + pivoted Cholesky!) ---")
    # Build packed projectors of guarded.npz U (1143, 2926)
    P_pub = (U_pub[:, ri] * U_pub[:, ci]) * scale[None, :]  # (1143, 2926)
    # Also build a pool of eigenvectors from top-80 eigenmatrices E_c (80*20 = 1600 candidate rank-1 vectors!)
    pool_u = [U_pub]
    for c in range(80):
        mat = np.zeros((N, N), dtype=np.float64)
        v = top_V[:, c] / scale
        mat[ri, ci] = v
        mat[ci, ri] = v
        ev_m, U_m = np.linalg.eigh(mat)
        # Take eigenvectors with |ev| > 0.05 * max|ev|
        keep = np.argsort(np.abs(ev_m))[::-1][:25]
        pool_u.append(U_m[:, keep].T)
    U_pool = np.vstack(pool_u)
    U_pool = U_pool / np.linalg.norm(U_pool, axis=1, keepdims=True)
    P_pool = (U_pool[:, ri] * U_pool[:, ci]) * scale[None, :]  # (~3143, 2926)

    # Check how well ALL 1143 guarded.npz vectors span M_pack (if R=1 instead of R=9!)
    # Compute SVD of P_pub and check M_pack projected onto top-k right singular vectors (AND actual greedy subset of B vectors!)
    # Wait: Greedy weighted pivoted-QR selection of B vectors from U_pool to maximize ||Q_B^T M_pack||_F^2 (equivalently capture top-405 weighted V*sqrt(ev)!)
    # Target matrix T_mat = top_V * top_ev[None, :]  (shape 2926 x 405, exact ||M_405||_F^2 = ||T_mat||_F^2)!
    # Note: for a subspace Q of dim B, ||Q Q^T M Q Q^T||_F^2 = ||(Q^T M Q)||_F^2.
    # Let's test ACTUAL B-subsets from U_pub AND from U_pool selected by importance score ||P_i @ T_mat||^2 with Gram-Schmidt orthogonalization!
    T_weighted = top_V * np.sqrt(top_ev)[None, :]  # (2926, 405) -> T_weighted @ T_weighted.T = M_405^+!
    for label, P_cand in [("guarded_U_pool (1143)", P_pub), ("guarded+eig_pool (3143)", P_pool)]:
        # Greedy orthogonal matching pursuit to pick B vectors maximizing ||Q_B^T T_weighted||_F^2
        # Let R_res = T_weighted (2926 x 405). At each step, pick p in P_cand (normalized residual p_perp) maximizing ||p_perp^T R_res||^2!
        # Wait: even simpler & faster: compute scores against full M_405^+ via Gram-Schmidt on P_cand!
        # Wait: updating 3143 vectors against 1 new basis vector is just 1 matvec (3143 x 2926) -> 1ms per step!
        # Let's do B up to 700 (takes < 3 seconds total!)
        P_work = P_cand.copy()
        R_res = T_weighted.copy()  # (2926, 405)
        Q_list = []
        max_B = min(750, P_cand.shape[0])
        checkpoints = [150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 700, 750]
        print(f"\nGreedy R=1 THC basis selection from {label}:")
        # Maintain proj = P_work @ R_res? Better: maintain norm_sq of each candidate P_work[i] and P_work @ R_res!
        # Actually P_work @ R_res only changes by a rank-1 update when we orthogonalize R_res against q!
        # Wait: R_res <- R_res - q (q^T R_res), and P_work <- P_work - (P_work q) q^T!
        # Since P_work is orthogonal to q AND R_res is orthogonal to q, (P_work_new @ R_res_new) = (P_work_old @ R_res_old) - (P_work_old q) (q^T R_res_old)!
        # SO WE NEVER EVEN NEED A MATRIX MULTIPLY INSIDE THE LOOP — JUST ONE RANK-1 UPDATE PER STEP!!
        C_proj = P_work @ R_res  # (M_cand, 405)
        p_norm2 = np.sum(P_work ** 2, axis=1)
        used = np.zeros(P_cand.shape[0], dtype=bool)
        for step in range(1, max_B + 1):
            # Gain of picking candidate i is ||C_proj[i]||^2 / p_norm2[i]
            scores = np.sum(C_proj ** 2, axis=1) / np.maximum(p_norm2, 1e-18)
            scores[used | (p_norm2 < 1e-10)] = -1.0
            best_i = int(np.argmax(scores))
            if scores[best_i] <= 0:
                break
            used[best_i] = True
            q = P_work[best_i] / math.sqrt(p_norm2[best_i])
            Q_list.append(q)
            # Orthogonalize P_work against q
            dots = P_work @ q  # (M_cand,)
            P_work -= np.outer(dots, q)
            p_norm2 = np.maximum(0.0, p_norm2 - dots ** 2)
            # Orthogonalize R_res against q -> update C_proj
            qr = q @ R_res  # (405,)
            C_proj -= np.outer(dots, qr)
            R_res -= np.outer(q, qr)
            if step in checkpoints:
                Q_mat = np.array(Q_list)  # (step, 2926)
                # Exact projection error ||M - (Q^T M Q)_+||_F
                G_sub = Q_mat @ M_pack @ Q_mat.T  # (step, step)
                ev_sub = np.linalg.eigvalsh(G_sub)
                ev_sub_pos = np.sort(ev_sub[ev_sub > 0])[::-1]
                # Full rank (C=step) and C=405 and C=350
                e2_all = math.sqrt(max(0.0, norm_M2 - float(np.sum(ev_sub_pos ** 2)))) * 1e3
                e2_405 = math.sqrt(max(0.0, norm_M2 - float(np.sum(ev_sub_pos[:405] ** 2)))) * 1e3
                e2_350 = math.sqrt(max(0.0, norm_M2 - float(np.sum(ev_sub_pos[:350] ** 2)))) * 1e3
                print(f"  R=1, B={step:3d}: e2_min(C=B)={e2_all:7.3f} mHa, e2(C<=405)={e2_405:7.3f} mHa, e2(C<=350)={e2_350:7.3f} mHa")

    # =========================================================================
    # 5. EXACT BIT-0 / BIT-1 DROPPING SENSITIVITY ON guarded.npz (MIXED PRECISION!)
    # =========================================================================
    print("\n=== 5. MIXED-PRECISION TEST ON guarded.npz (DROPPING BIT 0 ON DEEP/LOW-AMP EDGES!) ===")
    # Sort the 75 edges by amp_rms ascending (deepest leaves first!)
    # Round the bottom k edges to even integers (bit 0 = 0), keeping top 75-k edges unchanged!
    # Also check rounding to nearest even integer: w_even = 2 * round(w / 2) clamped to [0, 126] (or mod 128)!
    for k_drop in [5, 10, 15, 20, 25, 30, 40, 50, 60, 75]:
        w_mod = words.copy()
        drop_cols = order_amp[:k_drop]
        for c in drop_cols:
            # Nearest even integer in [0, 127] (note 127 -> 126 or 0 mod 128 since 128 === 0 mod 2pi!)
            col = w_mod[:, c]
            # round to nearest multiple of 2 mod 128: (col + 1) & 126 -> wait: odd 1->2, 3->4, 127->0!
            # Better: evaluate exact vector error per (row, col) and pick col-1 vs (col+1)%128!
            w_mod[:, c] = (col + (col & 1)) & 126
        m_mod = evaluate_words_pure(inputs, w_mod, edges, brot)
        print(f"  Naive drop bit0 on {k_drop:2d} lowest-amp cols: e1={1e3*m_mod['error_1']:7.3f} mHa, e2={1e3*m_mod['error_2']:7.3f} mHa")

    # Also test: what is the vector perturbation ||u_quant - u_cont|| when quantizing CONTINUOUS guarded.npz U
    # with MIXED PRECISION (7-bit on top K1 edges, 6-bit on middle K2, 5-bit on bottom K3)?!
    # First check: how close are guarded.npz's quantized vectors to guarded.npz's continuous U?
    u_dec = reconstruct_u_vectors(words / 64.0, edges)
    u_pub_2body = d["U"].reshape(-1, N)
    u_pub_2body = u_pub_2body / np.linalg.norm(u_pub_2body, axis=1, keepdims=True)
    # Match sign
    dots = np.sum(u_dec[N:] * u_pub_2body, axis=1)
    u_diff = np.linalg.norm(u_dec[N:] - np.sign(dots)[:, None] * u_pub_2body, axis=1)
    print(f"\nDistance between guarded.npz decoded words and stored U: max={u_diff.max():.6e}, mean={u_diff.mean():.6e}")

    # Test exact sensitivity d(e2)/d(col) by perturbing EACH column col by +/-1 LSB on random half of rows?
    # Even better: compute exact per-column Delta(e2) when rounding col to even (bit0=0) ONE COLUMN AT A TIME!
    col_e2_delta = []
    for c in range(M):
        w_mod = words.copy()
        col = w_mod[:, c]
        w_mod[:, c] = (col & ~1)  # clear bit 0
        m_mod = evaluate_words_pure(inputs, w_mod, edges, brot)
        col_e2_delta.append((c, float(amp_rms[c]), 1e3 * m_mod["error_2"], 1e3 * m_mod["error_1"]))
    col_e2_delta.sort(key=lambda x: x[2])
    print("\n15 LEAST-SENSITIVE columns to clearing bit 0 (col, amp_rms, new_e2_mHa, new_e1_mHa):")
    for row in col_e2_delta[:15]:
        print(f"  col={row[0]:2d} (batch {row[0]//5:2d}): amp_rms={row[1]:.4f}, e2={row[2]:.3f} mHa, e1={row[3]:.3f} mHa")
    print("15 MOST-SENSITIVE columns to clearing bit 0:")
    for row in col_e2_delta[-15:]:
        print(f"  col={row[0]:2d} (batch {row[0]//5:2d}): amp_rms={row[1]:.4f}, e2={row[2]:.3f} mHa, e1={row[3]:.3f} mHa")

    (OUT_DIR / "chem_structure_audit.json").write_text(json.dumps({
        "global_mixed_rank": rk,
        "num_b5_b6_rels": len(same_col_56),
        "num_2col_samebit_rels": len(two_col_same_bit),
        "num_multi_rels": len(multi_bit_rels),
        "dead_cells": int(amp_zero.sum()),
        "col_e2_delta_sorted": col_e2_delta,
    }, indent=2))


if __name__ == "__main__":
    main()
