import time
import math
import numpy as np

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
d = np.load(GUARDED)
aw = d["angle_words"].astype(np.int64)
edges = d["tree_edges"].astype(np.int64)
A, E = aw.shape  # 1219, 75

def gf2_rref(M):
    A_m = M.astype(np.uint8).copy()
    r, c = A_m.shape
    pivs = []
    row = 0
    for j in range(c):
        idx = np.where(A_m[row:, j])[0]
        if len(idx) == 0:
            continue
        i = row + idx[0]
        if i != row:
            A_m[[row, i]] = A_m[[i, piv if False else row]]
        others = np.where(A_m[:, j])[0]
        others = others[others != row]
        A_m[others] ^= A_m[row]
        pivs.append(j)
        row += 1
    return A_m, pivs

def gf2_nullspace(M):
    R, pivs = gf2_rref(M)
    r, c = R.shape
    piv_set = set(pivs)
    free = [j for j in range(c) if j not in piv_set]
    ns = np.zeros((len(free), c), dtype=np.uint8)
    for k, f in enumerate(free):
        ns[k, f] = 1
        for ri, pc in enumerate(pivs):
            ns[k, pc] = R[ri, f]
    return ns

def gf2_rank(M):
    _, pivs = gf2_rref(M)
    return len(pivs)

def gf2_solve(A_mat, b_mat):
    """Solve A_mat @ X = b_mat over GF(2). Returns (ok, X)."""
    r, c = A_mat.shape
    if b_mat.ndim == 1:
        b = b_mat[:, None].astype(np.uint8)
        squeeze = True
    else:
        b = b_mat.astype(np.uint8)
        squeeze = False
    m = b.shape[1]
    aug = np.concatenate([A_mat.astype(np.uint8), b], axis=1)
    pivs = []
    row = 0
    for j in range(c):
        idx = np.where(aug[row:, j])[0]
        if len(idx) == 0:
            continue
        i = row + idx[0]
        if i != row:
            aug[[row, i]] = aug[[i, row]]
        others = np.where(aug[:, j])[0]
        others = others[others != row]
        aug[others] ^= aug[row]
        pivs.append(j)
        row += 1
    if np.any(aug[row:, c:]):
        return False, None
    X = np.zeros((c, m), dtype=np.uint8)
    for ri, pc in enumerate(pivs):
        X[pc] = aug[ri, c:]
    return True, (X[:, 0] if squeeze else X)

def extract_batch_mixed(k):
    """Return (75, 15, m_rank) reduced independent mixed columns for J=5 batch k,
    plus full (1219, 35) delta table and basis transform."""
    B_cur = np.stack([(aw[:, 5*k+j] >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
    if k == 0:
        D = B_cur
    else:
        B_prev = np.stack([(aw[:, 5*(k-1)+j] >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
        D = B_cur ^ B_prev
    # Extract mixed part on complete rows 0..1215 -> (76, 16, 35)
    G = D[:1216].reshape(76, 16, 35)
    M_full = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (75, 15, 35)
    # Find linearly independent columns of M_full reshaped (1125, 35)
    _, pivs = gf2_rref(M_full.reshape(1125, 35))
    M_ind = M_full[:, :, pivs]  # (75, 15, m_rank)
    return M_ind, pivs, D

def find_paired_basis_for_dual(D_dual, L, d_out, target_rank, rng):
    """Given dual constraints D_dual of shape (c_dual, L*d_out), find P pairs (y_i, z_i, s_i)
    orthogonal to D_dual such that span{y_i x s_i, z_i x s_i} has rank >= target_rank."""
    c_dual = D_dual.shape[0]
    if c_dual == 0:
        # Trivial: pair consecutive low coordinates for each output bit!
        pairs = []
        for o in range(d_out):
            s = np.zeros(d_out, dtype=np.uint8); s[o] = 1
            for i in range(0, L, 2):
                y = np.zeros(L, dtype=np.uint8); y[i] = 1
                z = np.zeros(L, dtype=np.uint8); z[(i + 1) % L] = 1
                pairs.append((y, z, s))
        return pairs
    D_3d = D_dual.reshape(c_dual, L, d_out)  # (c, L, d)
    S_all = np.arange(1, 1 << d_out, dtype=np.uint32)
    S_bits = ((S_all[:, None] >> np.arange(d_out, dtype=np.uint32)) & 1).astype(np.uint8)
    Ms_all = (D_3d.reshape(c_dual * L, d_out) @ S_bits.T) & 1
    Ms_all = Ms_all.T.reshape(-1, c_dual, L)  # (num_s, c, L)

    cands = []
    for idx in range(len(S_all)):
        ns = gf2_nullspace(Ms_all[idx])
        if len(ns) >= 2:
            cands.append((S_bits[idx], ns))
    if not cands:
        return None

    # Greedily add pairs (y x s, z x s) that add +2 to rank!
    # Maintain row-echelon basis of chosen vectors in F_2^{L*d}
    dim = L * d_out
    basis = {}  # piv_col -> row_vec (uint64 packed or uint8)
    pairs = []

    def try_reduce(vec):
        v = vec.copy()
        while True:
            nz = np.flatnonzero(v)
            if len(nz) == 0:
                return None, -1
            p = int(nz[0])
            if p in basis:
                v ^= basis[p]
            else:
                return v, p

    # Shuffle cands for variety
    order = rng.permutation(len(cands))
    # Pass 1: add +2 pairs
    for ci in order:
        s_vec, ns = cands[ci]
        # Form tensor vectors y x s for each y in ns
        vecs = np.einsum("kl,d->kld", ns, s_vec).reshape(len(ns), dim).astype(np.uint8)
        # Find pairs of linearly independent vectors mod basis!
        # Reduce all vecs against current basis
        red = []
        for k in range(len(vecs)):
            rv, p = try_reduce(vecs[k])
            if rv is not None:
                red.append((ns[k], vecs[k], rv, p))
        # Try to extract pairs from red (updating basis as we go)
        i = 0
        while i < len(red) and len(basis) < target_rank:
            # Find first still-independent vector
            y1, v1, rv1, p1 = red[i]
            rv1, p1 = try_reduce(v1)
            i += 1
            if rv1 is None:
                continue
            # Temporarily insert rv1 and search for a second independent vector in red[i:]
            basis[p1] = rv1
            found2 = False
            for j in range(i, len(red)):
                y2, v2, _, _ = red[j]
                rv2, p2 = try_reduce(v2)
                if rv2 is not None:
                    basis[p2] = rv2
                    pairs.append((y1.copy(), y2.copy(), s_vec.copy()))
                    found2 = True
                    break
            if not found2:
                # Roll back p1 in Pass 1 (we only want +2 pairs first!)
                del basis[p1]
        if len(basis) >= target_rank:
            break

    # Pass 2: if target_rank - len(basis) == 1, add 1 single pair!
    if len(basis) < target_rank:
        for ci in order:
            s_vec, ns = cands[ci]
            vecs = np.einsum("kl,d->kld", ns, s_vec).reshape(len(ns), dim).astype(np.uint8)
            for k in range(len(vecs)):
                rv, p = try_reduce(vecs[k])
                if rv is not None:
                    basis[p] = rv
                    # pair with another vector from ns (even if dependent)
                    y2 = ns[(k + 1) % len(ns)]
                    pairs.append((ns[k].copy(), y2.copy(), s_vec.copy()))
                    break
            if len(basis) >= target_rank:
                break

    if len(basis) >= target_rank:
        return pairs
    return None

def test_stage_packing(M_ind, L_slices, stage_sizes, prev_prods_init=0, seed=0):
    """Actually SOLVE all stages of M_ind[:, :L_slices, :] with exact verification!"""
    rng = np.random.default_rng(seed)
    H, L_full, m_tot = M_ind.shape
    L = L_slices
    assert sum(stage_sizes) == m_tot
    M = M_ind[:, :L, :].copy()  # (75, L, m_tot)

    # Simulate prev_prods_init random mixed products (e.g. from mixed high basis!)
    # Actually track real (75, L) matrices for each previous product!
    prev_mats = []
    for _ in range(prev_prods_init):
        # rank-2 mixed product in (75, L)
        f = rng.integers(0, 2, size=H, dtype=np.uint8)
        g = rng.integers(0, 2, size=H, dtype=np.uint8)
        y = rng.integers(0, 2, size=L, dtype=np.uint8)
        z = rng.integers(0, 2, size=L, dtype=np.uint8)
        prev_mats.append(((f[:, None] & y[None, :]) ^ (g[:, None] & z[None, :])).astype(np.uint8))

    col_off = 0
    stage_counts = []
    for st_idx, d_out in enumerate(stage_sizes):
        M_st = M[:, :, col_off:col_off + d_out].copy()  # (75, L, d_out)
        col_off += d_out

        # Step 1: High-row annihilation using prev_mats!
        n_prev = len(prev_mats)
        c_max = min(n_prev // L, H - 1)
        # Try largest c <= c_max that makes linear system solvable
        c_used = 0
        if c_max > 0:
            P_stack = np.stack(prev_mats, axis=0)  # (n_prev, 75, L)
            for c_try in range(c_max, 0, -1):
                # Random full-rank check matrix U (c_try, 75)
                U_chk = rng.integers(0, 2, size=(c_try, H), dtype=np.uint8)
                # Build linear system A_sys (c_try * L, n_prev): entry ((r, l), p) = (U_chk[r] @ P_stack[p, :, l]) & 1
                A_sys = (np.einsum("rh,phl->rlp", U_chk, P_stack) & 1).reshape(c_try * L, n_prev)
                B_sys = (np.einsum("rh,hlo->rlo", U_chk, M_st) & 1).reshape(c_try * L, d_out)
                ok, S_sol = gf2_solve(A_sys, B_sys)
                if ok:
                    # Apply S_sol (n_prev, d_out) to M_st!
                    M_st ^= (np.einsum("phl,po->hlo", P_stack, S_sol) & 1).astype(np.uint8)
                    c_used = c_try
                    break

        M_flat = M_st.reshape(H, L * d_out)
        r_M = gf2_rank(M_flat)
        K = gf2_nullspace(M_flat)  # (L*d - r_M, L*d)
        nK = len(K)
        if nK == 0:
            pairs = find_paired_basis_for_dual(K, L, d_out, L * d_out, rng)
            d_dual_used = 0
        else:
            S_all = np.arange(1, 1 << d_out, dtype=np.uint32)
            S_bits = ((S_all[:, None] >> np.arange(d_out, dtype=np.uint32)) & 1).astype(np.uint8)
            pow2L = (1 << np.arange(L, dtype=np.uint32))
            K_3d = K.reshape(nK, L, d_out)
            K_s_bits = (K_3d.reshape(nK * L, d_out) @ S_bits.T) & 1
            K_s_masks = (K_s_bits.reshape(nK, L, -1) * pow2L[None, :, None]).sum(axis=1).astype(np.uint32)

            pairs = None
            d_dual_used = 0
            if nK <= L - 2 + d_out // 2 + 2:
                res = find_paired_basis_for_dual(K, L, d_out, L * d_out - nK, rng)
                if res is not None:
                    pairs = res
                    d_dual_used = nK

            if pairs is None:
                num_s = len(S_all)
                s_basis = np.zeros((num_s, L), dtype=np.uint32)
                s_rank = np.zeros(num_s, dtype=np.int32)
                D_rows = []
                D_pivs = {}
                best_pairs = None
                best_d_dual = 0

                def add_mask_counts(vec_masks):
                    v = vec_masks.copy()
                    for b in range(L):
                        has_b = ((v >> b) & 1).astype(bool)
                        has_piv = (s_basis[:, b] != 0)
                        both = has_b & has_piv
                        v[both] ^= s_basis[both, b]
                    inc = (v != 0).astype(np.int32)
                    new_r = s_rank + inc
                    alive = (new_r <= L - 2)
                    return int(np.sum(alive * (L - 1 - new_r))), int(np.sum(alive)), v

                def commit_vec(v_red):
                    nz = np.flatnonzero(v_red)
                    for idx in nz:
                        val = int(v_red[idx])
                        lsb = (val & -val).bit_length() - 1
                        s_basis[idx, lsb] = val
                        s_rank[idx] += 1

                n_cand_pool = min(48, max(nK, 24))
                for step in range(nK):
                    best_sc = -1
                    best_cand = None
                    best_vred = None
                    best_alive = 0
                    cands_to_try = []
                    if step == 0:
                        for ki in range(min(nK, 24)):
                            c = np.zeros(nK, dtype=np.uint8); c[ki] = 1
                            cands_to_try.append(c)
                    for _ in range(n_cand_pool):
                        c = rng.integers(0, 2, size=nK, dtype=np.uint8)
                        if c.any():
                            cands_to_try.append(c)
                    for c in cands_to_try:
                        cc = c.copy()
                        for p, row_c in D_pivs.items():
                            if cc[p]:
                                cc ^= row_c
                        nz_c = np.flatnonzero(cc)
                        if len(nz_c) == 0:
                            continue
                        idxs = np.flatnonzero(c)
                        vm = np.bitwise_xor.reduce(K_s_masks[idxs], axis=0)
                        sc, alive, vred = add_mask_counts(vm)
                        if sc > best_sc:
                            best_sc = sc
                            best_alive = alive
                            best_cand = (c, cc, int(nz_c[0]))
                            best_vred = vred
                    if best_cand is None or best_alive == 0:
                        break
                    c, cc, piv_c = best_cand
                    D_pivs[piv_c] = cc
                    D_rows.append((c @ K) & 1)
                    commit_vec(best_vred)
                    cur_d = len(D_rows)
                    if cur_d >= L - 3 or best_alive < (L * d_out - cur_d):
                        D_mat = np.stack(D_rows, axis=0)
                        res = find_paired_basis_for_dual(D_mat, L, d_out, L * d_out - cur_d, rng)
                        if res is not None:
                            best_pairs = res
                            best_d_dual = cur_d
                        elif best_pairs is not None:
                            break
                if best_pairs is None:
                    for cur_d in range(len(D_rows), -1, -1):
                        D_mat = np.stack(D_rows[:cur_d], axis=0) if cur_d > 0 else np.zeros((0, L * d_out), dtype=np.uint8)
                        res = find_paired_basis_for_dual(D_mat, L, d_out, L * d_out - cur_d, rng)
                        if res is not None:
                            best_pairs = res
                            best_d_dual = cur_d
                            break
                pairs = best_pairs
                d_dual_used = best_d_dual
        if pairs is None:
            return None

        # Verify exact reconstruction of M_st using pairs!
        # Build feature matrix F_feat (2*P, L*d_out)
        P = len(pairs)
        F_feat = np.zeros((2 * P, L * d_out), dtype=np.uint8)
        for i, (y, z, s) in enumerate(pairs):
            F_feat[2 * i] = np.outer(y, s).ravel()
            F_feat[2 * i + 1] = np.outer(z, s).ravel()
        # Solve F_feat.T @ C = M_flat.T  -> C (2*P, H)
        ok, C_sol = gf2_solve(F_feat.T, M_flat.T)
        assert ok, "Reconstruction failed!"
        # Extract f_i, g_i (H,) and verify!
        M_rec = np.zeros_like(M_st)
        for i, (y, z, s) in enumerate(pairs):
            f_i = C_sol[2 * i]
            g_i = C_sol[2 * i + 1]
            mat_i = ((f_i[:, None] & y[None, :]) ^ (g_i[:, None] & z[None, :])).astype(np.uint8)
            M_rec ^= mat_i[:, :, None] & s[None, None, :]
            prev_mats.append(mat_i)
        assert np.array_equal(M_rec, M_st), "Mismatch!"
        stage_counts.append((d_out, c_used, r_M, d_dual_used, P))
    return stage_counts

# Run benchmark on Batch 2 (m=24), Batch 9 (m=23), Batch 1 (m=30)!
for k_batch, label in [(2, "Batch 2 (m=24)"), (9, "Batch 9 (m=23)"), (1, "Batch 1 (m=30)")]:
    M_ind, pivs, _ = extract_batch_mixed(k_batch)
    m = M_ind.shape[2]
    print(f"\n=== {label} (verified exact reconstruction!) ===")
    configs = {
        24: [
            (15, [6, 6, 6, 6]),
            (14, [6, 6, 6, 6]),
            (13, [7, 7, 7, 3]),
            (12, [7, 7, 7, 3]),
            (11, [8, 8, 8]),
            (10, [8, 8, 8]),
            (9,  [9, 9, 6]),
            (8,  [10, 10, 4]),
        ],
        23: [
            (15, [6, 6, 6, 5]),
            (14, [6, 6, 6, 5]),
            (13, [7, 7, 7, 2]),
            (12, [7, 7, 7, 2]),
            (11, [8, 8, 7]),
            (10, [8, 8, 7]),
            (9,  [9, 9, 5]),
        ],
        30: [
            (15, [6, 6, 6, 6, 6]),
            (14, [6, 6, 6, 6, 6]),
            (13, [7, 7, 7, 7, 2]),
            (12, [7, 7, 7, 7, 2]),
            (11, [8, 8, 8, 6]),
            (10, [9, 9, 9, 3]),
            (9,  [10, 10, 10]),
        ],
    }[m]
    for L_rem, stages in configs:
        t0 = time.time()
        res = test_stage_packing(M_ind, L_rem, stages, prev_prods_init=0, seed=42)
        dt = time.time() - t0
        if res is None:
            print(f"  L={L_rem:2d} stages={stages}: FAILED ({dt:.2f}s)")
        else:
            W_tot = sum(x[4] for x in res)
            # Also compute with prev_prods_init = 24 (from 24 mixed high products!)
            res24 = test_stage_packing(M_ind, L_rem, stages, prev_prods_init=24, seed=42)
            W_24 = sum(x[4] for x in res24) if res24 else -1
            # Compute selector cost for the 15 - L_rem peeled slices (rough estimate: first slice ~4 sel, rest ceil(76/g))
            peeled = 15 - L_rem
            g = 1 + (2 * W_tot) // m
            sels = 0 if peeled == 0 else (math.ceil(44 / g) + (peeled - 1) * math.ceil(76 / g))
            print(f"  L={L_rem:2d} stages={str(stages):18s}: W={W_tot:3d} (w/24mix={W_24:3d}), per_stage={[x[4] for x in res]}, c_annih={[x[1] for x in res]}, sels_est={sels:2d}, 74+sel+W={74+sels+W_tot:3d} ({dt:.2f}s)")
