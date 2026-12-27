import ctypes
import time
import numpy as np

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
DLL_PATH = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_xhigh_involution_sub195m\gf2_fast.dll"

lib = ctypes.CDLL(DLL_PATH)
lib.greedy_dual_subspace.argtypes = [
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint8),
]
lib.greedy_dual_subspace.restype = ctypes.c_int

d = np.load(GUARDED)
aw = d["angle_words"].astype(np.int64)
A, E = aw.shape

def gf2_rref(M):
    A_m = M.astype(np.uint8).copy()
    r, c = A_m.shape
    pivs = []; row = 0
    for j in range(c):
        idx = np.where(A_m[row:, j])[0]
        if len(idx) == 0: continue
        i = row + idx[0]
        if i != row: A_m[[row, i]] = A_m[[i, row]]
        others = np.where(A_m[:, j])[0]; others = others[others != row]
        A_m[others] ^= A_m[row]
        pivs.append(j); row += 1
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
    r, c = A_mat.shape
    squeeze = (b_mat.ndim == 1)
    b = b_mat[:, None].astype(np.uint8) if squeeze else b_mat.astype(np.uint8)
    m = b.shape[1]
    aug = np.concatenate([A_mat.astype(np.uint8), b], axis=1)
    pivs = []; row = 0
    for j in range(c):
        idx = np.where(aug[row:, j])[0]
        if len(idx) == 0: continue
        i = row + idx[0]
        if i != row: aug[[row, i]] = aug[[i, row]]
        others = np.where(aug[:, j])[0]; others = others[others != row]
        aug[others] ^= aug[row]
        pivs.append(j); row += 1
    if np.any(aug[row:, c:]):
        return False, None
    X = np.zeros((c, m), dtype=np.uint8)
    for ri, pc in enumerate(pivs):
        X[pc] = aug[ri, c:]
    return True, (X[:, 0] if squeeze else X)

def extract_batch_mixed(k):
    B_cur = np.stack([(aw[:, 5*k+j] >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
    if k == 0:
        D = B_cur
    else:
        B_prev = np.stack([(aw[:, 5*(k-1)+j] >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
        D = B_cur ^ B_prev
    G = D[:1216].reshape(76, 16, 35)
    M_full = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]
    _, pivs = gf2_rref(M_full.reshape(1125, 35))
    return M_full[:, :, pivs], pivs, D

def find_paired_basis(D_dual, L, d_out, target_rank, rng):
    c_dual = D_dual.shape[0]
    if c_dual == 0:
        pairs = []
        for o in range(d_out):
            s = np.zeros(d_out, dtype=np.uint8); s[o] = 1
            for i in range(0, L, 2):
                y = np.zeros(L, dtype=np.uint8); y[i] = 1
                z = np.zeros(L, dtype=np.uint8); z[(i + 1) % L] = 1
                pairs.append((y, z, s))
        return pairs
    D_3d = D_dual.reshape(c_dual, L, d_out)
    S_all = np.arange(1, 1 << d_out, dtype=np.uint32)
    S_bits = ((S_all[:, None] >> np.arange(d_out, dtype=np.uint32)) & 1).astype(np.uint8)
    Ms_all = ((D_3d.reshape(c_dual * L, d_out) @ S_bits.T) & 1).T.reshape(-1, c_dual, L)
    cands = []
    for idx in range(len(S_all)):
        ns = gf2_nullspace(Ms_all[idx])
        if len(ns) >= 2:
            cands.append((S_bits[idx], ns))
    if not cands:
        return None
    dim = L * d_out
    basis = {}
    pairs = []
    def try_reduce(vec):
        v = vec.copy()
        while True:
            nz = np.flatnonzero(v)
            if len(nz) == 0: return None, -1
            p = int(nz[0])
            if p in basis: v ^= basis[p]
            else: return v, p
    # Prioritize cands with larger nullity first, shuffled within ties
    order = sorted(range(len(cands)), key=lambda i: (-len(cands[i][1]), rng.random()))
    for ci in order:
        s_vec, ns = cands[ci]
        vecs = np.einsum("kl,d->kld", ns, s_vec).reshape(len(ns), dim).astype(np.uint8)
        red = []
        for k in range(len(vecs)):
            rv, p = try_reduce(vecs[k])
            if rv is not None:
                red.append((ns[k], vecs[k]))
        i = 0
        while i < len(red) and len(basis) < target_rank:
            y1, v1 = red[i]; i += 1
            rv1, p1 = try_reduce(v1)
            if rv1 is None: continue
            basis[p1] = rv1
            found2 = False
            for j in range(i, len(red)):
                y2, v2 = red[j]
                rv2, p2 = try_reduce(v2)
                if rv2 is not None:
                    basis[p2] = rv2
                    pairs.append((y1.copy(), y2.copy(), s_vec.copy()))
                    found2 = True
                    break
            if not found2:
                del basis[p1]
        if len(basis) >= target_rank:
            break
    if len(basis) < target_rank:
        for ci in order:
            s_vec, ns = cands[ci]
            vecs = np.einsum("kl,d->kld", ns, s_vec).reshape(len(ns), dim).astype(np.uint8)
            for k in range(len(vecs)):
                rv, p = try_reduce(vecs[k])
                if rv is not None:
                    basis[p] = rv
                    pairs.append((ns[k].copy(), ns[(k + 1) % len(ns)].copy(), s_vec.copy()))
                    break
            if len(basis) >= target_rank:
                break
    return pairs if len(basis) >= target_rank else None

def solve_stage_forced_rank1(M_st, prev_mats, rng, n_cands=256):
    """Exact Forced Same-Slice Rank-1 Dual Contraction!
    Given M_st (H, L, d_out) and prev_mats (n_prev, H, L):
    We have d_out * n_prev unknowns S_sol (n_prev, d_out).
    Force k_f = (d_out * n_prev) // H rank-1 dual constraints w_r = v_r x c_r where
    groups of up to d_out constraints SHARE the SAME low vector v (so each group of d_out
    constraints only costs 1 rank in M_s!!).
    """
    H, L, d_out = M_st.shape
    n_prev = len(prev_mats)
    P_stack = np.stack(prev_mats, axis=0) if n_prev > 0 else np.zeros((0, H, L), dtype=np.uint8)

    k_max = min((d_out * n_prev) // H, (L - 2) * d_out)
    M_cur = M_st.copy()
    S_sol = np.zeros((n_prev, d_out), dtype=np.uint8)
    forced_duals = []  # list of (L*d_out,) uint8 vectors guaranteed in ker(M_cur)!

    if k_max > 0:
        # Build k_f <= k_max rank-1 constraints grouped by shared low vectors v_0, v_1, ...!
        # Pick random independent low vectors v_g in F_2^L, and for each v_g pick up to d_out
        # linearly independent dense output vectors c in F_2^d_out!
        # Wait: if a group uses ALL d_out independent c's for v_g, that simply means
        # M_cur @ v_g == 0 on ALL d_out outputs (requires n_prev >= H for each full group)!
        # Let's build constraints greedily, checking linear solvability!
        n_full_groups = min(n_prev // H, L - 2)
        rem_unk = (n_prev - n_full_groups * H) * d_out
        # Wait: even better! If we solve ALL constraints JOINTLY as ONE linear system of size (k_f * H, d_out * n_prev):
        # Variable ordering: x[o * n_prev + p] = S_sol[p, o].
        # For constraint (v, c): sum_o c_o sum_p S_sol[p, o] (P_stack[p] @ v) = sum_o c_o (M_st[:, :, o] @ v)
        # Notice: P_stack[p] @ v is a vector of length H!
        # Try k_try from k_max down to 0:
        for attempt in range(4):
            # Pick random invertible low basis V_low (L, L) and output basis C_out (d_out, d_out)
            # Make V_low dense so P_stack @ v has full rank H!
            V_low = []
            while len(V_low) < L:
                v = rng.integers(0, 2, size=L, dtype=np.uint8)
                if not v.any(): continue
                cand = np.stack(V_low + [v], axis=0)
                if gf2_rank(cand) > len(V_low):
                    V_low.append(v)
            # Build dense invertible C_out (d_out, d_out)
            C_out = []
            while len(C_out) < d_out:
                c = rng.integers(0, 2, size=d_out, dtype=np.uint8)
                if c.sum() < max(2, d_out // 2): continue
                cand = np.stack(C_out + [c], axis=0)
                if gf2_rank(cand) > len(C_out):
                    C_out.append(c)
            # Order constraints: fill slice V_low[0] with C_out[0..d-1], then V_low[1] with C_out[0..d-1], ...
            vc_list = []
            for g in range(L - 2):
                for oi in range(d_out):
                    vc_list.append((V_low[g], C_out[oi]))
                    if len(vc_list) >= k_max:
                        break
                if len(vc_list) >= k_max:
                    break
            # Build full system for k_max constraints and solve largest solvable prefix!
            solved_k = 0
            for k_try in range(len(vc_list), 0, -1):
                A_big = np.zeros((k_try * H, d_out * n_prev), dtype=np.uint8)
                b_big = np.zeros(k_try * H, dtype=np.uint8)
                for r, (v, c) in enumerate(vc_list[:k_try]):
                    Pv = (np.einsum("phl,l->hp", P_stack, v) & 1)  # (H, n_prev)
                    Mv = (np.einsum("hlo,l,o->h", M_st, v, c) & 1)  # (H,)
                    for o in range(d_out):
                        if c[o]:
                            A_big[r*H:(r+1)*H, o*n_prev:(o+1)*n_prev] = Pv
                    b_big[r*H:(r+1)*H] = Mv
                ok, x_sol = gf2_solve(A_big, b_big)
                if ok:
                    S_sol = x_sol.reshape(d_out, n_prev).T.copy()
                    M_cur = M_st ^ (np.einsum("phl,po->hlo", P_stack, S_sol) & 1).astype(np.uint8)
                    forced_duals = [np.outer(v, c).ravel().astype(np.uint8) for v, c in vc_list[:k_try]]
                    # Verify M_cur @ forced_duals.T == 0!
                    F_chk = np.stack(forced_duals, axis=0)
                    assert not np.any((M_cur.reshape(H, L * d_out) @ F_chk.T) & 1)
                    solved_k = k_try
                    break
            if solved_k == k_max:
                break

    # Now K = ker(M_cur) ALREADY CONTAINS forced_duals (which are ultra-low-rank in M_s!)
    # PLUS natural kernel K_nat of dim (L*d_out - len(forced_duals) - H) (if > 0)!
    # ALWAYS INCLUDE ALL forced_duals in D, and then add as many extra duals from K \ forced_duals as possible!
    M_flat = M_cur.reshape(H, L * d_out)
    K_all = gf2_nullspace(M_flat)
    nK = len(K_all)
    nF = len(forced_duals)
    F_mat = np.stack(forced_duals, axis=0) if nF > 0 else np.zeros((0, L * d_out), dtype=np.uint8)

    # First try ALL of K_all directly!
    pairs = None
    if nK == 0:
        pairs = find_paired_basis(K_all, L, d_out, L * d_out, rng)
    else:
        # How many effective low dims remain? Each full group of d_out reduces L by 1.
        pairs = find_paired_basis(K_all, L, d_out, L * d_out - nK, rng)

    if pairs is None:
        # Find complement of F_mat inside K_all, then greedily add vectors on top of F_mat!
        # Or simpler: start with F_mat, and try adding extra vectors from K_all via greedy search!
        # First test F_mat alone:
        best_p = find_paired_basis(F_mat, L, d_out, L * d_out - nF, rng)
        # Also try adding extra vectors from K_all onto F_mat using C greedy_dual_subspace on the FULL K_all
        #Wait: modify by finding K_extra independent of F_mat, or just run greedy starting from F_mat!
        # Quick Python+C hybrid: compute basis of K_all starting with F_mat!
        S_all = np.arange(1, 1 << d_out, dtype=np.uint32)
        S_bits = ((S_all[:, None] >> np.arange(d_out, dtype=np.uint32)) & 1).astype(np.uint8)
        pow2L = (1 << np.arange(L, dtype=np.uint32))

        # Put F_mat rows first in K_ord, then independent rows of K_all
        K_rows = list(F_mat)
        cur_r = nF
        for row in K_all:
            cand = np.stack(K_rows + [row], axis=0)
            if gf2_rank(cand) > cur_r:
                K_rows.append(row); cur_r += 1
        K_ord = np.stack(K_rows, axis=0)
        K_extra = K_ord[nF:]  # (nE, L*d_out)

        if len(K_extra) > 0:
            # Precompute s-basis after F_mat!
            num_s = len(S_all)
            # Just greedily test adding 1..len(K_extra) rows from K_extra (choosing best of 64 random combos)
            s_basis = np.zeros((num_s, L), dtype=np.uint32)
            s_rank = np.zeros(num_s, dtype=np.int32)
            def push_vec(vec_1d):
                v3d = vec_1d.reshape(L, d_out)
                bits = (v3d @ S_bits.T) & 1
                masks = (bits * pow2L[:, None]).sum(axis=0).astype(np.uint32)
                for si in range(num_s):
                    if s_rank[si] > L - 2: continue
                    val = int(masks[si])
                    while val:
                        b = (val & -val).bit_length() - 1
                        pv = int(s_basis[si, b])
                        if pv: val ^= pv
                        else:
                            s_basis[si, b] = val
                            s_rank[si] += 1
                            break
            for r in range(nF):
                push_vec(F_mat[r])
            # Now run greedy over K_extra!
            nE = len(K_extra)
            Ke_3d = K_extra.reshape(nE, L, d_out)
            Ke_masks = (((Ke_3d.reshape(nE * L, d_out) @ S_bits.T) & 1).reshape(nE, L, -1) * pow2L[None, :, None]).sum(axis=1).astype(np.uint32)
            D_list = list(F_mat)
            pivs_e = {}
            for step in range(nE):
                best_sc = -1; best_info = None
                for t in range(min(64, max(nE, 32))):
                    if step == 0 and t < nE:
                        c = np.zeros(nE, dtype=np.uint8); c[t] = 1
                    else:
                        c = rng.integers(0, 2, size=nE, dtype=np.uint8)
                        if not c.any(): continue
                    cc = c.copy()
                    for p, pr in pivs_e.items():
                        if cc[p]: cc ^= pr
                    nz = np.flatnonzero(cc)
                    if len(nz) == 0: continue
                    vm = np.bitwise_xor.reduce(Ke_masks[np.flatnonzero(c)], axis=0)
                    # Reduce against s_basis (vectorized over s!)
                    v = vm.copy()
                    for b in range(L):
                        has = ((v >> b) & 1).astype(bool) & (s_basis[:, b] != 0)
                        v[has] ^= s_basis[has, b]
                    nr = s_rank + (v != 0).astype(np.int32)
                    alive = (nr <= L - 2)
                    sc = int(np.sum(alive * (L - 1 - nr) * (L - 1 - nr)))
                    if sc > best_sc:
                        best_sc = sc
                        best_info = (c, cc, int(nz[0]), int(np.sum(alive)))
                if best_info is None or best_info[3] == 0:
                    break
                c, cc, piv_e, alive_cnt = best_info
                pivs_e[piv_e] = cc
                vec_new = (c @ K_extra) & 1
                D_list.append(vec_new)
                push_vec(vec_new)
                cd = len(D_list)
                res = find_paired_basis(np.stack(D_list, axis=0), L, d_out, L * d_out - cd, rng)
                if res is not None:
                    if best_p is None or len(res) < len(best_p):
                        best_p = res
                else:
                    break
        pairs = best_p
    return pairs, S_sol, M_cur, nF

def test_batch_forced(k_b, L_rem, stages, prev_init=0, seed=7):
    M_ind, _, _ = extract_batch_mixed(k_b)
    H, _, m = M_ind.shape
    M = M_ind[:, :L_rem, :].copy()
    rng = np.random.default_rng(seed)
    prev_mats = []
    for _ in range(prev_init):
        f = rng.integers(0, 2, size=H, dtype=np.uint8)
        g = rng.integers(0, 2, size=H, dtype=np.uint8)
        y = rng.integers(0, 2, size=L_rem, dtype=np.uint8)
        z = rng.integers(0, 2, size=L_rem, dtype=np.uint8)
        prev_mats.append(((f[:, None] & y[None, :]) ^ (g[:, None] & z[None, :])).astype(np.uint8))
    off = 0
    counts = []
    nFs = []
    for d_out in stages:
        M_st = M[:, :, off:off + d_out].copy()
        off += d_out
        pairs, S_sol, M_cur, nF = solve_stage_forced_rank1(M_st, prev_mats, rng)
        P = len(pairs)
        F_feat = np.zeros((2 * P, L_rem * d_out), dtype=np.uint8)
        for i, (y, z, s) in enumerate(pairs):
            F_feat[2 * i] = np.outer(y, s).ravel()
            F_feat[2 * i + 1] = np.outer(z, s).ravel()
        ok, C_sol = gf2_solve(F_feat.T, M_cur.reshape(H, L_rem * d_out).T)
        assert ok, "Reconstruction failed!"
        # Verify exact reconstruction!
        M_rec = np.zeros_like(M_cur)
        for i, (y, z, s) in enumerate(pairs):
            f_i = C_sol[2 * i]; g_i = C_sol[2 * i + 1]
            mat_i = ((f_i[:, None] & y[None, :]) ^ (g_i[:, None] & z[None, :])).astype(np.uint8)
            M_rec ^= mat_i[:, :, None] & s[None, None, :]
            prev_mats.append(mat_i)
        assert np.array_equal(M_rec, M_cur)
        counts.append(P); nFs.append(nF)
    return counts, nFs

print("=== Testing EXACT Forced Same-Slice Rank-1 Dual Contraction ===")
tests = [
    (2, "Batch 2 (m=24)", [
        (15, [6,6,6,6]), (14, [6,6,6,6]), (13, [7,7,7,3]), (13, [6,6,6,6]),
        (12, [7,7,7,3]), (12, [8,8,8]), (11, [8,8,8]), (10, [9,9,6]),
    ]),
    (9, "Batch 9 (m=23)", [
        (15, [6,6,6,5]), (14, [6,6,6,5]), (13, [7,7,7,2]), (13, [6,6,6,5]),
        (12, [7,7,7,2]), (12, [8,8,7]), (11, [8,8,7]),
    ]),
    (1, "Batch 1 (m=30)", [
        (15, [6,6,6,6,6]), (14, [6,6,6,6,6]), (13, [7,7,7,7,2]),
        (12, [8,8,8,6]), (11, [8,8,8,6]), (10, [9,9,9,3]),
    ]),
]
for k_b, label, cfgs in tests:
    print(f"\n--- {label} ---")
    for L_rem, st in cfgs:
        t0 = time.time()
        c0, f0 = test_batch_forced(k_b, L_rem, st, prev_init=0, seed=7)
        c24, f24 = test_batch_forced(k_b, L_rem, st, prev_init=24, seed=7)
        dt = time.time() - t0
        print(f"  L={L_rem:2d} {str(st):16s}: W0={sum(c0):3d} {c0} (f={f0}) | W24={sum(c24):3d} {c24} (f={f24}) ({dt:.2f}s)")
