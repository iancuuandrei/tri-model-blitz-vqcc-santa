import ctypes
import math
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
edges = d["tree_edges"].astype(np.int64)
A, E = aw.shape  # 1219, 75

# Exact dead cells (|pv| < 1e-12)
vectors = np.zeros((A, 76), dtype=np.float64)
vectors[:, 0] = 1.0
dead = np.zeros((A, E), dtype=bool)
for e, (p, c) in enumerate(edges):
    pv = vectors[:, p].copy()
    cv = vectors[:, c].copy()
    dead[:, e] = (np.abs(pv) < 1e-12)
    theta = np.pi * (aw[:, e] / 64.0)
    cs, sn = np.cos(theta), np.sin(theta)
    vectors[:, p] = cs * pv - sn * cv
    vectors[:, c] = sn * pv + cs * cv

def gf2_rref(M):
    A_m = M.astype(np.uint8).copy()
    r, c = A_m.shape
    pivs = []
    row = 0
    for j in range(c):
        idx = np.where(A_m[row:, j])[0]
        if len(idx) == 0: continue
        i = row + idx[0]
        if i != row: A_m[[row, i]] = A_m[[i, row]]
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
    r, c = A_mat.shape
    squeeze = (b_mat.ndim == 1)
    b = b_mat[:, None].astype(np.uint8) if squeeze else b_mat.astype(np.uint8)
    m = b.shape[1]
    aug = np.concatenate([A_mat.astype(np.uint8), b], axis=1)
    pivs = []
    row = 0
    for j in range(c):
        idx = np.where(aug[row:, j])[0]
        if len(idx) == 0: continue
        i = row + idx[0]
        if i != row: aug[[row, i]] = aug[[i, row]]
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
    B_cur = np.stack([(aw[:, 5*k+j] >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
    if k == 0:
        D = B_cur
    else:
        B_prev = np.stack([(aw[:, 5*(k-1)+j] >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
        D = B_cur ^ B_prev
    G = D[:1216].reshape(76, 16, 35)
    M_full = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (75, 15, 35)
    _, pivs = gf2_rref(M_full.reshape(1125, 35))
    return M_full[:, :, pivs], pivs, D

def find_paired_basis_for_dual(D_dual, L, d_out, target_rank, rng):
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
    # Sort cands by larger nullity first (or shuffle)
    order = rng.permutation(len(cands))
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

def solve_stage_fast(M_st, prev_mats, rng, n_cands=256):
    """Solve one stage (75, L, d_out) using BOTH:
    (a) Low-slice zeroing (when n_prev >= 75: zero full low slices on ALL d_out outputs!)
    (b) Individual column zeroing (zero single (l, o) columns!)
    (c) High-row annihilation + C-accelerated greedy_dual_subspace!
    Returns best (pairs, S_sol, M_st_adj, L_eff, zeroed_slices).
    """
    H, L, d_out = M_st.shape
    n_prev = len(prev_mats)
    P_stack = np.stack(prev_mats, axis=0) if n_prev > 0 else np.zeros((0, H, L), dtype=np.uint8)

    # Strategy 1: Zero k_zero = n_prev // H FULL low slices across ALL d_out outputs!
    # Wait: if n_prev >= 75, we can zero slice L-1 on ALL d_out outputs (reducing L -> L-1!),
    # AND use remaining (n_prev - 75*k_zero) unknowns to zero extra individual (l, o) columns or high rows!
    best = None

    for mode in ["zero_slices", "high_annih"]:
        M_cur = M_st.copy()
        L_eff = L
        S_sol = np.zeros((n_prev, d_out), dtype=np.uint8)
        if mode == "zero_slices" and n_prev >= H:
            k_z = min(n_prev // H, L - 2)
            # Zero last k_z slices on ALL d_out outputs!
            # System: (k_z * H, n_prev) -> P_stack[:, :, L-k_z:L] transposed!
            A_sys = P_stack[:, :, L - k_z:L].transpose(1, 2, 0).reshape(H * k_z, n_prev)
            B_sys = M_cur[:, L - k_z:L, :].reshape(H * k_z, d_out)
            ok, S_z = gf2_solve(A_sys, B_sys)
            if ok:
                S_sol = S_z
                M_cur ^= (np.einsum("phl,po->hlo", P_stack, S_sol) & 1).astype(np.uint8)
                assert not np.any(M_cur[:, L - k_z:L, :])
                L_eff = L - k_z
                M_cur = M_cur[:, :L_eff, :]
            else:
                continue
        elif mode == "high_annih":
            # Also try zeroing 0 slices + mild high-row annihilation ONLY if it keeps len(K) pairable!
            c_max = min(n_prev // L, H - 1) if n_prev > 0 else 0
            # Actually don't over-annihilate if L*d - (H-c) > L - 2 + d//2 + 3!
            c_cap = max(0, (L - 2 + d_out // 2 + 2) - (L * d_out - H))
            c_try = min(c_max, c_cap)
            if c_try > 0:
                U_chk = rng.integers(0, 2, size=(c_try, H), dtype=np.uint8)
                A_sys = (np.einsum("rh,phl->rlp", U_chk, P_stack) & 1).reshape(c_try * L, n_prev)
                B_sys = (np.einsum("rh,hlo->rlo", U_chk, M_cur) & 1).reshape(c_try * L, d_out)
                ok, S_a = gf2_solve(A_sys, B_sys)
                if ok:
                    S_sol = S_a
                    M_cur ^= (np.einsum("phl,po->hlo", P_stack, S_sol) & 1).astype(np.uint8)
        else:
            continue

        # Now find paired basis for M_cur (H, L_eff, d_out)!
        M_flat = M_cur.reshape(H, L_eff * d_out)
        K = gf2_nullspace(M_flat)
        nK = len(K)
        if nK == 0:
            pairs = find_paired_basis_for_dual(K, L_eff, d_out, L_eff * d_out, rng)
        else:
            # First test full K if small enough
            pairs = None
            if nK <= L_eff - 2 + d_out // 2 + 3:
                pairs = find_paired_basis_for_dual(K, L_eff, d_out, L_eff * d_out - nK, rng)
            if pairs is None:
                # Call C-accelerated greedy_dual_subspace!
                S_all = np.arange(1, 1 << d_out, dtype=np.uint32)
                S_bits = ((S_all[:, None] >> np.arange(d_out, dtype=np.uint32)) & 1).astype(np.uint8)
                pow2L = (1 << np.arange(L_eff, dtype=np.uint32))
                K_3d = K.reshape(nK, L_eff, d_out)
                K_s_bits = (K_3d.reshape(nK * L_eff, d_out) @ S_bits.T) & 1
                K_s_masks = np.ascontiguousarray(
                    (K_s_bits.reshape(nK, L_eff, -1) * pow2L[None, :, None]).sum(axis=1),
                    dtype=np.uint32,
                )
                num_s = len(S_all)
                out_c = np.zeros((nK, nK), dtype=np.uint8)
                best_p_local = None
                for trial in range(4):
                    seed_c = int(rng.integers(1, 1 << 62))
                    chosen = lib.greedy_dual_subspace(
                        K_s_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        nK, num_s, L_eff, nK, n_cands, seed_c,
                        out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    )
                    D_all = (out_c[:chosen] @ K) & 1
                    # Binary/reverse search largest prefix that yields a paired basis
                    for cd in range(chosen, -1, -1):
                        if best_p_local is not None and (L_eff * d_out - cd + 1) // 2 >= len(best_p_local):
                            break
                        res = find_paired_basis_for_dual(D_all[:cd], L_eff, d_out, L_eff * d_out - cd, rng)
                        if res is not None:
                            if best_p_local is None or len(res) < len(best_p_local):
                                best_p_local = res
                            break
                pairs = best_p_local
        if pairs is not None:
            # Pad y, z back to full L if L_eff < L
            full_pairs = []
            for y, z, s in pairs:
                yf = np.zeros(L, dtype=np.uint8); yf[:L_eff] = y
                zf = np.zeros(L, dtype=np.uint8); zf[:L_eff] = z
                full_pairs.append((yf, zf, s))
            if best is None or len(full_pairs) < len(best[0]):
                best = (full_pairs, S_sol, M_cur, L_eff, mode)
    return best

def run_staged(M_ind, L_rem, stages, prev_init=0, seed=42):
    rng = np.random.default_rng(seed)
    H, _, m_tot = M_ind.shape
    M = M_ind[:, :L_rem, :].copy()
    prev_mats = []
    for _ in range(prev_init):
        f = rng.integers(0, 2, size=H, dtype=np.uint8)
        g = rng.integers(0, 2, size=H, dtype=np.uint8)
        y = rng.integers(0, 2, size=L_rem, dtype=np.uint8)
        z = rng.integers(0, 2, size=L_rem, dtype=np.uint8)
        prev_mats.append(((f[:, None] & y[None, :]) ^ (g[:, None] & z[None, :])).astype(np.uint8))
    off = 0
    counts = []
    modes = []
    for d_out in stages:
        M_st = M[:, :, off:off + d_out].copy()
        off += d_out
        res = solve_stage_fast(M_st, prev_mats, rng)
        pairs, S_sol, M_cur, L_eff, mode = res
        # Reconstruct exact f_i, g_i and append to prev_mats!
        P = len(pairs)
        F_feat = np.zeros((2 * P, L_eff * d_out), dtype=np.uint8)
        for i, (y, z, s) in enumerate(pairs):
            F_feat[2 * i] = np.outer(y[:L_eff], s).ravel()
            F_feat[2 * i + 1] = np.outer(z[:L_eff], s).ravel()
        ok, C_sol = gf2_solve(F_feat.T, M_cur.reshape(H, L_eff * d_out).T)
        assert ok
        for i, (y, z, s) in enumerate(pairs):
            f_i = C_sol[2 * i]; g_i = C_sol[2 * i + 1]
            mat_i = ((f_i[:, None] & y[None, :]) ^ (g_i[:, None] & z[None, :])).astype(np.uint8)
            prev_mats.append(mat_i)
        counts.append(P)
        modes.append(f"{mode}({L_eff})")
    return counts, modes

print("=== Testing C-accelerated Bilinear Solver with Low-Slice Zeroing ===")
for k_b, label in [(2, "Batch 2 (m=24)"), (9, "Batch 9 (m=23)"), (1, "Batch 1 (m=30)")]:
    M_ind, _, _ = extract_batch_mixed(k_b)
    m = M_ind.shape[2]
    print(f"\n--- {label} ---")
    cfgs = {
        24: [(15, [6,6,6,6]), (14, [6,6,6,6]), (14, [7,6,6,5]), (13, [7,7,7,3]), (13, [7,7,6,4]), (12, [7,7,7,3]), (12, [8,8,8]), (11, [8,8,8])],
        23: [(15, [6,6,6,5]), (14, [6,6,6,5]), (13, [7,7,7,2]), (13, [7,7,5,4]), (12, [7,7,7,2]), (12, [8,8,7]), (11, [8,8,7])],
        30: [(15, [6,6,6,6,6]), (14, [6,6,6,6,6]), (13, [7,7,7,7,2]), (12, [7,7,7,7,2]), (12, [8,8,8,6]), (11, [8,8,8,6])],
    }[m]
    for L_rem, st in cfgs:
        t0 = time.time()
        c0, m0 = run_staged(M_ind, L_rem, st, prev_init=0, seed=7)
        c24, m24 = run_staged(M_ind, L_rem, st, prev_init=24, seed=7)
        dt = time.time() - t0
        print(f"  L={L_rem:2d} {str(st):16s}: W0={sum(c0):3d} {c0} {m0} | W24={sum(c24):3d} {c24} ({dt:.2f}s)")
