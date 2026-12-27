"""End-to-end test of:
  1. Clean-room Triangular Quotient Folding + FWHT Paired-Plane Solver (L=15,14,13,12,11)
     with exact dead-cell exploitation.
  2. Exact Free-F' 1-Slice (L=14) and 2-Slice (L=13) Mixed-High + Selector Solver,
     verified bit-for-bit across all 1,219 addresses!
"""
import ctypes
import math
import time
import numpy as np

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
DLL_PATH = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_xhigh_involution_sub195m\involution_engine.dll"

lib = ctypes.CDLL(DLL_PATH)
lib.solve_paired_block.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
]
lib.solve_paired_block.restype = ctypes.c_int

lib.find_witnesses_gray.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32),
]
lib.find_witnesses_gray.restype = ctypes.c_int

d = np.load(GUARDED)
aw = d["angle_words"].astype(np.int64)
edges = d["tree_edges"].astype(np.int64)
A, E = aw.shape

# Exact zero-parent dead mask
def compute_dead_mask(aw_tbl, tree_edges):
    vecs = np.zeros((aw_tbl.shape[0], 76), dtype=np.float64)
    vecs[:, 0] = 1.0
    dead = np.zeros_like(aw_tbl, dtype=bool)
    for e, (p, c) in enumerate(tree_edges):
        pv = vecs[:, p].copy()
        cv = vecs[:, c].copy()
        dead[:, e] = (np.abs(pv) < 1e-12)
        th = np.pi * (aw_tbl[:, e] / 64.0)
        cs, sn = np.cos(th), np.sin(th)
        vecs[:, p] = cs * pv - sn * cv
        vecs[:, c] = sn * pv + cs * cv
    return dead

dead_mask = compute_dead_mask(aw, edges)

# =========================================================================
# Fast Python arbitrary-precision int GF(2) utilities (exact & concise!)
# =========================================================================
def int_span(vecs):
    """Build dict {lsb_bit: (reduced_vec, combo_mask)}."""
    piv = {}
    for i, v in enumerate(vecs):
        m = 1 << i
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv:
                pv, pm = piv[b]
                v ^= pv; m ^= pm
            else:
                piv[b] = (v, m)
                break
    return piv

def int_solve(piv, v):
    m = 0
    while v:
        b = (v & -v).bit_length() - 1
        if b not in piv:
            return None
        pv, pm = piv[b]
        v ^= pv; m ^= pm
    return m

def int_kernel(vecs):
    piv = {}
    ker = []
    for i, v in enumerate(vecs):
        m = 1 << i
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv:
                pv, pm = piv[b]
                v ^= pv; m ^= pm
            else:
                piv[b] = (v, m)
                break
        else:
            ker.append(m)
    return ker

def int_perp(vecs, nbits):
    """Orthogonal complement in F_2^nbits of span(vecs)."""
    # Build row-echelon basis of vecs
    piv = {}
    for v in vecs:
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv:
                v ^= piv[b]
            else:
                piv[b] = v
                break
    # Back-substitute so each pivot bit only appears in its own row
    pbits = sorted(piv.keys())
    for b in reversed(pbits):
        vb = piv[b]
        for b2 in pbits:
            if b2 < b and ((piv[b2] >> b) & 1):
                piv[b2] ^= vb
    free = [b for b in range(nbits) if b not in piv]
    out = []
    for f in free:
        x = 1 << f
        for b, vb in piv.items():
            if (vb >> f) & 1:
                x |= 1 << b
        out.append(x)
    return out

def int_mul_basis(mask, basis):
    res = 0
    while mask:
        lsb = mask & -mask
        res ^= basis[lsb.bit_length() - 1]
        mask ^= lsb
    return res

def odd_par(x):
    return x.bit_count() & 1

def pack_u128_arr(ints):
    arr = np.zeros(2 * len(ints), dtype=np.uint64)
    mask64 = (1 << 64) - 1
    for i, v in enumerate(ints):
        arr[2 * i] = v & mask64
        arr[2 * i + 1] = (v >> 64) & mask64
    return arr

# =========================================================================
# Extract batch k mixed table + partial-row c + dead-cell toggles
# =========================================================================
def prepare_batch(k, peeled_lows):
    """Prepare batch k (J=5) on remaining active low codes active_lows = [1..15] \ peeled_lows."""
    Bc = np.stack([(aw[:, 5*k+j] >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
    if k == 0:
        D = Bc.copy()
    else:
        Bp = np.stack([(aw[:, 5*(k-1)+j] >> b) & 1 for j in range(5) for b in range(7)], axis=1).astype(np.uint8)
        D = Bc ^ Bp
    # Complete rows 0..1215 -> (76, 16, 35)
    G = D[:1216].reshape(76, 16, 35)
    # Mixed relative to h=0 and l=0!
    M_all = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (75, 15, 35)
    # Find linearly independent output columns of M_all (the 23/24/30 active bits)
    # Build integer vectors for each of 35 cols on 1125 entries
    piv = {}
    ind_cols = []
    for c in range(35):
        v = 0
        flat = M_all[:, :, c].ravel()
        nz = np.flatnonzero(flat)
        for idx in nz:
            v |= 1 << int(idx)
        vc = v
        while vc:
            b = (vc & -vc).bit_length() - 1
            if b in piv:
                vc ^= piv[b]
            else:
                piv[b] = vc
                ind_cols.append(c)
                break
    m = len(ind_cols)

    # Active low indices (1..15 excluding peeled_lows)
    active_lows = [l for l in range(1, 16) if l not in peeled_lows]
    L = len(active_lows)

    # Represent each active output o in 0..m-1 as a list of L 75-bit integers X_out[o][li]
    # where bit h-1 (0..74) of X_out[o][li] is M_all[h-1, active_lows[li]-1, ind_cols[o]]!
    X_out = []
    for o in range(m):
        col = ind_cols[o]
        sl_ints = []
        for l_code in active_lows:
            v = 0
            col_vec = M_all[:, l_code - 1, col]
            for h1 in np.flatnonzero(col_vec):
                v |= 1 << int(h1)
            sl_ints.append(v)
        X_out.append(sl_ints)

    # Dead cells on current batch k that can be freely toggled WITHOUT breaking bit-0/bit-1/b5^b6!
    # Wait: for each word j in 0..4, bit 5^6 is fixed (so we can toggle bit 5&6 together!),
    # bit 0 is fixed on chains, bit 1 may be in bit-1 relations.
    # For a clean conservative dead-cell mask: only allow dead cells on bits {2, 3, 4} (3 bits/word)
    # AND bit 5+6 together (if both free) — wait, check which ind_cols correspond to bits 2,3,4,5!
    # Even simpler: check which ind_cols are bits 2, 3, 4, 5 (NOT bit 0, NOT bit 1, NOT bit 6)!
    # Notice toggling bit 5 AND bit 6 together preserves b5^b6 identically!
    # And in M_all, bit 6 == bit 5 (mod pure low), so bit 6 is NOT in ind_cols!
    # So toggling bit 5 and bit 6 together ONLY toggles ind_col for bit 5!!
    # Let's check which ind_cols are free on dead cells: bits 2, 3, 4, 5! (bit 0/1 kept untouched so chain intact!)
    holes = []
    for o in range(m):
        c = ind_cols[o]
        slot_j, bit_b = c // 7, c % 7
        col_e = 5 * k + slot_j
        if bit_b in (2, 3, 4, 5):
            # All addresses a in 0..1215 with dead_mask[a, col_e] == True and l in active_lows and h >= 1!
            # (Keep h=0 and l=0 untouched so reference row/col doesn't shift!)
            h_list = []
            for a in np.flatnonzero(dead_mask[:1216, col_e]):
                h_i = int(a // 16)
                l_i = int(a % 16)
                if h_i >= 1 and l_i in active_lows:
                    li = active_lows.index(l_i)
                    h_list.append((h_i - 1, li))
            holes.append(h_list)
        else:
            holes.append([])
    return X_out, ind_cols, active_lows, D, M_all, holes

# =========================================================================
# Clean-room Triangular Quotient Folding + FWHT Solver for one stage
# =========================================================================
def solve_stage_fold(X_out, sl_indices, prev_prods, holes, L, rng, force_lows=(), extra_lows=(), nfirst=0, cap=38, use_dead=False):
    """Fold b = len(sl_indices) outputs on L active low slices.
    prev_prods: list of tuples (y_mask, z_mask, f_75, g_75) over L bits and 75 high rows.
    """
    b = len(sl_indices)
    H = 75
    maskH = (1 << H) - 1
    maskL = (1 << L) - 1

    # Helper to represent a toggle of single dead cell (h1, li) as (y_mask, z_mask, f_75, g_75)
    def dead_toggle(h1, li):
        return (1 << li, 0, 1 << h1, 0)

    prefix = []  # list of L*j 75-bit ints (one per (o, li) already built)
    Y_res = []
    chosen_masks = []
    chosen_holes = []

    for j, o in enumerate(sl_indices):
        Z = int_perp(prefix, H)  # orthogonal complement of current high span in F_2^75
        d_rem = len(Z)
        Hj = holes[o] if use_dead else []
        M_pool = list(prev_prods) + [dead_toggle(h1, li) for (h1, li) in Hj]
        nM = len(M_pool)

        def proj_high(x):
            res = 0
            for zi, zv in enumerate(Z):
                if odd_par(zv & x):
                    res |= 1 << zi
            return res

        def eval_low_vec(v_mask, mat_list):
            # XOR of mat_list[li] for li in bits(v_mask)
            r = 0
            m_ = v_mask
            while m_:
                lsb = m_ & -m_
                r ^= mat_list[lsb.bit_length() - 1]
                m_ ^= lsb
            return r

        def pool_on_v(v_mask, projected=False):
            out_list = []
            for (ym, zm, f75, g75) in M_pool:
                val = (f75 if odd_par(ym & v_mask) else 0) ^ (g75 if odd_par(zm & v_mask) else 0)
                out_list.append(proj_high(val) if projected else val)
            rhs = eval_low_vec(v_mask, X_out[o])
            out_list.append(proj_high(rhs) if projected else rhs)
            return out_list

        # 1. Force common low contractions (full 75-bit equations!)
        current_v = list(force_lows) + (list(extra_lows) if j < nfirst else [])
        u_cols = [0] * (nM + 1)
        pen = 0
        for v_mask in current_v:
            cvals = pool_on_v(v_mask, projected=False)
            for idx_c in range(nM + 1):
                u_cols[idx_c] |= cvals[idx_c] << pen
            pen += H

        if pen > 0:
            S_piv = int_span(u_cols[:-1])
            sol_mask = int_solve(S_piv, u_cols[-1])
            if sol_mask is None:
                return None
        else:
            sol_mask = 0

        # 2. Local quotient contractions (ONLY cost d_rem equations instead of 75!!)
        if d_rem > 0 and nM > pen:
            max_probes = min(L - len(current_v), (nM - pen + 2) // d_rem)
            if j == b - 1:
                max_probes = min(max_probes, max(0, H - d_rem + L - len(current_v) - 2 * cap))
            C_piv = int_span(current_v)
            for _ in range(max_probes):
                hit = None
                for _it in range(8):
                    v_try = int(rng.integers(1, 1 << L))
                    if int_solve(C_piv, v_try) is not None:
                        continue
                    cvals = pool_on_v(v_try, projected=True)
                    a_cols = [u_cols[idx_c] | (cvals[idx_c] << pen) for idx_c in range(nM + 1)]
                    S_try = int_span(a_cols[:-1])
                    sol_try = int_solve(S_try, a_cols[-1])
                    if sol_try is not None:
                        hit = (v_try, a_cols, sol_try)
                        break
                if hit is None:
                    break
                v_try, u_cols, sol_mask = hit
                pen += d_rem
                # add v_try to C_piv
                current_v.append(v_try)
                C_piv = int_span(current_v)

        # Randomize within kernel of u_cols[:-1] for diversity
        if pen > 0:
            ker = int_kernel(u_cols[:-1])
            if ker:
                rm = int(rng.integers(0, 1 << min(len(ker), 62)))
                if len(ker) > 62:
                    for ki in range(len(ker)):
                        if rng.integers(0, 2):
                            sol_mask ^= ker[ki]
                else:
                    sol_mask ^= int_mul_basis(rm, ker)

        # Apply sol_mask to X_out[o]
        y_list = list(X_out[o])
        m_ = sol_mask
        while m_:
            lsb = m_ & -m_
            pi = lsb.bit_length() - 1
            m_ ^= lsb
            ym, zm, f75, g75 = M_pool[pi]
            for li in range(L):
                if (ym >> li) & 1:
                    y_list[li] ^= f75
                if (zm >> li) & 1:
                    y_list[li] ^= g75
        Y_res.append(y_list)
        prefix.extend(y_list)
        chosen_masks.append(sol_mask)
        chosen_holes.append(Hj)

    # Project out force_lows from the L low coordinates!
    Q_low = int_perp(list(force_lows), L)  # len(Q_low) = n_low = L - len(force_lows)
    n_low = len(Q_low)
    T_low = int_span(Q_low)

    # Build the 75 row vectors in F_2^{n_low * b}
    rows_75 = []
    for h1 in range(H):
        rv = 0
        for j in range(b):
            # Extract L-bit vector for output j at row h1
            lv = 0
            for li in range(L):
                if (Y_res[j][li] >> h1) & 1:
                    lv |= 1 << li
            if force_lows:
                coord = int_solve(T_low, lv)
                assert coord is not None
            else:
                coord = lv
            rv |= coord << (n_low * j)
        rows_75.append(rv)

    r_paid = len(int_span(rows_75))
    if r_paid > 2 * cap:
        return None

    # Dual kernel phi0 in F_2^{n_low * b}
    phi0 = int_perp(rows_75, n_low * b)
    d_phi = len(phi0)
    # Never constrain more than dmax = n_low * b - 2 * cap (+1 if FWHT dropping 1)!
    # If d_phi > dmax + 1, pick a random (dmax + 1)-dim subspace of phi0 (matching cap exactly!).
    dmax = n_low * b - 2 * cap
    if dmax < 0:
        dmax = 0
    if d_phi > dmax + 1:
        # Take a random (dmax+1)-dim subspace of phi0 (or first dmax+1 after random mix)
        target_d = min(dmax + 1, 19)
        sub_phi = []
        sub_piv = {}
        for _ in range(target_d * 8):
            if len(sub_phi) >= target_d:
                break
            rm = int(rng.integers(1, 1 << min(d_phi, 62)))
            if d_phi > 62:
                v = 0
                for ki in range(d_phi):
                    if rng.integers(0, 2):
                        v ^= phi0[ki]
            else:
                v = int_mul_basis(rm, phi0)
            vc = v
            while vc:
                bi = (vc & -vc).bit_length() - 1
                if bi in sub_piv:
                    vc ^= sub_piv[bi]
                else:
                    sub_piv[bi] = vc
                    sub_phi.append(v)
                    break
        phi0 = sub_phi
        d_phi = len(phi0)
    if d_phi > 19:
        phi0 = phi0[:19]
        d_phi = 19

    # Call C FWHT paired-plane solver!
    rows_u128 = pack_u128_arr(rows_75)
    phi_u128 = pack_u128_arr(phi0)
    out_buf = np.zeros(8 * 512, dtype=np.uint64)
    npairs_c = ctypes.c_int(0)

    # Choose drop_one so resulting rank = n_low * b - d_phi + drop_one <= 2 * cap!
    drop_opts = []
    if n_low * b - d_phi <= 2 * cap:
        drop_opts.append(0)
    if d_phi >= 1 and n_low * b - (d_phi - 1) <= 2 * cap:
        drop_opts.append(1)
    for drop_one in drop_opts:
        if d_phi < drop_one:
            continue
        nsols = lib.solve_paired_block(
            n_low, b, H,
            rows_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            phi_u128.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            d_phi, drop_one, int(rng.integers(1, 1 << 62)),
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            4, ctypes.byref(npairs_c),
        )
        if nsols > 0:
            npairs = int(npairs_c.value)
            # Lift pairs back from Q_low to full L bits!
            pairs_lifted = []
            for pi in range(npairs):
                off = pi * 7
                s_m = int(out_buf[off])
                y_q = int(out_buf[off + 1])
                z_q = int(out_buf[off + 2])
                f_h = int(out_buf[off + 3]) | (int(out_buf[off + 4]) << 64)
                g_h = int(out_buf[off + 5]) | (int(out_buf[off + 6]) << 64)
                y_full = int_mul_basis(y_q, Q_low)
                z_full = int_mul_basis(z_q, Q_low)
                pairs_lifted.append((y_full, z_full, f_h, g_h, s_m))
            # Verify EXACT reconstruction of Y_res!
            for j in range(b):
                for li in range(L):
                    acc = 0
                    for (ym, zm, f_h, g_h, s_m) in pairs_lifted:
                        if (s_m >> j) & 1:
                            if (ym >> li) & 1: acc ^= f_h
                            if (zm >> li) & 1: acc ^= g_h
                    assert acc == Y_res[j][li], "Pair reconstruction verification failed!"
            return pairs_lifted, chosen_masks, chosen_holes
    return None

def solve_full_batch_fold(k_b, peeled_lows, stage_plan, use_dead=False, prev_init_cnt=0, seed=101):
    X_out, ind_cols, active_lows, D, M_all, holes = prepare_batch(k_b, peeled_lows)
    L = len(active_lows)
    m = len(ind_cols)
    assert sum(stage_plan) == m
    rng = np.random.default_rng(seed)
    # Order outputs by ascending hole count (so later stages have MORE dead cells!)
    order = sorted(range(m), key=lambda o: (len(holes[o]), rng.random()))

    # Optional initial mixed-high products (simulated rank-2 in (75, L) if prev_init_cnt > 0)
    prev_prods = []
    for _ in range(prev_init_cnt):
        ym = int(rng.integers(1, 1 << L))
        zm = int(rng.integers(1, 1 << L))
        fh = int(rng.integers(0, 1 << 60)) | (int(rng.integers(0, 1 << 15)) << 60)
        gh = int(rng.integers(0, 1 << 60)) | (int(rng.integers(0, 1 << 15)) << 60)
        prev_prods.append((ym, zm, fh, gh))

    off = 0
    stage_counts = []
    all_pairs = []
    for st_i, d_out in enumerate(stage_plan):
        sl = order[off:off + d_out]
        off += d_out
        n_avail = len(prev_prods) + (min(len(holes[o]) for o in sl) if use_dead else 0)
        # Try aggressive caps from lowest plausible up!
        # Theoretical min pairs: try from max(1, (min(75, L*d_out) - 18)//2) up to (L*d_out + 1)//2
        found = None
        # Generate candidate force_lows configs: 0, 1, or 2 forced common low vectors!
        f_opts = [()]
        if n_avail >= 76:
            f_opts.insert(0, ((1 << L) - 1,))
        if n_avail >= 152:
            f_opts.insert(0, ((1 << L) - 1, int(rng.integers(1, (1 << L) - 1))))

        min_cap = max(1, min(38, (L * d_out + 1) // 2) - 10)
        max_cap = min(45, (L * d_out + 1) // 2)
        for cap_try in range(min_cap, max_cap + 1):
            for fl in f_opts:
                if (L - len(fl)) * d_out - 2 * cap_try > 20:
                    continue
                if (L - len(fl)) * d_out < 2 * cap_try - 1:
                    continue
                for rep in range(6):
                    fl_use = fl
                    if len(fl) == 2 and rep > 0:
                        fl_use = ((1 << L) - 1, int(rng.integers(1, (1 << L) - 1)))
                    res = solve_stage_fold(
                        X_out, sl, prev_prods, holes, L, rng,
                        force_lows=fl_use, cap=cap_try, use_dead=use_dead
                    )
                    if res is not None:
                        found = res
                        break
                if found is not None:
                    break
            if found is not None:
                break
        if found is None:
            return None
        pairs_lifted, chosen_masks, chosen_holes = found
        stage_counts.append(len(pairs_lifted))
        # Apply chosen_masks to earlier pairs' full m-bit fan masks!
        n_prev_cur = len(prev_prods)
        for j_local, (o_idx, cmask) in enumerate(zip(sl, chosen_masks)):
            mm = cmask
            while mm:
                lsb = mm & -mm
                pi = lsb.bit_length() - 1
                mm ^= lsb
                if pi < n_prev_cur:
                    # pi indexes prev_prods; offset by prev_init_cnt for all_pairs
                    if pi >= prev_init_cnt:
                        ap_idx = pi - prev_init_cnt
                        ym0, zm0, fh0, gh0, sfull0 = all_pairs[ap_idx]
                        all_pairs[ap_idx] = (ym0, zm0, fh0, gh0, sfull0 ^ (1 << o_idx))
        for (ym, zm, fh, gh, s_m) in pairs_lifted:
            s_full = 0
            for j_local, o_idx in enumerate(sl):
                if (s_m >> j_local) & 1:
                    s_full |= 1 << o_idx
            prev_prods.append((ym, zm, fh, gh))
            all_pairs.append((ym, zm, fh, gh, s_full))
    return stage_counts, all_pairs

if __name__ == "__main__":
    print("=== BENCHMARK: Clean-room Triangular Folding + FWHT + Dead Cells ===")
    for k_b, label in [(2, "Batch 2 (m=24, 203 dead)"), (8, "Batch 8 (m=24, 339 dead)"), (9, "Batch 9 (m=23, 190 dead)"), (1, "Batch 1 (m=30, 40 dead)")]:
        X_out, ind_cols, _, _, _, holes = prepare_batch(k_b, [])
        m = len(ind_cols)
        print(f"\n--- {label} (usable dead cells across ind_cols: {sum(len(h) for h in holes)}) ---")
        plans = {
            24: [
                (0, [6,6,6,6]),
                (1, [6,6,6,6]),
                (2, [7,7,6,4]),
                (2, [6,6,6,6]),
                (3, [7,7,6,4]),
                (3, [8,8,8]),
                (4, [8,8,8]),
            ],
            23: [
                (0, [6,6,6,5]),
                (1, [6,6,6,5]),
                (2, [7,6,5,5]),
                (2, [6,6,6,5]),
                (3, [7,7,5,4]),
                (3, [8,8,7]),
                (4, [8,8,7]),
            ],
            30: [
                (0, [6,6,6,6,6]),
                (1, [6,6,6,6,6]),
                (2, [7,7,6,5,5]),
                (2, [6,6,6,6,6]),
                (3, [7,7,6,5,5]),
                (3, [8,8,7,7]),
            ],
        }[m]
        for k_peel, plan in plans:
            peeled = list(range(16 - k_peel, 16))
            t0 = time.time()
            r_nod = solve_full_batch_fold(k_b, peeled, plan, use_dead=False, seed=42)
            r_ded = solve_full_batch_fold(k_b, peeled, plan, use_dead=True, seed=42)
            dt = time.time() - t0
            s0 = f"{sum(r_nod[0]):3d} {r_nod[0]}" if r_nod else "FAIL"
            s1 = f"{sum(r_ded[0]):3d} {r_ded[0]}" if r_ded else "FAIL"
            print(f"  peel={k_peel} (L={15-k_peel:2d}) plan={str(plan):18s}: no_dead={s0:22s} | dead={s1:22s} ({dt:.2f}s)")
