# SPDX-License-Identifier: Apache-2.0
"""Clean-room Apache-2.0 3+8 Streaming Involution Compiler for Leader Batches (k in {0, 1, 5, 7, 11})!

Key innovations:
  1. Fast C 3+8 paired-plane solver (solve_38_pairs) over all 2,667 2D subspaces of F_2^7
     targeting 95-96 output writes (d_target = 18..20).
  2. 18-Anchor LIFO Tower (dim 27 -> Anchor*Anchor spans all 153 high rows) + dim(B) >= 77
     1-CCX steered streaming + exact quadratic HMR+CZ live-basis eviction -> ZERO extra high
     recomputations (144 high products for full 153 rows including h=152!) and ZERO extra
     erasure CCX!
  3. Zero-ancilla in-place b5^b6 exposure on k in {1, 5, 7, 11} -> ONLY 1 low CCX!
  4. Verified bit-for-bit symbolically (Forward + Reverse + Zero-Phase) on all 1,219 addresses!
"""
import ctypes
import time
import numpy as np

from kmb_io import CircuitBuilder, encode_kmb, verify_kmb_symbolic
from test_full_2slice_involution import gf2_rref, gf2_rank, gf2_solve, gf2_nullspace


def _v_to_int(v):
    """Pack a 1D binary numpy array into a Python int bitmask (LSB = index 0)."""
    res = 0
    for i in np.flatnonzero(v):
        res |= 1 << int(i)
    return res


def _int_to_v(x, n=153):
    v = np.zeros(n, dtype=np.uint8)
    m = x
    while m:
        lsb = m & -m
        v[lsb.bit_length() - 1] = 1
        m ^= lsb
    return v


def _bit_basis_build(ints):
    """Build pivot dict {piv_bit: (reduced_vec, combo_mask)} for a list of Python ints."""
    piv = {}
    for idx, x in enumerate(ints):
        v = x
        c = 1 << idx
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv:
                pv, pc = piv[b]
                v ^= pv; c ^= pc
            else:
                piv[b] = (v, c)
                break
    return piv


def _bit_basis_solve(piv, target):
    """Solve sum c_i * ints[i] == target using prebuilt pivot dict; returns combo int mask or None."""
    v = target
    c = 0
    while v:
        b = (v & -v).bit_length() - 1
        if b in piv:
            pv, pc = piv[b]
            v ^= pv; c ^= pc
        else:
            return None
    return c


def _bit_perp(ints, n=153):
    """Return list of n-bit ints forming a basis of the orthogonal complement of `ints` in F_2^n."""
    piv = {}
    for x in ints:
        v = x
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv:
                v ^= piv[b]
            else:
                piv[b] = v
                break
    pbits = sorted(piv.keys())
    for b in reversed(pbits):
        vb = piv[b]
        for b2 in pbits:
            if b2 < b and ((piv[b2] >> b) & 1):
                piv[b2] ^= vb
    free_bits = [b for b in range(n) if b not in piv]
    perp = []
    for fb in free_bits:
        w = 1 << fb
        for pb, pv in piv.items():
            if (pv >> fb) & 1:
                w |= 1 << pb
        perp.append(w)
    return perp


def _bit_solve_lin(col_ints, rhs_int):
    """Solve XOR_j c_j * col_ints[j] == rhs_int; returns bitmask c or None."""
    piv = _bit_basis_build(col_ints)
    return _bit_basis_solve(piv, rhs_int)


def _bit_nullspace_cols(col_ints):
    """Return list of bitmasks c (over len(col_ints)) such that XOR_j c_j * col_ints[j] == 0."""
    piv = {}
    ns = []
    for idx, x in enumerate(col_ints):
        v = x
        c = 1 << idx
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv:
                pv, pc = piv[b]
                v ^= pv; c ^= pc
            else:
                piv[b] = (v, c)
                break
        if v == 0:
            ns.append(c)
    return ns


def _odd_par(x):
    return x.bit_count() & 1


def _fast_reduce(piv, x):
    v = x
    while v:
        b = (v & -v).bit_length() - 1
        if b in piv:
            v ^= piv[b]
        else:
            return v, b
    return 0, -1


def _fast_add_count(piv, F, G):
    v1, b1 = _fast_reduce(piv, F)
    if v1 == 0:
        v2, _ = _fast_reduce(piv, G)
        return 0 if v2 == 0 else 1
    v2 = G
    while v2:
        b = (v2 & -v2).bit_length() - 1
        if b in piv:
            v2 ^= piv[b]
        elif b == b1:
            v2 ^= v1
        else:
            return 2
    return 1


def _fast_insert(piv, x):
    v, b = _fast_reduce(piv, x)
    if v:
        piv[b] = v
        return True
    return False

DLL_PATH = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_xhigh_involution_sub195m\involution_engine.dll"
lib = ctypes.CDLL(DLL_PATH)

lib.solve_38_pairs.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
]
lib.solve_38_pairs.restype = ctypes.c_int


def _bits_from_mask(mask, n):
    return [i for i in range(n) if (mask >> i) & 1]


def extract_38_delta(aw, k):
    """Return (prev_5, next_5, D_35, active_cols, inv_mode).
    For k >= 1: b5^b6 is invariant -> expose word_j[5] ^= word_j[6] (5 CNOTs), update 30 cols!
    For k == 0: update the 30 cols, then set word_j[5] ^= word_j[6] ^ b5^b6 (0 CCX for j=0,1,2; 2 CCX for j=3,4)!
    """
    A = aw.shape[0]
    next_5 = aw[:, 5 * k : 5 * k + 5].copy()
    prev_5 = np.zeros_like(next_5) if k == 0 else aw[:, 5 * (k - 1) : 5 * k].copy()
    D_35 = np.zeros((A, 35), dtype=np.uint8)
    for j in range(5):
        diff = prev_5[:, j] ^ next_5[:, j]
        for b in range(7):
            D_35[:, 7 * j + b] = (diff >> b) & 1

    # Active 30 columns: bits {0, 1, 2, 3, 4, 6} of each of the 5 words!
    # (For k >= 1, bit 5 delta == bit 6 delta, so CX(q_b6, q_b5) at entry & exit handles bit 5 at 0 CCX!)
    active_30 = [7 * j + b for j in range(5) for b in (0, 1, 2, 3, 4, 6)]
    return prev_5, next_5, D_35, active_30


def solve_38_paired_writes(D_30, d_target_list=(20, 19, 18, 17, 16), seed=42):
    """Find paired bilinear decomposition of D_30 (1219, 30) on 3+8 (152 complete + 1 partial row h=152).
    Returns list of pairs: (s_u32, y_u8, z_u8, F_153, G_153).
    """
    m = D_30.shape[1]
    assert m == 30
    # Complete rows 0..1215 -> (152, 8, 30)
    G = D_30[:1216].reshape(152, 8, m)
    M = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (151, 7, 30)
    # Flatten to (151, 210) where column l*m + o is M[h-1, l, o]!
    M_flat = M.reshape(151, 7 * m)
    phi0 = gf2_nullspace(M_flat)  # (d_phi, 210)
    d_phi = phi0.shape[0]
    # Pack phi0 into (d_phi, 7) uint32!
    phi_7 = np.zeros((d_phi, 7), dtype=np.uint32)
    weights = (1 << np.arange(m, dtype=np.uint32))
    for l in range(7):
        phi_7[:, l] = (phi0[:, l * m : (l + 1) * m].astype(np.uint32) @ weights).astype(np.uint32)

    out_s = np.zeros(128, dtype=np.uint32)
    out_y = np.zeros(128, dtype=np.uint32)
    out_z = np.zeros(128, dtype=np.uint32)
    npairs_c = ctypes.c_int(0)

    chosen = None
    for dt in d_target_list:
        t0 = time.time()
        restarts = 20 if dt >= 20 else 16
        ok = lib.solve_38_pairs(
            m, d_phi, dt,
            np.ascontiguousarray(phi_7, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            seed + 1000 * dt, restarts,
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(npairs_c),
        )
        if ok:
            npairs = int(npairs_c.value)
            chosen = (dt, npairs, out_s[:npairs].copy(), out_y[:npairs].copy(), out_z[:npairs].copy())
            print(f"    solve_38_pairs hit d_target={dt} -> {npairs} pairs ({time.time()-t0:.2f}s)", flush=True)
            break
    assert chosen is not None, "solve_38_pairs failed!"
    dt, npairs, s_arr, y_arr, z_arr = chosen

    # Build basis matrix B_mat (210, 2*npairs) of columns [s_i (x) y_i, s_i (x) z_i]
    B_mat = np.zeros((7 * m, 2 * npairs), dtype=np.uint8)
    for i in range(npairs):
        sv = int(s_arr[i]); yv = int(y_arr[i]); zv = int(z_arr[i])
        s_bits = np.array([(sv >> o) & 1 for o in range(m)], dtype=np.uint8)
        for l in range(7):
            if (yv >> l) & 1: B_mat[l * m : (l + 1) * m, 2 * i] = s_bits
            if (zv >> l) & 1: B_mat[l * m : (l + 1) * m, 2 * i + 1] = s_bits

    # Solve B_mat @ H_151 = M_flat.T (shape (210, 151)) -> H_151 (2*npairs, 151)!
    ok_h, H_151 = gf2_solve(B_mat, M_flat.T)
    assert ok_h, "Failed to solve H_151!"

    # Also solve partial row h = 152 (l = 1, 2 only! 2*m = 60 equations in 2*npairs >= 190 unknowns!)
    M_152_1 = D_30[1217] ^ D_30[1216] ^ D_30[1] ^ D_30[0]
    M_152_2 = D_30[1218] ^ D_30[1216] ^ D_30[2] ^ D_30[0]
    rhs_152 = np.concatenate([M_152_1, M_152_2], axis=0)  # (60,)
    ok_152, h152_sol = gf2_solve(B_mat[: 2 * m, :], rhs_152)
    assert ok_152, "Failed to solve partial row h=152!"

    # Assemble F_153, G_153 (row 0 = 0, rows 1..151 = H_151, row 152 = h152_sol)!
    pairs = []
    for i in range(npairs):
        F_153 = np.zeros(153, dtype=np.uint8)
        G_153 = np.zeros(153, dtype=np.uint8)
        F_153[1:152] = H_151[2 * i]
        G_153[1:152] = H_151[2 * i + 1]
        F_153[152] = h152_sol[2 * i]
        G_153[152] = h152_sol[2 * i + 1]
        pairs.append((int(s_arr[i]), int(y_arr[i]), int(z_arr[i]), F_153, G_153))
    return pairs


def _compile_38_single(aw, k, pairs_int, seed=42, anc_cfg="a3", pref_bump=0):
    """Single attempt of 3+8 streaming compilation with configurable anchor set (`a3`, `a4`, `a5`) and pref_bump."""
    t0 = time.time()
    prev_5, next_5, D_35, active_30 = extract_38_delta(aw, k)
    D_30 = D_35[:, active_30]
    m = 30
    W_cnt = len(pairs_int)

    # Build 153-row pure-high base B0 = [1, h_0..h_7] (9 vectors as 153-bit ints)
    h_idx = np.arange(153, dtype=np.int64)
    B0_ints = [_v_to_int(np.ones(153, dtype=np.uint8))] + [
        _v_to_int(((h_idx >> i) & 1).astype(np.uint8)) for i in range(8)
    ]

    cb = CircuitBuilder()
    word_q = [11 + c for c in active_30]

    # Step 1: Expose b5^b6 invariants on ALL k (for k==0, entry CX(b6,b5) + exit b5^=b5^b6 + CX(b6,b5) makes k==0 an EXACT involution!)
    for j in range(5):
        cb.add("CX", 11 + 7 * j + 6, 11 + 7 * j + 5)

    if k >= 1:
        q_a0a1, q_a0a2, q_a1a2 = 11 + 5, 11 + 7 + 5, 11 + 14 + 5
        q_a0a1a2 = 46
        cb.add("CCX", q_a0a1, 2, q_a0a1a2)  # 1 low CCX!
        low_uncomp = [(q_a0a1a2, [q_a0a1], 0, [2], 0)]
        free_scratch = list(range(47, 128))  # 81 high scratch qubits!
    else:
        q_a0a1, q_a0a2, q_a1a2, q_a0a1a2 = 46, 47, 48, 49
        cb.add("CCX", 0, 1, q_a0a1)
        cb.add("CCX", 0, 2, q_a0a2)
        cb.add("CCX", 1, 2, q_a1a2)
        cb.add("CCX", q_a0a1, 2, q_a0a1a2)
        low_uncomp = [
            (q_a0a1a2, [q_a0a1], 0, [2], 0),
            (q_a1a2, [1], 0, [2], 0),
            (q_a0a2, [0], 0, [2], 0),
            (q_a0a1, [0], 0, [1], 0),
        ]
        free_scratch = list(range(50, 128))  # 78 high scratch qubits!

    # Build 8-dim low truth table matrix L_mat (8, 8)
    l_idx = np.arange(8, dtype=np.int64)
    low_qubits = [None, 0, 1, 2, q_a0a1, q_a0a2, q_a1a2, q_a0a1a2]
    L_mat = np.stack([
        np.ones(8, dtype=np.uint8),
        ((l_idx >> 0) & 1).astype(np.uint8),
        ((l_idx >> 1) & 1).astype(np.uint8),
        ((l_idx >> 2) & 1).astype(np.uint8),
        (((l_idx >> 0) & 1) & ((l_idx >> 1) & 1)).astype(np.uint8),
        (((l_idx >> 0) & 1) & ((l_idx >> 2) & 1)).astype(np.uint8),
        (((l_idx >> 1) & 1) & ((l_idx >> 2) & 1)).astype(np.uint8),
        (((l_idx >> 0) & 1) & ((l_idx >> 1) & 1) & ((l_idx >> 2) & 1)).astype(np.uint8),
    ], axis=1)

    def low_mask_to_form(mask_7):
        vec = np.zeros(8, dtype=np.uint8)
        for l in range(7):
            if (mask_7 >> l) & 1:
                vec[l + 1] = 1
        ok, c = gf2_solve(L_mat, vec)
        assert ok
        return int(c[0]), [low_qubits[i] for i in range(1, 8) if c[i]]

    # Exact final pure_high_rem (30 x 153-bit ints) and pure_low_rem (8, 30)
    pure_high_rem = [0] * m
    for h in range(153):
        row_d = D_30[8 * h] ^ D_30[0]
        for o in range(m):
            if row_d[o]:
                pure_high_rem[o] |= 1 << h
    pure_low_rem = np.zeros((8, m), dtype=np.uint8)
    for l in range(8):
        pure_low_rem[l] = D_30[l]

    for (sv, yv, zv, Fi, Gi) in pairs_int:
        fg = Fi & Gi
        yz = np.zeros(8, dtype=np.uint8)
        for l in range(7):
            if ((yv >> l) & 1) and ((zv >> l) & 1):
                yz[l + 1] = 1
        for o in range(m):
            if (sv >> o) & 1:
                pure_high_rem[o] ^= fg
                pure_low_rem[:, o] ^= yz

    # Step 2: Build A5 (5-bit algebra on h0..h4: 26 products -> dim 35 with B0=[1, h0..h7])!
    # Plus mark 12 LIFO anchor directions (initially inside A5 + outer) that we PREFER not to evict!
    rng = np.random.default_rng(seed + 101 * k)
    live = [{"q": None, "v": B0_ints[0], "perm": True, "anc_id": -1}]
    for i in range(8):
        live.append({"q": 3 + i, "v": B0_ints[1 + i], "perm": True, "anc_id": -1})

    # Step 2: Build A5 on h0..h4 (26 products -> dim 35) + 1 outer anchor -> scaffold=36!
    a5_map = {0: (None, B0_ints[0])}
    for b in range(5):
        a5_map[1 << b] = (3 + b, B0_ints[1 + b])
    a5_list = [a5_map[0]] + [a5_map[1 << b] for b in range(5)]
    n_high_created = 0
    for sz in range(2, 6):
        for mask in range(1, 32):
            if mask.bit_count() != sz:
                continue
            lsb = mask & -mask
            rest = mask ^ lsb
            q1, v1 = a5_map[lsb]
            q2, v2 = a5_map[rest]
            q_new = free_scratch.pop(0)
            cb.add("CCX", q1, q2, q_new)
            v_new = v1 & v2
            a5_map[mask] = (q_new, v_new)
            a5_list.append((q_new, v_new))
            live.append({"q": q_new, "v": v_new, "perm": False, "anc_id": -1})
            n_high_created += 1

    # Anchor configuration (multi-outer breaks the fb + term_new conservation law!):
    #   o33: 3 A5 + 3 outers (|E|=15, qdim=84 > 82 -> term_new==0 EVEN on k==0, scaffold=38!)
    #   o52: 5 A5 + 2 outers (|E|=16, qdim=88 > 83 -> term_new==0 EVEN on k==0, scaffold=37!)
    #   o42: 4 A5 + 2 outers (|E|=15, qdim=80 > 79 -> term_new==0 on k>=1, scaffold=37!)
    #   a3 : 3 A5 + 1 outer  (|E|=13, fallback)
    cfg_table = {
        "o33": ([3, 12, 17], [(1279, 2626), (1620, 1511), (14320, 12443)]),
        "o52": ([3, 12, 17, 6, 24], [(12996, 14639), (20786, 11620)]),
        "o42": ([3, 12, 17, 6], [(4737, 6354), (13658, 3690)]),
        "a3":  ([3, 12, 17], None),
    }
    chosen_pms, outer_pairs = cfg_table[anc_cfg]
    perm_anc_recipes = []
    anc_vs = list(B0_ints)
    anc_qs = [None] + [3 + i for i in range(8)]
    for pm in chosen_pms:
        b1 = (pm & -pm).bit_length() - 1
        b2 = ((pm ^ (1 << b1)) & -(pm ^ (1 << b1))).bit_length() - 1
        qp, vp = a5_map[pm]
        for e in live:
            if e["q"] == qp:
                e["perm"] = True; break
        anc_vs.append(vp)
        anc_qs.append(qp)
        perm_anc_recipes.append((qp, "quad", [3 + b1], 0, [3 + b2], 0))

    if outer_pairs is None:
        q_01, v_01 = a5_map[3]
        q_23, v_23 = a5_map[12]
        q_out1 = free_scratch.pop(0)
        U_o1 = [3 + 5, 3 + 7, q_01]
        V_o1 = [3 + 6, q_23]
        v_o1 = (B0_ints[6] ^ B0_ints[8] ^ v_01) & (B0_ints[7] ^ v_23)
        cb.emit_product_xor(U_o1, 0, V_o1, 0, [q_out1])
        live.append({"q": q_out1, "v": v_o1, "perm": True, "anc_id": len(chosen_pms)})
        anc_vs.append(v_o1); anc_qs.append(q_out1)
        perm_anc_recipes.append((q_out1, "quad", U_o1, 0, V_o1, 0))
        n_high_created += 1
    else:
        for o_i, (m1_o, m2_o) in enumerate(outer_pairs):
            u_v = 0; v_v = 0; U_o1 = []; V_o1 = []
            for b_i in range(len(anc_vs)):
                if (m1_o >> b_i) & 1:
                    u_v ^= anc_vs[b_i]
                    if b_i > 0: U_o1.append(anc_qs[b_i])
                if (m2_o >> b_i) & 1:
                    v_v ^= anc_vs[b_i]
                    if b_i > 0: V_o1.append(anc_qs[b_i])
            q_out1 = free_scratch.pop(0)
            cu_o1 = m1_o & 1; cv_o1 = m2_o & 1
            cb.emit_product_xor(U_o1, cu_o1, V_o1, cv_o1, [q_out1])
            v_o1 = u_v & v_v
            live.append({"q": q_out1, "v": v_o1, "perm": True, "anc_id": len(chosen_pms) + o_i})
            anc_vs.append(v_o1); anc_qs.append(q_out1)
            perm_anc_recipes.append((q_out1, "quad", U_o1, cu_o1, V_o1, cv_o1))
            n_high_created += 1

    soft_anc_qs = set()
    soft_anc_recipes = {}
    if anc_cfg == "a3":
        for pm in [3, 5, 6, 9, 10, 12, 17, 18, 20, 24]:
            if pm in chosen_pms:
                continue
            b1 = (pm & -pm).bit_length() - 1
            b2 = ((pm ^ (1 << b1)) & -(pm ^ (1 << b1))).bit_length() - 1
            qp, _vp = a5_map[pm]
            soft_anc_qs.add(qp)
            soft_anc_recipes[qp] = ([3 + b1], 0, [3 + b2], 0, set())
    assert len(a5_list) == 32
    A5_vecs = [v for (_, v) in a5_list]
    A5_qs = [q for (q, _) in a5_list]

    def _proj_vec(perp_list, x):
        res = 0
        for pi, pv in enumerate(perp_list):
            if _odd_par(pv & x):
                res |= 1 << pi
        return res

    def evict_dynamic(ev_idx):
        """Evict live[ev_idx] using HMR + 1 CZ (when d_rem >= 77) or general quadratic phase in live!"""
        entry = live.pop(ev_idx)
        q_ev = entry["q"]
        target_v = entry["v"]
        assert not entry["perm"]
        d_rem = len(live)
        live_vs = [e["v"] for e in live]
        found_single = False
        if d_rem >= 77:
            perp = _bit_perp(live_vs, 153)
            rhs_p = _proj_vec(perp, target_v)
            for _ in range(20):
                m1 = 0
                for bi in range(d_rem):
                    if rng.integers(0, 2): m1 |= 1 << bi
                u1 = 0
                t1 = m1
                while t1:
                    lb = t1 & -t1; u1 ^= live_vs[lb.bit_length() - 1]; t1 ^= lb
                cols_p = [_proj_vec(perp, u1 & lv) for lv in live_vs]
                m2 = _bit_solve_lin(cols_p, rhs_p)
                if m2 is not None:
                    u2 = 0
                    t2 = m2
                    while t2:
                        lb = t2 & -t2; u2 ^= live_vs[lb.bit_length() - 1]; t2 ^= lb
                    piv_rem = _bit_basis_build(live_vs)
                    cl = _bit_basis_solve(piv_rem, target_v ^ (u1 & u2))
                    assert cl is not None
                    b_m = cb.next_bit; cb.next_bit += 1
                    cb.add("HMR", q_ev, b_m)
                    U = [live[i]["q"] for i in range(1, d_rem) if (m1 >> i) & 1]
                    V = [live[i]["q"] for i in range(1, d_rem) if (m2 >> i) & 1]
                    cb.emit_quad_phase(b_m, U, m1 & 1, V, m2 & 1)
                    if cl & 1: cb.add("NEG", b_m)
                    for i in range(1, d_rem):
                        if (cl >> i) & 1: cb.add("Z", live[i]["q"], b_m)
                    found_single = True
                    break
        if not found_single:
            # General quadratic expansion in remaining `live` (works whenever live*live spans target_v!)
            qvecs = list(live_vs)
            meta = [("const",)] + [("lin", live[i]["q"]) for i in range(1, d_rem)]
            piv_q = _bit_basis_build(qvecs)
            sol_m = _bit_basis_solve(piv_q, target_v)
            if sol_m is None:
                for i in range(1, d_rem):
                    vi = live_vs[i]
                    for j in range(i + 1, d_rem):
                        p = vi & live_vs[j]
                        # Incrementally add to pivot dict!
                        v = p; c = 1 << len(qvecs)
                        while v:
                            b = (v & -v).bit_length() - 1
                            if b in piv_q:
                                pv, pc = piv_q[b]; v ^= pv; c ^= pc
                            else:
                                piv_q[b] = (v, c)
                                break
                        qvecs.append(p)
                        meta.append(("pair", live[i]["q"], live[j]["q"]))
                        if len(piv_q) == 153:
                            break
                    if len(piv_q) == 153:
                        break
                sol_m = _bit_basis_solve(piv_q, target_v)
            assert sol_m is not None, f"Quadratic phase repair failed at d_rem={d_rem}!"
            b_m = cb.next_bit; cb.next_bit += 1
            cb.add("HMR", q_ev, b_m)
            c0 = sol_m & 1
            lin_q = [meta[idx][1] for idx in range(1, d_rem) if (sol_m >> idx) & 1]
            pair_q = []
            mm = sol_m >> d_rem
            idx = d_rem
            while mm:
                lb = mm & -mm
                bi = lb.bit_length() - 1
                pair_q.append((meta[idx + bi][1], meta[idx + bi][2]))
                mm ^= lb
            cb.emit_poly_phase(b_m, c0, lin_q, pair_q)
        free_scratch.append(q_ev)

    def build_one_steered(target_v):
        d_cur = len(live)
        assert d_cur >= 77 and len(free_scratch) >= 1
        live_vs = [e["v"] for e in live]
        perp = _bit_perp(live_vs, 153)
        rhs_p = _proj_vec(perp, target_v)
        rks = []
        for _ in range(250):
            m1 = 0
            for bi in range(d_cur):
                if rng.integers(0, 2): m1 |= 1 << bi
            u1 = 0
            t1 = m1
            while t1:
                lb = t1 & -t1; u1 ^= live_vs[lb.bit_length() - 1]; t1 ^= lb
            cols_p = [_proj_vec(perp, u1 & lv) for lv in live_vs]
            m2 = _bit_solve_lin(cols_p, rhs_p)
            if m2 is not None:
                u2 = 0
                t2 = m2
                while t2:
                    lb = t2 & -t2; u2 ^= live_vs[lb.bit_length() - 1]; t2 ^= lb
                p = u1 & u2
                q_new = free_scratch.pop(0)
                U = [live[i]["q"] for i in range(1, d_cur) if (m1 >> i) & 1]
                V = [live[i]["q"] for i in range(1, d_cur) if (m2 >> i) & 1]
                ccx_used = cb.emit_product_xor(U, m1 & 1, V, m2 & 1, [q_new])
                assert ccx_used == 1
                live.append({"q": q_new, "v": p, "perm": False, "anc_id": -1})
                return
            if len(rks) < 8:
                rks.append((u1.bit_count(), len(_bit_basis_build(cols_p))))
        q_all = list(live_vs)
        for ii in range(1, d_cur):
            for jj in range(ii + 1, d_cur): q_all.append(live_vs[ii] & live_vs[jj])
        q_perp = _bit_perp(q_all, 153)
        print(f"    DEBUG steer fail: d_cur={d_cur}, rank={len(_bit_basis_build(live_vs))}, quad_span={len(_bit_basis_build(q_all))}, q_perp_bits={[ [b for b in range(153) if (qv>>b)&1] for qv in q_perp ]}, len_perp={len(perp)}, sample_rks={rks}, n_em0={n_em0}, em={sum(emitted)}", flush=True)
        raise RuntimeError("Steered 1-CCX synthesis failed!")

    # Step 3: Build U_early = span(B_35, first r writes) with dim(U_early) <= cap_live!
    # Notice: (u + x)(v + y) = u*v + u*y + v*x (mod A5) is 100% LINEAR in (x, y) in A5 x A5 (62-dim rank!),
    # so we can steer DIRECTLY into U_early of dim >= 91 (codim <= 62) starting immediately at d = 35!
    cap_live = 9 + len(free_scratch) + n_high_created  # 90 on k>=1, 87 on k==0!
    emitted = [False] * W_cnt

    def try_emit_ready_writes():
        piv_cur = _bit_basis_build([e["v"] for e in live])
        cnt_now = 0
        for wi, (sv, yv, zv, Fi, Gi) in enumerate(pairs_int):
            if emitted[wi]:
                continue
            cf = _bit_basis_solve(piv_cur, Fi)
            if cf is None:
                continue
            cg = _bit_basis_solve(piv_cur, Gi)
            if cg is None:
                continue
            c_ly, U_ly = low_mask_to_form(yv)
            c_lz, V_lz = low_mask_to_form(zv)
            U_h = [live[i]["q"] for i in range(1, len(live)) if (cg >> i) & 1]
            V_h = [live[i]["q"] for i in range(1, len(live)) if (cf >> i) & 1]
            targets = [word_q[o] for o in range(m) if (sv >> o) & 1]
            cb.emit_product_xor(U_h + U_ly, (cg & 1) ^ c_ly, V_h + V_lz, (cf & 1) ^ c_lz, targets)
            emitted[wi] = True
            cnt_now += 1
        return cnt_now

    # FAST RANDOMIZED GREEDY-SUFFIX ORDERING OF `pairs_int`:
    # Pack linear redundancies into the suffix `S_suf` (starting from permanent anchors `anc_vs`)
    # so after the prefix writes fire at Step 3, dim(perm_anc + S_suf) <= 149 (< 153 -> fb == 0)
    # AND pref_dim <= cap_live!
    base_npref = (cap_live - len(live)) // 2 + pref_bump
    npref_cands = [base_npref, base_npref + 1] if pref_bump == 0 else [base_npref]
    scaf_vs = [e["v"] for e in live]
    best_order = None
    best_key = (999, 999, 999)
    best_suf_rk = 153
    for np_try in npref_cands:
        n_suf_target = W_cnt - np_try
        for tr in range(45):
            rem_idxs = list(range(W_cnt))
            if tr > 0:
                rng.shuffle(rem_idxs)
            suf_idxs = []
            suf_p = {}
            for x in anc_vs:
                _fast_insert(suf_p, x)
            while len(suf_idxs) < n_suf_target:
                best_i = -1; best_add = 9
                for idx in rem_idxs:
                    _, _, _, Fi, Gi = pairs_int[idx]
                    add = _fast_add_count(suf_p, Fi, Gi)
                    if add < best_add:
                        best_add = add; best_i = idx
                        if add == 0: break
                rem_idxs.remove(best_i); suf_idxs.append(best_i)
                _, _, _, Fi, Gi = pairs_int[best_i]
                _fast_insert(suf_p, Fi)
                _fast_insert(suf_p, Gi)
            sr = len(suf_p)
            pref_p = {}
            for x in scaf_vs:
                _fast_insert(pref_p, x)
            for idx in rem_idxs:
                _, _, _, Fi, Gi = pairs_int[idx]
                _fast_insert(pref_p, Fi)
                _fast_insert(pref_p, Gi)
            pd = len(pref_p)
            ovf = max(0, pd - cap_live)
            key = (sr + 2 * ovf, sr, pd)
            if key < best_key:
                best_key = key
                best_suf_rk = sr
                best_order = [pairs_int[i] for i in rem_idxs] + [pairs_int[i] for i in suf_idxs]
            if sr <= 148 and ovf == 0:
                break
        if best_suf_rk <= 148 and best_key[0] == best_suf_rk:
            break
    pairs_int = best_order
    suf_piv = {i: 1 for i in range(best_suf_rk)}

    # Build prefix spans from live
    pref_U = []
    cur_list = [e["v"] for e in live]
    cur_piv = _bit_basis_build(cur_list)
    for wi, (_, _, _, Fi, Gi) in enumerate(pairs_int):
        for v in (Fi, Gi):
            if _bit_basis_solve(cur_piv, v) is None:
                cur_list.append(v)
                cur_piv = _bit_basis_build(cur_list)
        pref_U.append((wi + 1, list(cur_list), len(cur_piv)))

    U_exact_rec = [rec for rec in pref_U if rec[2] <= cap_live][-1]
    U_exact = list(U_exact_rec[1])
    U_exact_piv = _bit_basis_build(U_exact)
    for wi, (_, _, _, Fi, Gi) in enumerate(pairs_int):
        for v in (Fi, Gi):
            if len(U_exact_piv) < cap_live and _bit_basis_solve(U_exact_piv, v) is None:
                U_exact.append(v); U_exact_piv = _bit_basis_build(U_exact)
        if len(U_exact_piv) >= cap_live:
            break
    U_exact_dim = len(U_exact_piv)
    U_89 = list(U_exact)
    U_89_piv = _bit_basis_build(U_89)
    for wi, (_, _, _, Fi, Gi) in enumerate(pairs_int):
        for v in (Fi, Gi):
            if len(U_89_piv) < 89 and _bit_basis_solve(U_89_piv, v) is None:
                U_89.append(v); U_89_piv = _bit_basis_build(U_89)
        if len(U_89_piv) >= 89:
            break
    U_90 = list(U_89)
    U_90_piv = _bit_basis_build(U_90)
    for wi, (_, _, _, Fi, Gi) in enumerate(pairs_int):
        for v in (Fi, Gi):
            if len(U_90_piv) < 90 and _bit_basis_solve(U_90_piv, v) is None:
                U_90.append(v); U_90_piv = _bit_basis_build(U_90)
        if len(U_90_piv) >= 90:
            break
    U_92 = next(P for (_, P, pd) in pref_U if pd >= 92)

    def build_product_A5_steered(U_list):
        """Use (u + x)(v + y) = u*v + u*y + v*x (mod A5) with ANY u, v in span(live[6..8, 35..]) and x, y in A5!"""
        live_vs = [e["v"] for e in live]
        piv_cur = _bit_basis_build(live_vs)
        U_perp = _bit_perp(U_list, 153)
        ext_idxs = [6, 7, 8] + list(range(35, len(live)))
        n_ext = len(ext_idxs)
        for _ in range(300):
            u_m = 0; v_m = 0
            for bi in range(n_ext):
                if rng.integers(0, 2): u_m |= 1 << bi
                if rng.integers(0, 2): v_m |= 1 << bi
            if u_m == 0 or v_m == 0 or u_m == v_m:
                continue
            u_v = 0; v_v = 0
            u_qs = []; v_qs = []
            for bi in range(n_ext):
                idx = ext_idxs[bi]
                if (u_m >> bi) & 1: u_v ^= live[idx]["v"]; u_qs.append(live[idx]["q"])
                if (v_m >> bi) & 1: v_v ^= live[idx]["v"]; v_qs.append(live[idx]["q"])
            # Solve proj(u_v & y) ^ proj(v_v & x) == proj(u_v & v_v) over x, y in A5 (64 vars!)
            cols_64 = [_proj_vec(U_perp, v_v & av) for av in A5_vecs] + [_proj_vec(U_perp, u_v & av) for av in A5_vecs]
            rhs_uv = _proj_vec(U_perp, u_v & v_v)
            piv64 = _bit_basis_build(cols_64)
            sol0 = _bit_basis_solve(piv64, rhs_uv)
            if sol0 is None:
                continue
            ker64 = _bit_nullspace_cols(cols_64)
            for _t in range(8):
                sol = sol0
                for kv in ker64:
                    if rng.integers(0, 2): sol ^= kv
                xm = sol & ((1 << 32) - 1)
                ym = sol >> 32
                xv = 0; yv = 0
                for bi in range(32):
                    if (xm >> bi) & 1: xv ^= A5_vecs[bi]
                    if (ym >> bi) & 1: yv ^= A5_vecs[bi]
                p = (u_v ^ xv) & (v_v ^ yv)
                if _bit_basis_solve(piv_cur, p) is None:
                    q_new = free_scratch.pop(0)
                    U_q = list(u_qs) + [A5_qs[bi] for bi in range(1, 32) if (xm >> bi) & 1]
                    V_q = list(v_qs) + [A5_qs[bi] for bi in range(1, 32) if (ym >> bi) & 1]
                    cb.emit_product_xor(U_q, xm & 1, V_q, ym & 1, [q_new])
                    live.append({"q": q_new, "v": p, "perm": False, "anc_id": -1})
                    return True
        return False

    def build_product_general_steered(U_list):
        d_cur = len(live)
        live_vs = [e["v"] for e in live]
        piv_cur = _bit_basis_build(live_vs)
        U_perp = _bit_perp(U_list, 153)
        for _ in range(300):
            m1 = 0
            for bi in range(d_cur):
                if rng.integers(0, 2): m1 |= 1 << bi
            u1 = 0
            t1 = m1
            while t1:
                lb = t1 & -t1; u1 ^= live_vs[lb.bit_length() - 1]; t1 ^= lb
            cols_p = [_proj_vec(U_perp, u1 & lv) for lv in live_vs]
            ns = _bit_nullspace_cols(cols_p)
            if not ns: continue
            for _t in range(4):
                m2 = 0
                for nv in ns:
                    if rng.integers(0, 2): m2 ^= nv
                if m2 == 0: continue
                u2 = 0
                t2 = m2
                while t2:
                    lb = t2 & -t2; u2 ^= live_vs[lb.bit_length() - 1]; t2 ^= lb
                p = u1 & u2
                if _bit_basis_solve(piv_cur, p) is None:
                    q_new = free_scratch.pop(0)
                    U = [live[i]["q"] for i in range(1, d_cur) if (m1 >> i) & 1]
                    V = [live[i]["q"] for i in range(1, d_cur) if (m2 >> i) & 1]
                    cb.emit_product_xor(U, m1 & 1, V, m2 & 1, [q_new])
                    live.append({"q": q_new, "v": p, "perm": False, "anc_id": -1})
                    return True
        return False

    # Grow live from dim 36 up to cap_live (90 on k>=1, 87 on k==0) staying 100% INSIDE U_exact!
    while len(live) < cap_live:
        d_cur = len(live)
        ok_p = False
        if d_cur >= 153 - U_exact_dim + 1:
            ok_p = build_product_general_steered(U_exact)
        if not ok_p:
            ok_p = build_product_A5_steered(U_exact)
        if not ok_p:
            ok_p = build_product_A5_steered(U_89)
        if not ok_p:
            ok_p = build_product_A5_steered(U_90)
        if not ok_p:
            ok_p = build_product_A5_steered(U_92)
        if not ok_p:
            ok_p = build_product_general_steered(U_92)
        assert ok_p, f"Failed to steer at d={d_cur}"
        n_high_created += 1

    def _drop_soft_anc_if_touched(q_touched):
        if q_touched not in soft_anc_qs:
            return
        to_rm = {q_touched}
        changed = True
        while changed:
            changed = False
            for qa in list(soft_anc_qs):
                if qa not in to_rm and (soft_anc_recipes[qa][4] & to_rm):
                    to_rm.add(qa); changed = True
        for qa in to_rm:
            soft_anc_qs.discard(qa)

    n_em0 = try_emit_ready_writes()
    if n_em0 < 15:
        U_ex_perp = _bit_perp(U_exact, 153)
        for v_need in U_exact:
            piv_cur = _bit_basis_build([e["v"] for e in live])
            if _bit_basis_solve(piv_cur, v_need) is not None:
                continue
            if len(free_scratch) == 0:
                dyn_idxs = [i for i, e in enumerate(live) if not e["perm"]]
                non_anc = [i for i in dyn_idxs if live[i]["q"] not in soft_anc_qs]
                ev_s = -1; sv_s = 0
                for sv in U_ex_perp:
                    hits = [i for i in non_anc if _odd_par(sv & live[i]["v"])] or [i for i in dyn_idxs if _odd_par(sv & live[i]["v"])]
                    if hits:
                        sv_s = sv; ev_s = hits[0]; break
                if ev_s < 0:
                    break
                q_e = live[ev_s]["q"]; v_e = live[ev_s]["v"]
                _drop_soft_anc_if_touched(q_e)
                for j in dyn_idxs:
                    if j != ev_s and _odd_par(sv_s & live[j]["v"]):
                        cb.add("CX", q_e, live[j]["q"]); live[j]["v"] ^= v_e
                        _drop_soft_anc_if_touched(live[j]["q"])
                evict_dynamic(ev_s)
            build_one_steered(v_need)
            n_high_created += 1
        n_em0 += try_emit_ready_writes()

    def evict_one_retired(protect_vecs=()):
        """Priority-1: Evict dynamic non-anchor direction outside span(B0 + soft_anchors + S_fut + protect_vecs)!
        Priority-2: Evict dynamic direction outside span(B0 + S_fut + protect_vecs) (0 recreations!).
        Priority-3: Fallback dense direction outside span(B0 + protect_vecs)."""
        base_fut = [e["v"] for e in live if e["perm"]] + list(protect_vecs)
        for wi, (_, _, _, Fi, Gi) in enumerate(pairs_int):
            if not emitted[wi]:
                base_fut.append(Fi); base_fut.append(Gi)

        # Priority 1: keep ALL surviving soft anchors untouched!
        # If full soft_anc_qs has empty S_perp1, drop ONLY ONE leaf soft anchor at a time instead of wiping all of them!
        def try_evict_protecting(prot_anc_set):
            anc_idxs = [i for i, e in enumerate(live) if (not e["perm"]) and (e["q"] in prot_anc_set)]
            non_anc = [i for i, e in enumerate(live) if (not e["perm"]) and (e["q"] not in prot_anc_set)]
            if not non_anc:
                return False
            fut_p = base_fut + [live[i]["v"] for i in anc_idxs]
            S_p = _bit_perp(fut_p, 153)
            if not S_p:
                return False
            ev = -1; s_vec = 0
            for _ in range(16):
                sv_t = 0
                for sv in S_p:
                    if rng.integers(0, 2): sv_t ^= sv
                if sv_t == 0: continue
                hits = [i for i in non_anc if _odd_par(sv_t & live[i]["v"])]
                if hits:
                    s_vec = sv_t; ev = hits[0]; break
            if ev < 0:
                for sv in S_p:
                    for i in non_anc:
                        if _odd_par(sv & live[i]["v"]):
                            s_vec = sv; ev = i; break
                    if ev >= 0: break
            if ev < 0:
                return False
            q_ev = live[ev]["q"]; v_ev = live[ev]["v"]
            for j in non_anc:
                if j != ev and _odd_par(s_vec & live[j]["v"]):
                    cb.add("CX", q_ev, live[j]["q"])
                    live[j]["v"] ^= v_ev
            for o in range(m):
                if _odd_par(s_vec & pure_high_rem[o]):
                    cb.add("CX", q_ev, word_q[o])
                    pure_high_rem[o] ^= v_ev
            evict_dynamic(ev)
            return True

        if soft_anc_qs:
            if try_evict_protecting(soft_anc_qs):
                return True
            # Find s_vec in S_perp_base that hits the MINIMUM number of surviving soft anchors (0 cascading!)
            S_perp_base = _bit_perp(base_fut, 153)
            dyn_idxs = [i for i, e in enumerate(live) if not e["perm"]]
            anc_idxs = [i for i in dyn_idxs if live[i]["q"] in soft_anc_qs]
            non_anc = [i for i in dyn_idxs if live[i]["q"] not in soft_anc_qs]
            if S_perp_base:
                # Project S_perp_base onto anc_idxs -> find lowest-Hamming-weight nonzero combo!
                k_sp = len(S_perp_base)
                anc_masks = []
                for sv in S_perp_base:
                    am = 0
                    for ai, idx_a in enumerate(anc_idxs):
                        if _odd_par(sv & live[idx_a]["v"]): am |= 1 << ai
                    anc_masks.append(am)
                best_hits = 999; best_sv = 0; best_ev = -1
                if k_sp <= 10:
                    # Exhaustive search over all 2^{k_sp} - 1 combos!
                    for cm in range(1, 1 << k_sp):
                        am = 0; sv = 0
                        t = cm
                        while t:
                            lb = t & -t; bi = lb.bit_length() - 1; t ^= lb
                            am ^= anc_masks[bi]; sv ^= S_perp_base[bi]
                        h_cnt = am.bit_count()
                        if h_cnt < best_hits:
                            hits_na = [i for i in non_anc if _odd_par(sv & live[i]["v"])]
                            ev_c = hits_na[0] if hits_na else next((i for i in dyn_idxs if _odd_par(sv & live[i]["v"])), -1)
                            if ev_c >= 0:
                                best_hits = h_cnt; best_sv = sv; best_ev = ev_c
                                if best_hits == 0: break
                else:
                    for _ in range(512):
                        cm = int(rng.integers(1, 1 << min(k_sp, 30)))
                        am = 0; sv = 0
                        for bi in range(min(k_sp, 30)):
                            if (cm >> bi) & 1: am ^= anc_masks[bi]; sv ^= S_perp_base[bi]
                        h_cnt = am.bit_count()
                        if h_cnt < best_hits:
                            hits_na = [i for i in non_anc if _odd_par(sv & live[i]["v"])]
                            ev_c = hits_na[0] if hits_na else next((i for i in dyn_idxs if _odd_par(sv & live[i]["v"])), -1)
                            if ev_c >= 0:
                                best_hits = h_cnt; best_sv = sv; best_ev = ev_c
                                if best_hits == 0: break
                if best_ev >= 0:
                    q_ev = live[best_ev]["q"]; v_ev = live[best_ev]["v"]
                    _drop_soft_anc_if_touched(q_ev)
                    for j in dyn_idxs:
                        if j != best_ev and _odd_par(best_sv & live[j]["v"]):
                            cb.add("CX", q_ev, live[j]["q"])
                            live[j]["v"] ^= v_ev
                            _drop_soft_anc_if_touched(live[j]["q"])
                    for o in range(m):
                        if _odd_par(best_sv & pure_high_rem[o]):
                            cb.add("CX", q_ev, word_q[o])
                            pure_high_rem[o] ^= v_ev
                    evict_dynamic(best_ev)
                    return True

        anc_live_idxs = [i for i, e in enumerate(live) if (not e["perm"]) and (e["q"] in soft_anc_qs)]
        non_anc_dyn = [i for i, e in enumerate(live) if (not e["perm"]) and (e["q"] not in soft_anc_qs)]

        S_perp = _bit_perp(base_fut, 153)
        dyn_idxs = [i for i, e in enumerate(live) if not e["perm"]]

        def fallback_evict():
            p_list = [e["v"] for e in live if e["perm"]] + list(protect_vecs)
            P_perp = _bit_perp(p_list, 153)
            ev_f = -1; sv_f = 0
            for _ in range(40):
                sv_p = 0
                for pv in P_perp:
                    if rng.integers(0, 2): sv_p ^= pv
                if sv_p == 0: continue
                hits = [i for i in non_anc_dyn if _odd_par(sv_p & live[i]["v"])] or [i for i in dyn_idxs if _odd_par(sv_p & live[i]["v"])]
                if hits:
                    sv_f = sv_p; ev_f = hits[0]; break
            if ev_f < 0:
                for sv_p in P_perp:
                    for i in dyn_idxs:
                        if _odd_par(sv_p & live[i]["v"]):
                            sv_f = sv_p; ev_f = i; break
                    if ev_f >= 0: break
            assert ev_f >= 0
            q_ev_f = live[ev_f]["q"]; v_ev_f = live[ev_f]["v"]
            _drop_soft_anc_if_touched(q_ev_f)
            for j in dyn_idxs:
                if j != ev_f and _odd_par(sv_f & live[j]["v"]):
                    cb.add("CX", q_ev_f, live[j]["q"])
                    live[j]["v"] ^= v_ev_f
                    _drop_soft_anc_if_touched(live[j]["q"])
            evict_dynamic(ev_f)

        if not S_perp:
            fallback_evict()
            return False

        ev = -1; s_vec = 0
        for _ in range(16):
            sv_t = 0
            for sv in S_perp:
                if rng.integers(0, 2): sv_t ^= sv
            if sv_t == 0: continue
            hits = [i for i in non_anc_dyn if _odd_par(sv_t & live[i]["v"])] or [i for i in dyn_idxs if _odd_par(sv_t & live[i]["v"])]
            if hits:
                s_vec = sv_t; ev = hits[0]; break
        if ev < 0:
            for sv in S_perp:
                for i in dyn_idxs:
                    if _odd_par(sv & live[i]["v"]):
                        s_vec = sv; ev = i; break
                if ev >= 0: break
        if ev < 0:
            fallback_evict()
            return False

        q_ev = live[ev]["q"]; v_ev = live[ev]["v"]
        _drop_soft_anc_if_touched(q_ev)
        for j in dyn_idxs:
            if j != ev and _odd_par(s_vec & live[j]["v"]):
                cb.add("CX", q_ev, live[j]["q"])
                live[j]["v"] ^= v_ev
                _drop_soft_anc_if_touched(live[j]["q"])
        for o in range(m):
            if _odd_par(s_vec & pure_high_rem[o]):
                cb.add("CX", q_ev, word_q[o])
                pure_high_rem[o] ^= v_ev
        evict_dynamic(ev)
        return True

    # Step 4: EXACT BELADY max(retire(wi) - need(wi)) STREAMING!
    # At every step, pick the unemitted write maximizing net free-slot gain `retire(wi) - need(wi)`
    # so `live \ S_fut` never drains to zero -> fb == 0 even at suf_rk == 151 (k == 0)!
    n_evictions = 0
    n_fallback_evict = 0
    perm_vs_list = [e["v"] for e in live if e["perm"]]

    def _calc_S_fut_dim(unem_list, exclude_wi=-1):
        sp = {}
        for x in perm_vs_list:
            _fast_insert(sp, x)
        for idx in unem_list:
            if idx != exclude_wi:
                _fast_insert(sp, pairs_int[idx][3])
                _fast_insert(sp, pairs_int[idx][4])
        return len(sp)

    while not all(emitted):
        live_p = {}
        for e in live:
            _fast_insert(live_p, e["v"])
        unem = [wi for wi in range(W_cnt) if not emitted[wi]]
        dS = _calc_S_fut_dim(unem)
        best_wi = -1
        best_sc = (-999, -999)
        for wi in unem:
            _, _, _, Fi, Gi = pairs_int[wi]
            nd = _fast_add_count(live_p, Fi, Gi)
            if nd == 0:
                best_wi = wi
                break
            ret = dS - _calc_S_fut_dim(unem, exclude_wi=wi)
            sc = (ret - nd, -nd)
            if sc > best_sc:
                best_sc = sc
                best_wi = wi
        sv, yv, zv, Fi, Gi = pairs_int[best_wi]
        for target_v in (Fi, Gi):
            piv_cur = _bit_basis_build([e["v"] for e in live])
            if _bit_basis_solve(piv_cur, target_v) is None:
                if len(free_scratch) == 0:
                    ok_ret = evict_one_retired(protect_vecs=(Fi, Gi))
                    n_evictions += 1
                    if not ok_ret:
                        n_fallback_evict += 1
                build_one_steered(target_v)
                n_high_created += 1
        try_emit_ready_writes()
    assert all(emitted), "Not all writes emitted!"

    # Step 5: Finish remaining pure_high_rem
    for o in range(m):
        while True:
            piv_cur = _bit_basis_build([e["v"] for e in live])
            c = _bit_basis_solve(piv_cur, pure_high_rem[o])
            if c is not None:
                if c & 1: cb.add("X", word_q[o])
                for i in range(1, len(live)):
                    if (c >> i) & 1: cb.add("CX", live[i]["q"], word_q[o])
                pure_high_rem[o] = 0
                break
            else:
                if len(free_scratch) == 0:
                    ok_ret = evict_one_retired()
                    n_evictions += 1
                    if not ok_ret:
                        n_fallback_evict += 1
                build_one_steered(pure_high_rem[o])
                n_high_created += 1

    # Step 6: Pure-low affine finish on all 30 active outputs (0 CCX!)
    for o in range(m):
        ok_l, cl = gf2_solve(L_mat, pure_low_rem[:, o])
        assert ok_l
        if cl[0]: cb.add("X", word_q[o])
        for i in range(1, 8):
            if cl[i]: cb.add("CX", low_qubits[i], word_q[o])

    # Step 7a: On k==0, write b5^b6 onto word_j[5] while low scratch is still live!
    if k == 0:
        cb.add("CX", q_a0a1, 11 + 7 * 0 + 5)
        cb.add("CX", q_a0a2, 11 + 7 * 1 + 5)
        cb.add("CX", q_a1a2, 11 + 7 * 2 + 5)
        cb.add("CCX", 0, 3, 11 + 7 * 3 + 5)
        cb.add("CCX", 1, 3, 11 + 7 * 4 + 5)

    # Step 8: 0-CCX Quadratic-Intersection Bootstrap Erasure!
    # Start with E = perm entries in live (dim 14 = B0 + 5 locked A5 pairs).
    # Repeatedly intersect live (dim 87..90) with span(E * E) (dim >= 84 -> intersection dim >= 18!)
    # and rotate a free vector w in (live cap span(E*E)) \ E onto a dynamic qubit via CX (0 CCX!),
    # recording its exact quadratic phase polynomial in E, until span(E * E) == F_2^153!
    n_term_new = 0
    term_anchors = list(perm_anc_recipes)
    # Promote all surviving soft anchors (which depend ONLY on B0!) into permanent E!
    for e in live:
        if (not e["perm"]) and (e["q"] in soft_anc_qs):
            e["perm"] = True
            U, cu, V, cv, _deps = soft_anc_recipes[e["q"]]
            term_anchors.append((e["q"], "quad", U, cu, V, cv))

    while True:
        E_entries = [e for e in live if e["perm"]]
        d_E = len(E_entries)
        E_vs = [e["v"] for e in E_entries]
        q_vecs = list(E_vs)
        q_meta = [("const",)] + [("lin", E_entries[i]["q"]) for i in range(1, d_E)]
        q_piv = _bit_basis_build(q_vecs)
        for ii in range(1, d_E):
            vi = E_vs[ii]
            for jj in range(ii + 1, d_E):
                p = vi & E_vs[jj]
                v = p; c = 1 << len(q_vecs)
                while v:
                    b = (v & -v).bit_length() - 1
                    if b in q_piv:
                        pv, pc = q_piv[b]; v ^= pv; c ^= pc
                    else:
                        q_piv[b] = (v, c); break
                q_vecs.append(p)
                q_meta.append(("pair", E_entries[ii]["q"], E_entries[jj]["q"]))
                if len(q_piv) == 153:
                    break
            if len(q_piv) == 153:
                break
        if len(q_piv) == 153:
            break

        # Exact subspace intersection: live cap span(E * E)!
        live_vs = [e["v"] for e in live]
        p_live = _bit_perp(live_vs, 153)
        p_q = _bit_perp(list(q_vecs), 153)
        inter = _bit_perp(p_live + p_q, 153)
        E_piv = _bit_basis_build(E_vs)
        cand_ws = [w for w in inter if _bit_basis_solve(E_piv, w) is None]
        if cand_ws:
            # Greedily pick combination w_pick in cand_ws that MAXIMIZES new quadratic rank of (E + w_pick)^2!
            best_w = 0; best_gain = -1
            n_try_w = min(24, (1 << len(cand_ws)) - 1)
            for ti in range(n_try_w):
                if ti < len(cand_ws):
                    w_try = cand_ws[ti]
                else:
                    w_try = 0
                    for cw in cand_ws:
                        if rng.integers(0, 2): w_try ^= cw
                if not w_try or _bit_basis_solve(E_piv, w_try) is not None:
                    continue
                # Measure how many NEW directions (w_try & E_vs) adds beyond q_piv!
                tmp_piv = dict(q_piv)
                for ev_i in E_vs[1:]:
                    v = w_try & ev_i
                    while v:
                        b = (v & -v).bit_length() - 1
                        if b in tmp_piv: v ^= tmp_piv[b][0]
                        else: tmp_piv[b] = (v, 0); break
                gain = len(tmp_piv) - len(q_piv)
                if gain > best_gain:
                    best_gain = gain; best_w = w_try
            w_pick = best_w if best_w else cand_ws[0]
            live_piv = _bit_basis_build(live_vs)
            cm = _bit_basis_solve(live_piv, w_pick)
            assert cm is not None
            dyn_in = [i for i in range(len(live)) if ((cm >> i) & 1) and (not live[i]["perm"])]
            assert dyn_in
            piv_i = dyn_in[0]
            q_piv_q = live[piv_i]["q"]
            if cm & 1: cb.add("X", q_piv_q)
            for i in range(1, len(live)):
                if i != piv_i and ((cm >> i) & 1):
                    cb.add("CX", live[i]["q"], q_piv_q)
            live[piv_i]["v"] = w_pick
            live[piv_i]["perm"] = True

            # Record exact poly phase recipe for w_pick in E!
            sol_m = _bit_basis_solve(q_piv, w_pick)
            assert sol_m is not None
            c0 = sol_m & 1
            lin_q = [q_meta[idx][1] for idx in range(1, d_E) if (sol_m >> idx) & 1]
            pair_q = []
            mm = sol_m >> d_E
            while mm:
                lb = mm & -mm; bi = lb.bit_length() - 1; mm ^= lb
                pair_q.append((q_meta[d_E + bi][1], q_meta[d_E + bi][2]))
            term_anchors.append((q_piv_q, "poly", c0, lin_q, pair_q))
        else:
            # Fallback: create 1 new anchor in (E * E) \ E
            if len(free_scratch) == 0:
                idx_d = max(i for i, e in enumerate(live) if not e["perm"])
                evict_dynamic(idx_d)
            while True:
                m1 = int(rng.integers(1, 1 << d_E)); m2 = int(rng.integers(1, 1 << d_E))
                v1 = 0; v2 = 0
                for bi in range(d_E):
                    if (m1 >> bi) & 1: v1 ^= E_vs[bi]
                    if (m2 >> bi) & 1: v2 ^= E_vs[bi]
                pv = v1 & v2
                if _bit_basis_solve(E_piv, pv) is None:
                    q_new = free_scratch.pop(0)
                    U = [E_entries[bi]["q"] for bi in range(1, d_E) if (m1 >> bi) & 1]
                    V = [E_entries[bi]["q"] for bi in range(1, d_E) if (m2 >> bi) & 1]
                    cb.emit_product_xor(U, m1 & 1, V, m2 & 1, [q_new])
                    live.append({"q": q_new, "v": pv, "perm": True, "anc_id": -1})
                    term_anchors.append((q_new, "quad", U, m1 & 1, V, m2 & 1))
                    n_high_created += 1; n_term_new += 1
                    break

    while any(not e["perm"] for e in live):
        idx_dyn = max(i for i, e in enumerate(live) if not e["perm"])
        evict_dynamic(idx_dyn)

    for rec in reversed(term_anchors):
        if rec[1] == "quad":
            _, _, U, cu, V, cv = rec
            cb.emit_hmr_and_quad_phase(rec[0], U, cu, V, cv)
        else:
            q_a, _, c0, lin_q, pair_q = rec
            b_m = cb.next_bit; cb.next_bit += 1
            cb.add("HMR", q_a, b_m)
            cb.emit_poly_phase(b_m, c0, lin_q, pair_q)

    for (q_l, U, cu, V, cv) in low_uncomp:
        cb.emit_hmr_and_quad_phase(q_l, U, cu, V, cv)

    # Step 7b: Exit CX(word_j[6], word_j[5]) restoring word_j[5] AFTER low_uncomp!
    for j in range(5):
        cb.add("CX", 11 + 7 * j + 6, 11 + 7 * j + 5)

    raw_bytes = encode_kmb(cb.ops)
    stats = verify_kmb_symbolic(raw_bytes, prev_5, next_5, num_addresses=aw.shape[0])
    dt = time.time() - t0
    print(f"    [k={k:2d} cfg={anc_cfg} pb={pref_bump} seed={seed}] CCX={stats['ccx']} (writes={W_cnt}, high={n_high_created}, em0={n_em0}, evict={n_evictions}, fb={n_fallback_evict}, suf_rk={len(suf_piv)}, term_new={n_term_new}), nq={stats['nq']} ({dt:.1f}s)", flush=True)
    return raw_bytes, stats


def compile_38_batch(aw, k, seed=42):
    """Compile leader batch k (0, 1, 5, 7, 11) choosing best (anc_cfg, pref_bump)!"""
    _, _, D_35, active_30 = extract_38_delta(aw, k)
    D_30 = D_35[:, active_30]
    pairs = solve_38_paired_writes(D_30, d_target_list=(20, 18, 17), seed=seed + 17 * k)
    pairs_int = [(sv, yv, zv, _v_to_int(F_v), _v_to_int(G_v)) for (sv, yv, zv, F_v, G_v) in pairs]
    W_cnt = len(pairs_int)

    cfgs = [("a3", 0, seed), ("a3", 0, seed + 11)]
    best_raw = None
    best_st = None
    target_opt = (W_cnt + 144 + 1) if k >= 1 else (W_cnt + 144 + 6)
    for cfg, pb, sd in cfgs:
        raw_b, st = _compile_38_single(aw, k, pairs_int, seed=sd, anc_cfg=cfg, pref_bump=pb)
        if best_st is None or st["ccx"] < best_st["ccx"]:
            best_raw, best_st = raw_b, st
        if best_st["ccx"] <= target_opt:
            break
    print(f"  LEADER k={k:2d} WINNER: CCX={best_st['ccx']}, nq={best_st['nq']}, hmr={best_st['hmr']}, ops={best_st['ops']}", flush=True)
    return best_raw, best_st


if __name__ == "__main__":
    GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
    aw = np.load(GUARDED)["angle_words"].astype(np.int64)
    print("=== COMPILING & SYMBOLICALLY VERIFYING ALL 5 3+8 LEADERS (k=0,1,5,7,11) ===")
    tot = 0
    for k in [0, 1, 5, 7, 11]:
        _, st = compile_38_batch(aw, k, seed=42)
        tot += st["ccx"]
    print(f"\n==> ALL 5 LEADERS VERIFIED! Total CCX = {tot} (vs #46=1205, kirill~1201-1213)")
