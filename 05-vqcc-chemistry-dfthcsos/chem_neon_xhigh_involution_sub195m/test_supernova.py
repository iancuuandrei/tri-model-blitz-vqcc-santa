# SPDX-License-Identifier: Apache-2.0
"""Test TWO massive discoveries right now:
  1. 3+8 leaders (k=0,1,5,7,11): factor out ALL a3-only (bit-0 + k=0 b5^b6) columns!
     Reduces m from 30 -> 24..25, dropping leader writes from 96 -> ~88-92 (-35 to -50 CCX across 5 leaders!!)!
  2. 4+7 followers (B2, B3): test REAL dm_allowed holes on L=13 [8,8,8], [8,7,6,3], [7,6,7,4] AND L=12!
"""
import ctypes
import time
import numpy as np
from test_full_2slice_involution import gf2_nullspace, gf2_rank, gf2_solve
from test_end_to_end_peel import compute_dead_mask
from compiler_38 import extract_38_delta
from compiler_47 import prepare_47_batch, solve_staged_47

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
DLL = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_xhigh_involution_sub195m\involution_engine.dll"
lib = ctypes.CDLL(DLL)
lib.solve_38_pairs.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
]
lib.solve_38_pairs.restype = ctypes.c_int

npz = np.load(GUARDED)
aw = npz["angle_words"].astype(np.int64)
edges = npz["tree_edges"].astype(np.int64)
dm_orig = compute_dead_mask(aw, edges)

print("=== 1. 3+8 LEADERS: EXACT bit-0 + bit-1 + a3-ONLY STRUCTURE ===", flush=True)
h_idx = np.arange(152, dtype=np.int64)
h0_vec = (h_idx[1:] & 1).astype(np.uint8)  # length 151 (h = 1..151, a_3 == h & 1!)

for k in [0, 1, 5, 7, 11]:
    _, _, D_35, active_30 = extract_38_delta(aw, k)
    # Check bit 0 (cols 0,7,14,21,28) and bit 1 (cols 1,8,15,22,29) and on k=0 also b5^b6 for words 3,4!
    G = D_35[:1216].reshape(152, 8, 35)
    M35 = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (151, 7, 35)

    # Check which columns of active_30 (plus k=0 b5^b6) are PURE h0_vec * L(l)!
    a3_cols = []
    a3_Lvecs = []
    other_cols = []
    for c in active_30:
        mc = M35[:, :, c]  # (151, 7)
        # Check if every nonzero col of mc is h0_vec!
        is_a3 = True
        lv = np.zeros(7, dtype=np.uint8)
        for l in range(7):
            if np.any(mc[:, l]):
                if np.array_equal(mc[:, l], h0_vec):
                    lv[l] = 1
                else:
                    is_a3 = False
                    break
        if is_a3:
            a3_cols.append(c)
            a3_Lvecs.append(lv)
        else:
            other_cols.append(c)
    if k == 0:
        # Also include word3[5]^word3[6] = a3*l0 and word4[5]^word4[6] = a3*l1!
        for l_bit in (0, 1):
            lv = np.zeros(7, dtype=np.uint8)
            for l in range(1, 8):
                if (l >> l_bit) & 1:
                    lv[l - 1] = 1
            a3_Lvecs.append(lv)

    rk_a3 = gf2_rank(np.stack(a3_Lvecs, axis=0)) if a3_Lvecs else 0
    # Check linear dependencies among other_cols in M35!
    M_oth = M35[:, :, other_cols].reshape(151 * 7, len(other_cols))
    rk_oth_cols = gf2_rank(M_oth)
    # Pick linearly independent subset of other_cols!
    piv = {}
    ind_oth = []
    for c in other_cols:
        v = 0
        for idx in np.flatnonzero(M35[:, :, c].ravel()):
            v |= 1 << int(idx)
        vc = v
        while vc:
            b = (vc & -vc).bit_length() - 1
            if b in piv: vc ^= piv[b]
            else:
                piv[b] = vc; ind_oth.append(c); break
    m_rem = len(ind_oth)
    M_rem_flat = M35[:, :, ind_oth].reshape(151, 7 * m_rem)
    rk_M_rem = gf2_rank(M_rem_flat)
    phi0 = gf2_nullspace(M_rem_flat)
    d_phi = phi0.shape[0]
    print(f"  Leader k={k:2d}: a3_only_cols={len(a3_cols)} (rk_a3={rk_a3} CCX! incl k=0 b5^b6), other={len(other_cols)} -> ind_oth={m_rem}, rank(M_rem)={rk_M_rem}, d_phi={d_phi}", flush=True)

    # Now solve_38_pairs on m_rem!
    phi_7 = np.zeros((d_phi, 7), dtype=np.uint32)
    wm = (1 << np.arange(m_rem, dtype=np.uint32))
    for l in range(7):
        phi_7[:, l] = (phi0[:, l * m_rem : (l + 1) * m_rem].astype(np.uint32) @ wm).astype(np.uint32)
    out_s = np.zeros(128, dtype=np.uint32)
    out_y = np.zeros(128, dtype=np.uint32)
    out_z = np.zeros(128, dtype=np.uint32)
    npairs_c = ctypes.c_int(0)
    best_p = None
    for dt in range(min(d_phi, 28), -1, -1):
        ok = lib.solve_38_pairs(
            m_rem, d_phi, dt,
            np.ascontiguousarray(phi_7, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            500 + 31 * k + 7 * dt, 16,
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(npairs_c),
        )
        if ok:
            best_p = (dt, int(npairs_c.value))
            break
    tot_w = (best_p[1] + rk_a3) if best_p else None
    est_tot = (144 + (4 if k == 0 else 1) + tot_w) if tot_w is not None else None
    print(f"     -> solve_38_pairs(m={m_rem}): best={best_p} + rk_a3={rk_a3} => total writes={tot_w}, EST LEADER CCX={est_tot}!", flush=True)

print("\n=== 2. 4+7 FOLLOWERS B2 & B3 WITH REAL dm_allowed: L=13 vs L=12 ===", flush=True)
for k_b, peel13, peel12, plans in [
    (2, [15, 7], [15, 6, 7], [[8, 8, 8], [8, 7, 6, 3], [7, 6, 7, 4]]),
    (3, [14, 6], [14, 6, 10], [[8, 8, 7], [8, 7, 5, 3], [7, 6, 7, 3]]),
]:
    dm_cur = dm_orig[:, 5 * k_b : 5 * k_b + 5]
    dm_prev = dm_orig[:, 5 * (k_b - 1) : 5 * k_b]
    dm_allowed = (dm_cur | dm_prev) if k_b == 2 else dm_cur
    for tag, peel in [("L=13", peel13), ("L=12", peel12)]:
        prep = prepare_47_batch(aw, k_b, peel, dm_allowed)
        for pl in plans:
            t0 = time.time()
            mode = "s2_high" if len(pl) == 4 else "asc"
            res = solve_staged_47(prep, pl, seed=42 + 7 * k_b, mode=mode)
            stgs = res[0] if res else None
            print(f"  B{k_b} {tag} plan={pl}: W={sum(stgs) if stgs else None} stages={stgs} ({time.time()-t0:.2f}s)", flush=True)
