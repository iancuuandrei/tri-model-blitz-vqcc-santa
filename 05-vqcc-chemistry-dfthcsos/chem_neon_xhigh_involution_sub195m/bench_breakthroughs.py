# SPDX-License-Identifier: Apache-2.0
"""Quick benchmark of ALL breakthroughs:
  1. 3+8 leaders: d_target=20..24 (93-95 writes) on k=0,1,5,7,11!
  2. 4+7 followers (B2 m=24, B3 m=23):
     (a) Low-code partition [L_blk=7] solving ALL 24 outputs jointly via solve_38_pairs!
     (b) Larger output stage plans [8,8,8] / [8,8,7] / [8,7,6,3] at L=13 AND L=12!
"""
import ctypes
import time
import numpy as np
from test_full_2slice_involution import gf2_nullspace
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
dm = compute_dead_mask(aw, edges)

print("=== 1. 3+8 LEADERS: CAN solve_38_pairs HIT d_target=20 (95 pairs) OR 22 (94 pairs)? ===", flush=True)
for k in [0, 1, 5, 7, 11]:
    _, _, D_35, active_30 = extract_38_delta(aw, k)
    D_30 = D_35[:, active_30]
    G = D_30[:1216].reshape(152, 8, 30)
    M = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]
    M_flat = M.reshape(151, 210)
    phi0 = gf2_nullspace(M_flat)
    d_phi = phi0.shape[0]
    phi_7 = np.zeros((d_phi, 7), dtype=np.uint32)
    w30 = (1 << np.arange(30, dtype=np.uint32))
    for l in range(7):
        phi_7[:, l] = (phi0[:, l * 30 : (l + 1) * 30].astype(np.uint32) @ w30).astype(np.uint32)
    out_s = np.zeros(128, dtype=np.uint32)
    out_y = np.zeros(128, dtype=np.uint32)
    out_z = np.zeros(128, dtype=np.uint32)
    npairs_c = ctypes.c_int(0)
    hit = None
    for dt in [22, 20, 19, 18]:
        t0 = time.time()
        ok = lib.solve_38_pairs(
            30, d_phi, dt,
            np.ascontiguousarray(phi_7, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            1000 + 37 * k + 11 * dt, 32,
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(npairs_c),
        )
        if ok:
            hit = (dt, int(npairs_c.value), round(time.time() - t0, 2))
            break
    print(f"  Leader k={k:2d} (m=30, d_phi={d_phi}): best={hit}", flush=True)

print("\n=== 2. 4+7 FOLLOWER B2 (m=24) & B3 (m=23): JOINT ALL-OUTPUT L_blk=7 BLOCK VIA solve_38_pairs ===", flush=True)
for k_b in [2, 3]:
    prep = prepare_47_batch(aw, k_b, [15, 7], dm)
    ind_cols = prep["ind_cols"]
    m = len(ind_cols)
    M_full = prep["M_all"][:, :, ind_cols]  # (75, 15, m)
    M_blk = M_full[:, :7, :]  # (75, 7, m)
    M_flat = M_blk.reshape(75, 7 * m)
    phi0 = gf2_nullspace(M_flat)
    d_phi = phi0.shape[0]
    d_use = min(d_phi, 80)
    phi_7 = np.zeros((d_use, 7), dtype=np.uint32)
    wm = (1 << np.arange(m, dtype=np.uint32))
    for l in range(7):
        phi_7[:, l] = (phi0[:d_use, l * m : (l + 1) * m].astype(np.uint32) @ wm).astype(np.uint32)
    out_s = np.zeros(128, dtype=np.uint32)
    out_y = np.zeros(128, dtype=np.uint32)
    out_z = np.zeros(128, dtype=np.uint32)
    npairs_c = ctypes.c_int(0)
    for dt in [28, 26, 24, 22, 20]:
        t0 = time.time()
        ok = lib.solve_38_pairs(
            m, d_use, dt,
            np.ascontiguousarray(phi_7, dtype=np.uint32).ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            777 + dt, 12,
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(npairs_c),
        )
        if ok:
            print(f"  B{k_b} (m={m}) L_blk=7 (d_phi={d_phi}, d_use={d_use}): HIT dt={dt} -> {int(npairs_c.value)} pairs ({time.time()-t0:.2f}s)!", flush=True)
            break

print("\n=== 3. 4+7 FOLLOWER B2 (m=24) & B3 (m=23): b=8 STAGE PLANS AT L=13 AND L=12 ===", flush=True)
for k_b, peel_list, plans in [
    (2, [15, 7], [[8, 8, 8], [8, 7, 6, 3], [7, 6, 7, 4]]),
    (2, [15, 6, 7], [[8, 8, 8], [7, 6, 7, 4]]),
    (3, [14, 6], [[8, 8, 7], [8, 7, 5, 3], [7, 6, 7, 3]]),
    (3, [14, 6, 10], [[8, 8, 7], [7, 6, 7, 3]]),
]:
    prep = prepare_47_batch(aw, k_b, peel_list, dm)
    m = len(prep["ind_cols"])
    L = len(prep["active_lows"])
    for pl in plans:
        t0 = time.time()
        mode = "s2_high" if len(pl) == 4 else "asc"
        res = solve_staged_47(prep, pl, seed=42 + 7 * k_b, mode=mode)
        stgs = res[0] if res else None
        W_cnt = sum(stgs) if stgs else None
        print(f"  B{k_b} (m={m}, L={L}) plan={pl}: W={W_cnt} stages={stgs} ({time.time()-t0:.2f}s)", flush=True)
