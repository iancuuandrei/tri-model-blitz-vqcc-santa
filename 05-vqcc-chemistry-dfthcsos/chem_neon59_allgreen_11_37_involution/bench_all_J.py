# SPDX-License-Identifier: Apache-2.0
"""Benchmark generalized paired-plane solver + AVX-512 steering across J=5..10 and splits M=8,9,10,12,16."""
import ctypes
import time
import math
import sys
import numpy as np

DLL = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon59_allgreen_11_37_involution\involution59.dll"
lib = ctypes.CDLL(DLL)

lib.solve_pairs_64.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
]
lib.solve_pairs_64.restype = ctypes.c_int

lib.steer_192.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
]
lib.steer_192.restype = ctypes.c_int


def gf2_nullspace(M):
    """M: (R, C) uint8 -> returns (d_null, C) uint8 basis of right nullspace."""
    R, C = M.shape
    # Pack rows as Python ints (C <= 512)
    piv = {}
    for r in range(R):
        v = 0
        for c in np.flatnonzero(M[r]):
            v |= 1 << int(c)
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
    free = [c for c in range(C) if c not in piv]
    ns = np.zeros((len(free), C), dtype=np.uint8)
    for idx, fb in enumerate(free):
        ns[idx, fb] = 1
        for pb, pv in piv.items():
            if (pv >> fb) & 1:
                ns[idx, pb] = 1
    return ns


def map_addr_M(A, M):
    """Return (H, pos) mapping a in 0..A-1 -> h*M + l."""
    a = np.arange(A, dtype=np.int64)
    if M == 8:
        return (A + 7) // 8, a
    if M == 10:
        # 0..1279 -> h=a>>3 (0..159), l=a&7 (0..7)
        # 1280..1472 -> f=1 (a10&a8): h=a&127 (0..127), l=8 + ((a>>7)&1) (8..9)
        f = (a >= 1280)
        h = np.where(~f, a >> 3, ((a & 7) << 4) | ((a >> 3) & 15))
        # Exact bijection from our 3-CSWAP circuit:
        # swap (a0,a7), (a1,a8), (a2,a9) when f=1 (after clearing a10,a8):
        # h = (a9,a8,a7,a6,a5,a4,a3) = (a2,a1,a0,a6,a5,a4,a3)
        h = np.where(~f, a >> 3, ((a & 4) << 4) | ((a & 2) << 4) | ((a & 1) << 4) | ((a >> 3) & 15))
        # Wait: (a2<<6)|(a1<<5)|(a0<<4)|((a>>3)&15) = ((a&7)<<4)|((a>>3)&15)!
        l = np.where(~f, a & 7, 8 | ((a >> 7) & 1))
        pos = h * 10 + l
        assert len(np.unique(pos)) == A and h.max() < 160
        return 160, pos
    if M == 9:
        # 0..1343 -> h=a>>3 (0..167), l=a&7
        # 1344..1472 -> f=1 (129 addrs): h=a-1344 (0..128), l=8
        f = (a >= 1344)
        h = np.where(~f, a >> 3, a - 1344)
        l = np.where(~f, a & 7, 8)
        pos = h * 9 + l
        assert len(np.unique(pos)) == A and h.max() < 168
        return 168, pos
    raise ValueError(M)


def bench_pairs(aw, J, M, d_list, label):
    A = len(aw)
    H, pos = map_addr_M(A, M)
    L = M - 1
    # Use batch k=1 delta (typical full batch)
    cur = aw[:, J : 2 * J]
    prv = aw[:, 0:J]
    D = cur ^ prv
    m = 6 * J
    bits6 = np.stack([(D[:, j] >> b) & 1 for j in range(J) for b in range(6)], axis=1).astype(np.uint8)
    # Place into (H, M, m) array; extend missing cells additively: D[h, l] = D[h, 0] ^ D[0, l] ^ D[0, 0]
    G = np.zeros((H, M, m), dtype=np.uint8)
    present = np.zeros((H, M), dtype=bool)
    for a_i, p_i in enumerate(pos):
        h_i, l_i = int(p_i // M), int(p_i % M)
        G[h_i, l_i] = bits6[a_i]
        present[h_i, l_i] = True
    # Fill missing cells with 0 mixed part (G[h,l] = G[h,0]^G[0,l]^G[0,0])
    for h_i in range(H):
        for l_i in range(M):
            if not present[h_i, l_i]:
                G[h_i, l_i] = G[h_i, 0] ^ G[0, l_i] ^ G[0, 0]
    # For M=8, last bank h=184 has only l=0 present -> row 184 has 0 mixed part -> drop h=184 from M_flat!
    H_full = H - 1 if M == 8 else H
    Mix = (G[:H_full] ^ G[:H_full, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (H_full-1, L, m)
    M_flat = Mix.reshape(H_full - 1, L * m)
    phi0 = gf2_nullspace(M_flat)
    d_phi = phi0.shape[0]
    phi_L = np.zeros((d_phi, L), dtype=np.uint64)
    wts = np.uint64(1) << np.arange(m, dtype=np.uint64)
    for l in range(L):
        phi_L[:, l] = (phi0[:, l * m : (l + 1) * m].astype(np.uint64) @ wts).astype(np.uint64)

    out_s = np.zeros(256, dtype=np.uint64)
    out_y = np.zeros(256, dtype=np.uint32)
    out_z = np.zeros(256, dtype=np.uint32)
    npairs = ctypes.c_int(0)
    print(f"\n[{label}] J={J}, M={M} (H={H}, L={L}, m={m}, d_phi={d_phi}):", flush=True)
    for dt in d_list:
        if dt > d_phi:
            continue
        t0 = time.time()
        ok = lib.solve_pairs_64(
            L, m, d_phi, dt,
            np.ascontiguousarray(phi_L, dtype=np.uint64).ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            42 + 100 * dt, 6,
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(npairs),
        )
        el = time.time() - t0
        if ok:
            print(f"  d_target={dt:2d} -> HIT W={npairs.value:3d} pairs in {el:.2f}s!", flush=True)
            break
        else:
            print(f"  d_target={dt:2d} -> miss ({el:.2f}s)", flush=True)


def pack192(ints):
    arr = (ctypes.c_uint64 * (len(ints) * 3))()
    m64 = (1 << 64) - 1
    for i, x in enumerate(ints):
        arr[3 * i] = x & m64
        arr[3 * i + 1] = (x >> 64) & m64
        arr[3 * i + 2] = (x >> 128) & m64
    return arr


def bench_steer():
    print("\n=== AVX-512 steer_192 SPEED BENCHMARK ===", flush=True)
    rng = np.random.default_rng(12345)
    configs = [
        ("J=5 M=8  H=185 d=86 n=1 ", 185, 86, 1, 2_000_000),
        ("J=6 M=8  H=185 d=84 n=1 ", 185, 84, 1, 1_000_000),
        ("J=6 M=8  H=185 d=83 n=1 ", 185, 83, 1, 1_000_000),
        ("J=6 M=8  H=185 d=79 n=8 ", 185, 79, 8, 1_000_000),
        ("J=6 M=8  H=185 d=79 n=4 ", 185, 79, 4, 1_000_000),
        ("J=6 M=8  H=185 d=79 n=1 ", 185, 79, 1, 500_000),
        ("J=6 M=9  H=168 d=78 n=1 ", 168, 78, 1, 1_000_000),
        ("J=6 M=10 H=160 d=77 n=1 ", 160, 77, 1, 1_000_000),
        ("J=7 M=10 H=160 d=70 n=1 ", 160, 70, 1, 1_000_000),
        ("J=9 M=12 H=128 d=54 n=1 ", 128, 54, 1, 1_000_000),
        ("J=10 M=16 H=92 d=43 n=1 ",  92, 43, 1, 1_000_000),
    ]
    for name, H, d, n_goal, budget in configs:
        # Build random full-rank W of dim d (starting with all-1s) and random goal of dim n_goal
        full = (1 << H) - 1
        W = [full]
        while len(W) < d:
            v = int.from_bytes(rng.bytes(24), "little") & full
            if v:
                W.append(v)
        G = [int.from_bytes(rng.bytes(24), "little") & full for _ in range(n_goal)]
        out = (ctypes.c_uint64 * 4)()
        t0 = time.time()
        steps = lib.steer_192(H, d, n_goal, pack192(W), pack192(G), 99991, budget, out)
        el = time.time() - t0
        rate = (steps if steps > 0 else budget) / max(el, 1e-9) / 1e6
        print(f"  {name} | q={H-d-n_goal:3d}, q-(d-2)={H-2*d-n_goal+2:+3d} | steps={steps:9d} | {el:6.3f}s | {rate:5.2f} Msteps/s", flush=True)


if __name__ == "__main__":
    bench_steer()
    for lbl, pth in [
        ("primary", r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz"),
        ("pruned", r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission_11_127_37_pruned.npz"),
    ]:
        aw = np.load(pth)["angle_words"].astype(np.int64)
        bench_pairs(aw, 5, 8, [22, 20, 18], lbl)
        bench_pairs(aw, 6, 8, [30, 28, 26, 24, 22], lbl)
        bench_pairs(aw, 6, 9, [30, 28, 26, 24], lbl)
        bench_pairs(aw, 7, 8, [38, 36, 34, 32, 30], lbl)
        if lbl == "primary":
            bench_pairs(aw, 5, 9, [26, 24, 22], lbl)
            bench_pairs(aw, 6, 10, [30, 28, 26], lbl)
