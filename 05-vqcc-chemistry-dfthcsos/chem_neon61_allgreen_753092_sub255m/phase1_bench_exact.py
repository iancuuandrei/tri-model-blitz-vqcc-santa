# SPDX-License-Identifier: Apache-2.0
"""Benchmark ACTUAL paired-plane write counts W using involution59.dll on real Target A & Target B batches
across (J, M) for M in {8, 9, 10} (L in {7, 8, 9}) with both joint and multi-group splitting!
"""
from __future__ import annotations
import ctypes, math, time
from pathlib import Path
import numpy as np

DLL = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon59_allgreen_11_37_involution\involution59.dll")
lib = ctypes.CDLL(str(DLL))
lib.solve_pairs_64.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
]
lib.solve_pairs_64.restype = ctypes.c_int


def gf2_nullspace(M: np.ndarray) -> np.ndarray:
    R, C = M.shape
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


def solve_group(Mix: np.ndarray, d_candidates: list[int], seed: int = 42, n_restarts: int = 8, n_threads: int = 4):
    """Mix: (H_mix, L, b) uint8."""
    H_mix, L, b = Mix.shape
    M_flat = Mix.reshape(H_mix, L * b)
    phi0 = gf2_nullspace(M_flat)
    d_phi = phi0.shape[0]
    phi_L = np.zeros((d_phi, L), dtype=np.uint64)
    wts = np.uint64(1) << np.arange(b, dtype=np.uint64)
    for l in range(L):
        phi_L[:, l] = (phi0[:, l * b : (l + 1) * b].astype(np.uint64) @ wts).astype(np.uint64)
    phi_c = np.ascontiguousarray(phi_L, dtype=np.uint64)
    phi_ptr = phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    out_s = np.zeros(512, dtype=np.uint64)
    out_y = np.zeros(512, dtype=np.uint32)
    out_z = np.zeros(512, dtype=np.uint32)
    npairs = ctypes.c_int(0)
    for dt in d_candidates:
        if dt > d_phi or (L * b - dt) % 2 != 0:
            continue
        t0 = time.time()
        ok = lib.solve_pairs_64(
            L, b, d_phi, dt, phi_ptr, seed + 1000 * dt, n_restarts, n_threads,
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(npairs),
        )
        if ok:
            return dt, int(npairs.value), d_phi, time.time() - t0
    return None, None, d_phi, 0.0


def build_mix_for_batch(aw: np.ndarray, k: int, J: int, M: int) -> np.ndarray:
    """Build (H_mix, M-1, m) mixed tensor for batch k (using simple row packing a -> (a//M, a%M))."""
    A = aw.shape[0]
    K = math.ceil(75 / J)
    aw_pad = np.pad(aw.astype(np.int64), ((0, 0), (0, K * J - 75)))
    nxt = aw_pad[:, k * J : (k + 1) * J]
    prv = np.zeros_like(nxt) if k == 0 else aw_pad[:, (k - 1) * J : k * J]
    D_J = prv ^ nxt
    D_act = np.stack([(D_J[:, j] >> b) & 1 for j in range(J) for b in range(6)], axis=1).astype(np.uint8)
    H_full = A // M
    G = D_act[: H_full * M].reshape(H_full, M, -1)
    Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (H_full-1, M-1, m)
    return Mix


def main():
    awA = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz")["angle_words"]
    awB = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v4apex_rtx5050_allgreen\submission_28_63_24_columns.npz")["angle_words"]

    tests = [
        # (name, aw, J, M, groups, d_cands_per_group)
        ("TargetA J=7 M=9  [42]",     awA, 7,  9, [42],       [32, 30, 28, 26, 24, 22]),
        ("TargetA J=7 M=10 [42]",     awA, 7, 10, [42],       [36, 34, 32, 30, 28, 26]),
        ("TargetA J=7 M=10 [21,21]",  awA, 7, 10, [21, 21],   [23, 21, 19, 17, 15]),
        ("TargetA J=8 M=9  [48]",     awA, 8,  9, [48],       [34, 32, 30, 28, 26, 24]),
        ("TargetA J=8 M=9  [24,24]",  awA, 8,  9, [24, 24],   [20, 18, 16, 14]),
        ("TargetA J=8 M=10 [48]",     awA, 8, 10, [48],       [38, 36, 34, 32, 30, 28]),
        ("TargetA J=8 M=10 [24,24]",  awA, 8, 10, [24, 24],   [24, 22, 20, 18, 16]),
        ("TargetA J=9 M=10 [27,27]",  awA, 9, 10, [27, 27],   [25, 23, 21, 19, 17]),
        ("TargetA J=9 M=10 [18,18,18]", awA, 9, 10, [18, 18, 18], [16, 14, 12, 10]),
        ("TargetA J=6 M=9  [36]",     awA, 6,  9, [36],       [28, 26, 24, 22, 20]),
        ("TargetA J=6 M=10 [36]",     awA, 6, 10, [36],       [30, 28, 26, 24, 22]),
        ("TargetB J=6 M=10 [36]",     awB, 6, 10, [36],       [30, 28, 26, 24, 22]),
        ("TargetB J=5 M=10 [30]",     awB, 5, 10, [30],       [26, 24, 22, 20, 18]),
    ]
    for label, aw, J, M, groups, dcands in tests:
        Mix = build_mix_for_batch(aw, k=1, J=J, M=M)
        off = 0
        W_tot = 0
        d_tot = 0
        t_tot = 0.0
        parts = []
        ok_all = True
        for gi, gsz in enumerate(groups):
            sub = Mix[:, :, off : off + gsz]
            off += gsz
            dt, W, dphi, el = solve_group(sub, dcands, seed=101 + 37 * gi, n_restarts=8, n_threads=4)
            if dt is None:
                ok_all = False
                parts.append(f"FAIL(dphi={dphi})")
            else:
                W_tot += W; d_tot += dt; t_tot += el
                parts.append(f"d={dt}/{dphi}->W={W}({el:.1f}s)")
        print(f"{label:28s} | H_mix={Mix.shape[0]:3d} L={Mix.shape[1]} | " +
              (f"W_tot={W_tot:3d} (d_tot={d_tot:2d}, {t_tot:4.1f}s)" if ok_all else "FAILED") +
              " | " + ", ".join(parts), flush=True)


if __name__ == "__main__":
    main()
