# SPDX-License-Identifier: Apache-2.0
"""Check exact Givens-tree dead cells (zero-norm don't-care angles) on Target A and Target B,
AND test exact W=95 (d=20) on J=5 M=8 and W=112..114 (d=24..28) on J=6 M=8!
"""
from __future__ import annotations
import ctypes, math, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors


def exact_deadmask(words: np.ndarray, edges: np.ndarray, brot: int = 7) -> np.ndarray:
    """An angle (a, k) is dead iff changing words[a, k] by +1 mod 128 leaves decoded vector u[a] identical!"""
    denom = float(1 << (brot - 1))
    u_base = reconstruct_u_vectors(words.astype(np.float64) / denom, edges)
    A, m = words.shape
    dead = np.zeros((A, m), dtype=bool)
    for k in range(m):
        w2 = words.copy()
        w2[:, k] = (w2[:, k] + 1) & ((1 << brot) - 1)
        u2 = reconstruct_u_vectors(w2.astype(np.float64) / denom, edges)
        diff = np.max(np.abs(u2 - u_base), axis=1)
        dead[:, k] = diff < 1e-13
    return dead


def main():
    for name, path in [
        ("TargetA_11_127_37", r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz"),
        ("TargetB_28_63_24_col", r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v4apex_rtx5050_allgreen\submission_28_63_24_columns.npz"),
    ]:
        z = np.load(path, allow_pickle=False)
        aw = np.asarray(z["angle_words"], dtype=np.int64)
        edges = np.asarray(z["tree_edges"], dtype=np.int64)
        dead = exact_deadmask(aw, edges)
        per_ang = dead.sum(axis=0)
        print(f"=== {name}: total dead cells = {int(dead.sum())} / {aw.size} ({100*dead.sum()/aw.size:.3f}%) ===")
        print(f"  nonzero-dead angles: {int((per_ang > 0).sum())}/75, max dead in 1 angle: {int(per_ang.max())}")
        print(f"  per-angle dead counts (top 15): {sorted(per_ang.tolist(), reverse=True)[:15]}")

    # Also test J=6 M=8 (L=7, m=36, d_phi=69) exact W with involution59.dll!
    DLL = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon59_allgreen_11_37_involution\involution59.dll")
    lib = ctypes.CDLL(str(DLL))
    lib.solve_pairs_64.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
    ]
    lib.solve_pairs_64.restype = ctypes.c_int
    lib.solve_pairs_beam_l7.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
    ]
    lib.solve_pairs_beam_l7.restype = ctypes.c_int

    awA = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz")["angle_words"]
    def gf2_ns(M):
        piv = {}
        for r in range(M.shape[0]):
            v = 0
            for c in np.flatnonzero(M[r]): v |= 1 << int(c)
            while v:
                b = (v & -v).bit_length() - 1
                if b in piv: v ^= piv[b]
                else: piv[b] = v; break
        pb = sorted(piv.keys())
        for b in reversed(pb):
            for b2 in pb:
                if b2 < b and ((piv[b2] >> b) & 1): piv[b2] ^= piv[b]
        free = [c for c in range(M.shape[1]) if c not in piv]
        ns = np.zeros((len(free), M.shape[1]), dtype=np.uint8)
        for idx, fb in enumerate(free):
            ns[idx, fb] = 1
            for k, pv in piv.items():
                if (pv >> fb) & 1: ns[idx, k] = 1
        return ns

    for J, d_list in [(5, [20, 18]), (6, [28, 26, 24, 22])]:
        K = math.ceil(75 / J)
        aw_pad = np.pad(awA.astype(np.int64), ((0, 0), (0, K * J - 75)))
        D_J = aw_pad[:, 0:J] ^ aw_pad[:, J:2*J]
        D_act = np.stack([(D_J[:, j] >> b) & 1 for j in range(J) for b in range(6)], axis=1).astype(np.uint8)
        m = 6 * J
        G = D_act[:1472].reshape(184, 8, m)
        Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]
        phi0 = gf2_ns(Mix.reshape(183, 7 * m))
        d_phi = phi0.shape[0]
        phi_7 = np.zeros((d_phi, 7), dtype=np.uint64)
        wts = np.uint64(1) << np.arange(m, dtype=np.uint64)
        for l in range(7): phi_7[:, l] = (phi0[:, l*m:(l+1)*m].astype(np.uint64) @ wts).astype(np.uint64)
        phi_c = np.ascontiguousarray(phi_7, dtype=np.uint64)
        out_s = np.zeros(256, dtype=np.uint64)
        out_y = np.zeros(256, dtype=np.uint32)
        out_z = np.zeros(256, dtype=np.uint32)
        npv = ctypes.c_int(0)
        for dt in d_list:
            t0 = time.time()
            if J == 5:
                ok = lib.solve_pairs_beam_l7(m, d_phi, dt, 256, phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                                             12345, 16, 8, out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                                             out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                                             out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), ctypes.byref(npv))
            else:
                ok = lib.solve_pairs_64(7, m, d_phi, dt, phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                                        12345, 16, 8, out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                                        out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                                        out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), ctypes.byref(npv))
            print(f"  TargetA J={J} M=8 d_target={dt}/{d_phi}: ok={ok} W={npv.value if ok else -1} ({time.time()-t0:.2f}s)", flush=True)
            if ok: break


if __name__ == "__main__":
    main()
