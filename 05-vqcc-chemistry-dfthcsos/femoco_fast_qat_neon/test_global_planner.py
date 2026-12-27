# SPDX-License-Identifier: Apache-2.0
"""Test AVX-512 Vec512 Global Overlapping-Support GF(2) Bilinear Planner (libgf2global.dll)
on k=0 (m=30), k=2 (m=24), k=3 (m=23) and simulated m=20, 18!
"""
import ctypes as C, math, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import general_fullxor_compiler as gfc

if os.name == "nt":
    os.add_dll_directory(r"C:\Strawberry\c\bin")
lib = C.CDLL(str(HERE / "libgf2global.dll"))
u32_p, u64_p, i32_p = C.POINTER(C.c_uint32), C.POINTER(C.c_uint64), C.POINTER(C.c_int32)
lib.gf2_plan_global.argtypes = [
    C.c_int, C.c_int, u32_p, C.c_uint32, u32_p, C.c_uint64, C.c_double,
    u64_p, u32_p, u32_p, i32_p,
]
lib.gf2_plan_global.restype = C.c_int

z = np.load(HERE.parents[1] / "sota_strike/chem_astra_8_127_50/guarded.npz", allow_pickle=False)
w = z["angle_words"].astype(np.int64)
A = w.shape[0]
deltas = w.reshape(A, 15, 5).transpose(1, 0, 2).copy()
deltas[1:] ^= deltas[:-1]

for label, k, cap_m in [("k=0 m=30", 0, 30), ("k=2 m=24", 2, 24), ("k=3 m=23", 3, 23), ("k=3 sim m=20", 3, 20), ("k=3 sim m=18", 3, 18)]:
    d = deltas[k]
    piv_cols, R_mat, bits_real = gfc.find_exact_output_basis(d, A, brot=7, lowbits=4)
    piv_cols = piv_cols[:cap_m]
    m_red = len(piv_cols)
    pad_b = np.zeros((128, 16, m_red), dtype=np.uint8)
    bf = np.zeros((77 * 16, m_red), dtype=np.uint8)
    bf[:A] = bits_real[:, piv_cols]
    pad_b[:77] = bf.reshape(77, 16, m_red)
    C_b = gfc.mobius_1d(np.moveaxis(gfc.mobius_1d(np.moveaxis(pad_b, 1, 0)), 0, 1))[:77].transpose(1, 0, 2)
    pow2 = (1 << np.arange(m_red, dtype=np.uint32))
    rows_all = np.ascontiguousarray(((C_b[1:, 1:, :].astype(np.uint32) * pow2[None, None, :]).sum(axis=2, dtype=np.uint32)).T, dtype=np.uint32)
    rows_k = np.ascontiguousarray(rows_all[:75], dtype=np.uint32)
    rlast = np.ascontiguousarray(rows_all[75], dtype=np.uint32)

    out_rels = np.zeros((512, 8), dtype=np.uint64)
    out_pairs = np.zeros((512, 3), dtype=np.uint32)
    out_singles = np.zeros((512, 2), dtype=np.uint32)
    out_counts = np.zeros(3, dtype=np.int32)

    t0 = time.time()
    prods = lib.gf2_plan_global(
        m_red, 75, rows_k.ctypes.data_as(u32_p), 0b11, rlast.ctypes.data_as(u32_p),
        2026 + k * 71, 3.0,
        out_rels.ctypes.data_as(u64_p), out_pairs.ctypes.data_as(u32_p),
        out_singles.ctypes.data_as(u32_p), out_counts.ctypes.data_as(i32_p),
    )
    nr, np_, ns_ = int(out_counts[0]), int(out_counts[1]), int(out_counts[2])
    ideal = (15 * m_red - nr + 1) // 2
    print(f"{label:14s}: nr={nr:3d} pairs={np_:3d} singles={ns_:2d} prod={prods:3d} (ideal={ideal:3d}) -> T={80+prods:3d} CCX ({time.time()-t0:.2f}s)", flush=True)
