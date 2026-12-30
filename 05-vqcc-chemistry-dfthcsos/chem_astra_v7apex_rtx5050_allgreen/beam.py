# SPDX-License-Identifier: Apache-2.0
# Modified #77 Python paired-plane wrapper. General H, single worker.
from common import *
import ctypes
from leaders import lib, _gf2_nullspace, _gf2_solve_mat
lib.solve_pairs_beam_l8_gen.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
]
lib.solve_pairs_beam_l8_gen.restype = ctypes.c_int
def _solve_global_L_47(M_sub: np.ndarray, m: int, L: int, dt_list: list[int], seed: int, beam_w: int = 192, n_restarts: int = 8, n_threads: int = 1):
    """Run global FWHT paired-plane beam solver for L in {7, 8} on (91, L, m) tensor."""
    M_flat = M_sub.reshape(-1, L * m)
    phi0 = _gf2_nullspace(M_flat)
    d_phi = phi0.shape[0]
    phi0=phi0[:128 if L==8 else 96]
    d_phi=len(phi0)
    phi_L = np.zeros((d_phi, L), dtype=np.uint64)
    wts = np.uint64(1) << np.arange(m, dtype=np.uint64)
    for l in range(L):
        phi_L[:, l] = (phi0[:, l * m : (l + 1) * m].astype(np.uint64) @ wts).astype(np.uint64)
    phi_c = np.ascontiguousarray(phi_L, dtype=np.uint64)

    out_s = np.zeros(256, dtype=np.uint64)
    out_y = np.zeros(256, dtype=np.uint32)
    out_z = np.zeros(256, dtype=np.uint32)
    out_qlo = np.zeros(32, dtype=np.uint64)
    out_qhi = np.zeros(32, dtype=np.uint64)
    npairs = ctypes.c_int(0)

    fn = lib.solve_pairs_beam_l7_gen if L == 7 else lib.solve_pairs_beam_l8_gen
    chosen = None
    for dt in dt_list:
        if dt > d_phi or (L * m - dt) % 2 != 0:
            continue
        ok = fn(
            m, d_phi, dt, beam_w,
            phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            seed + 1000 * dt, n_restarts, n_threads,
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_qlo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_qhi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.byref(npairs),
        )
        if ok:
            npv = int(npairs.value)
            chosen = (dt, npv, out_s[:npv].copy(), out_y[:npv].copy(), out_z[:npv].copy())
            break
    assert chosen is not None, f"Global L={L} beam solver failed for dt_list={dt_list}!"
    dt, npv, s_arr, y_arr, z_arr = chosen

    B_mat = np.zeros((L * m, 2 * npv), dtype=np.uint8)
    for i in range(npv):
        sv = int(s_arr[i]); yv = int(y_arr[i]); zv = int(z_arr[i])
        sb = np.array([(sv >> o) & 1 for o in range(m)], dtype=np.uint8)
        for l in range(L):
            if (yv >> l) & 1: B_mat[l * m : (l + 1) * m, 2 * i] = sb
            if (zv >> l) & 1: B_mat[l * m : (l + 1) * m, 2 * i + 1] = sb
    H_act = _gf2_solve_mat(B_mat, M_flat.T)
    assert np.array_equal((B_mat @ H_act) & 1, M_flat.T)

    pairs = []
    for i in range(npv):
        f_int = sum((1 << (int(r) + 1)) for r in np.flatnonzero(H_act[2 * i]))
        g_int = sum((1 << (int(r) + 1)) for r in np.flatnonzero(H_act[2 * i + 1]))
        pairs.append((int(s_arr[i]), int(y_arr[i]), int(z_arr[i]), f_int, g_int))
    return pairs, dt

