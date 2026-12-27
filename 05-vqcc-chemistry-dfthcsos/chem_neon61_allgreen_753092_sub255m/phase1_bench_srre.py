# SPDX-License-Identifier: Apache-2.0
"""Benchmark REAL, EXACT Staged Residual Row-Elimination (SRRE) across ALL top contenders:
  - TargetA M=12, H=128 (L=11, 2-CCX CSWAP!) at J=8, 9, 10
  - TargetA M=10, H=152 (L=9) at J=7, 8, 9
  - TargetA M=9,  H=168 (L=8) at J=7, 8
  - TargetA M=8,  H=185 (L=7) at J=7
  - TargetB M=16, H=115 (L=15, 0-CCX!) at J=8, 9, 10 (using exact 441-bit columns at J=10!)
  - TargetB M=10, H=184 (L=9) at J=6

Every SRRE stage solves the EXACT GF(2) residual system using previously generated writes
to kill maximum high rows (partial rows FIRST!) and verifies 100% EXACT reconstruction of Mix!
"""
from __future__ import annotations
import ctypes, math, time
from pathlib import Path
import numpy as np

WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon61_allgreen_753092_sub255m")
lib_s = ctypes.CDLL(str(WS / "srre_bench.dll"))
lib_s.solve_dual_s.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
]
lib_s.solve_dual_s.restype = ctypes.c_int

lib_59 = ctypes.CDLL(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon59_allgreen_11_37_involution\involution59.dll")
lib_59.solve_pairs_64.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
]
lib_59.solve_pairs_64.restype = ctypes.c_int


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


def gf2_solve_mat(A_mat: np.ndarray, B_mat: np.ndarray) -> np.ndarray:
    """Solve A_mat @ X = B_mat over GF(2). A_mat: (R, N), B_mat: (R, K) -> X: (N, K)."""
    R, N = A_mat.shape
    _, K = B_mat.shape
    piv = {}
    for ci in range(N):
        v = 0
        for r in np.flatnonzero(A_mat[:, ci]):
            v |= 1 << int(r)
        c = 1 << ci
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv:
                pv, pc = piv[b]
                v ^= pv; c ^= pc
            else:
                piv[b] = (v, c)
                break
    X = np.zeros((N, K), dtype=np.uint8)
    for k in range(K):
        v = 0
        for r in np.flatnonzero(B_mat[:, k]):
            v |= 1 << int(r)
        c = 0
        while v:
            b = (v & -v).bit_length() - 1
            assert b in piv, f"GF(2) unsolvable at col {k} bit {b}"
            pv, pc = piv[b]
            v ^= pv; c ^= pc
        while c:
            lsb = (c & -c).bit_length() - 1
            X[lsb, k] = 1
            c ^= (1 << lsb)
    return X


def build_grid_targetA_M12(D_act: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1-CSWAP M=12, H=128 grid: returns (Mix (127, 11, m), live_mask (127, 11) bool)."""
    A, m = D_act.shape
    assert A == 1473
    G = np.zeros((128, 12, m), dtype=np.uint8)
    present = np.zeros((128, 12), dtype=bool)
    for a in range(A):
        bits = [(a >> i) & 1 for i in range(11)]
        if bits[10]:
            bits[2], bits[9] = bits[9], bits[2]
        h = sum(bits[3 + i] << i for i in range(7))
        l = (bits[0] | (bits[1] << 1) | (bits[2] << 2)) if bits[10] == 0 else (8 + (bits[0] | (bits[1] << 1)))
        G[h, l] = D_act[a]
        present[h, l] = True
    # Fill dead cells with additive extension G[h, 0] ^ G[0, l] ^ G[0, 0] -> Mix == 0 on dead cells!
    for h in range(128):
        for l in range(12):
            if not present[h, l]:
                G[h, l] = G[h, 0] ^ G[0, l] ^ G[0, 0]
    Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]
    return Mix, present[1:, 1:]


def build_grid_targetA_M10(D_act: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact H=152 (0..151) + single point a=1472 at (h=152, l=8) -> Mix on h=1..151 (151 rows)."""
    A, m = D_act.shape
    G = np.zeros((152, 10, m), dtype=np.uint8)
    present = np.zeros((152, 10), dtype=bool)
    for a in range(1472):  # 1472 sits at h=152, l=8 (single-point pure high!)
        bits = [(a >> i) & 1 for i in range(11)]
        flag = 1 if a >= 1216 else 0
        if flag:
            bits[10] ^= 1; bits[8] ^= 1
            if bits[7] and bits[6]: bits[8] ^= 1
            bits[8], bits[10] = bits[10], bits[8]
            bits[1], bits[8] = bits[8], bits[1]
            bits[2], bits[9] = bits[9], bits[2]
        h = sum(bits[3 + i] << i for i in range(8))
        l = (bits[0] | (bits[1] << 1) | (bits[2] << 2)) if not flag else (8 + bits[0])
        G[h, l] = D_act[a]
        present[h, l] = True
    for h in range(152):
        for l in range(10):
            if not present[h, l]:
                G[h, l] = G[h, 0] ^ G[0, l] ^ G[0, 0]
    Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]
    return Mix, present[1:, 1:]


def build_grid_targetA_M9(D_act: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact H=168 M=9 grid."""
    A, m = D_act.shape
    G = np.zeros((168, 9, m), dtype=np.uint8)
    present = np.zeros((168, 9), dtype=bool)
    for a in range(A):
        bits = [(a >> i) & 1 for i in range(11)]
        flag = 1 if a >= 1344 else 0
        if flag:
            bits[10] ^= 1; bits[8] ^= 1; bits[6] ^= 1
            if bits[7]: bits[6] ^= 1
            bits[6], bits[10] = bits[10], bits[6]
            bits[0], bits[6] = bits[6], bits[0]
            bits[1], bits[8] = bits[8], bits[1]
            bits[2], bits[9] = bits[9], bits[2]
        h = sum(bits[3 + i] << i for i in range(8))
        l = (bits[0] | (bits[1] << 1) | (bits[2] << 2)) if not flag else 8
        G[h, l] = D_act[a]
        present[h, l] = True
    for h in range(168):
        for l in range(9):
            if not present[h, l]:
                G[h, l] = G[h, 0] ^ G[0, l] ^ G[0, 0]
    Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]
    return Mix, present[1:, 1:]


def build_grid_power2(D_act: np.ndarray, M: int) -> tuple[np.ndarray, np.ndarray]:
    A, m = D_act.shape
    H_full = A // M
    G = D_act[: H_full * M].reshape(H_full, M, m)
    Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]
    return Mix, np.ones(Mix.shape[:2], dtype=bool)


def solve_srre(Mix: np.ndarray, live_mask: np.ndarray, groups: list[int], mode: str = "auto", seed: int = 42):
    """Exact Staged Residual Row-Elimination (SRRE)!
    Kills partial rows FIRST (cheaper!), then full rows, using exact GF(2) fanout from prior stages.
    Verifies 100% exact reconstruction on every live cell of Mix!
    """
    H_mix, L, m = Mix.shape
    assert sum(groups) == m
    # Order rows by number of live slices ascending so partial rows are killed FIRST!
    row_weights = live_mask.sum(axis=1)
    row_order = list(np.argsort(row_weights, kind="stable"))

    prev_P = []  # list of (H_mix, L) uint8 binary matrices from completed writes
    all_writes = []  # (y_int, z_int, F_vec, G_vec, s_full_int)
    off = 0
    stage_logs = []

    for gi, b in enumerate(groups):
        sub_Mix = Mix[:, :, off : off + b].copy()  # (H_mix, L, b)
        # Step A: Determine max prefix of `row_order` whose live cells can be spanned by `prev_P`!
        killed_rows = []
        killed_cells = []
        if prev_P:
            W_prev = len(prev_P)
            P_stack = np.stack(prev_P, axis=0)  # (W_prev, H_mix, L)
            # Incrementally add rows in row_order while rank of P_stack restricted to live cells stays FULL!
            piv = {}
            cur_cells = []
            for r in row_order:
                r_cells = [(r, l) for l in range(L) if live_mask[r, l]]
                if len(cur_cells) + len(r_cells) > W_prev:
                    break
                # Check if adding r_cells keeps full row-rank in W_prev!
                piv_try = piv.copy()
                ok_row = True
                for (rr, ll) in r_cells:
                    v = 0
                    for wi in np.flatnonzero(P_stack[:, rr, ll]):
                        v |= 1 << int(wi)
                    while v:
                        pb = (v & -v).bit_length() - 1
                        if pb in piv_try:
                            v ^= piv_try[pb]
                        else:
                            piv_try[pb] = v
                            break
                    else:
                        ok_row = False
                        break
                if ok_row:
                    piv = piv_try
                    cur_cells.extend(r_cells)
                    killed_rows.append(r)
                else:
                    break
            killed_cells = cur_cells
            if killed_cells:
                # Solve A_kill @ X = B_kill where A_kill is (len(killed_cells), W_prev), B_kill is (len(killed_cells), b)
                A_kill = np.zeros((len(killed_cells), W_prev), dtype=np.uint8)
                B_kill = np.zeros((len(killed_cells), b), dtype=np.uint8)
                for idx_c, (rr, ll) in enumerate(killed_cells):
                    A_kill[idx_c] = P_stack[:, rr, ll]
                    B_kill[idx_c] = sub_Mix[rr, ll]
                X_fan = gf2_solve_mat(A_kill, B_kill)  # (W_prev, b)
                # Update sub_Mix residual AND record fanout into existing writes!
                for wi in range(W_prev):
                    mask_b = 0
                    for bj in np.flatnonzero(X_fan[wi]):
                        mask_b |= 1 << (off + int(bj))
                    if mask_b:
                        y_i, z_i, F_v, G_v, s_old = all_writes[wi]
                        all_writes[wi] = (y_i, z_i, F_v, G_v, s_old ^ mask_b)
                        sub_Mix ^= P_stack[wi, :, :, None] & X_fan[wi][None, None, :]
                # Zero out dead cells so they don't add spurious rank!
                sub_Mix[~live_mask] = 0
                for rr in killed_rows:
                    assert not np.any(sub_Mix[rr]), f"Killed row {rr} not zero!"

        # Active rows remaining for this stage:
        killed_set = set(killed_rows)
        rem_rows = [r for r in range(H_mix) if r not in killed_set]
        M_rem = sub_Mix[rem_rows].reshape(len(rem_rows), L * b)
        phi0 = gf2_nullspace(M_rem)
        d_phi = phi0.shape[0]

        use_dual_s = (mode == "s") or (mode == "auto" and (L >= 10 or b <= 16))
        chosen = None
        # Compute candidate d_target range (matching parity of L*b)
        max_d = min(d_phi, L - 2 + b // 2 + 12)
        if (L * b - max_d) % 2 != 0:
            max_d -= 1
        d_cands = [d for d in range(max_d, -1, -2)]

        t0 = time.time()
        if use_dual_s:
            phi_b = np.zeros((d_phi, b), dtype=np.uint16)
            for l in range(L):
                phi_b |= (phi0[:, l * b : (l + 1) * b].astype(np.uint16) << l)
            phi_c = np.ascontiguousarray(phi_b, dtype=np.uint16)
            out_s = np.zeros(256, dtype=np.uint32)
            out_y = np.zeros(256, dtype=np.uint32)
            out_z = np.zeros(256, dtype=np.uint32)
            npairs = ctypes.c_int(0)
            for dt in d_cands:
                ok = lib_s.solve_dual_s(
                    L, b, d_phi, dt,
                    phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    seed + 131 * gi + 1000 * dt, 8, 4,
                    out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    ctypes.byref(npairs),
                )
                if ok:
                    npv = int(npairs.value)
                    chosen = (dt, npv, out_s[:npv].astype(np.uint64), out_y[:npv].copy(), out_z[:npv].copy())
                    break
        else:
            phi_L = np.zeros((d_phi, L), dtype=np.uint64)
            wts = np.uint64(1) << np.arange(b, dtype=np.uint64)
            for l in range(L):
                phi_L[:, l] = (phi0[:, l * b : (l + 1) * b].astype(np.uint64) @ wts).astype(np.uint64)
            phi_c = np.ascontiguousarray(phi_L, dtype=np.uint64)
            out_s = np.zeros(256, dtype=np.uint64)
            out_y = np.zeros(256, dtype=np.uint32)
            out_z = np.zeros(256, dtype=np.uint32)
            npairs = ctypes.c_int(0)
            for dt in d_cands:
                ok = lib_59.solve_pairs_64(
                    L, b, d_phi, dt,
                    phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    seed + 131 * gi + 1000 * dt, 8, 4,
                    out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    ctypes.byref(npairs),
                )
                if ok:
                    npv = int(npairs.value)
                    chosen = (dt, npv, out_s[:npv].copy(), out_y[:npv].copy(), out_z[:npv].copy())
                    break

        assert chosen is not None, f"Stage {gi} (b={b}, L={L}, d_phi={d_phi}) failed!"
        dt, npv, s_arr, y_arr, z_arr = chosen
        el = time.time() - t0

        # Solve for F_rem, G_rem (on ALL H_mix rows, with 0 on killed_rows!)
        B_mat = np.zeros((L * b, 2 * npv), dtype=np.uint8)
        for i in range(npv):
            sv = int(s_arr[i]); yv = int(y_arr[i]); zv = int(z_arr[i])
            s_bits = np.array([(sv >> o) & 1 for o in range(b)], dtype=np.uint8)
            for l in range(L):
                if (yv >> l) & 1: B_mat[l * b : (l + 1) * b, 2 * i] = s_bits
                if (zv >> l) & 1: B_mat[l * b : (l + 1) * b, 2 * i + 1] = s_bits
        H_sol = gf2_solve_mat(B_mat, M_rem.T)  # (2*npv, len(rem_rows))
        assert np.array_equal((B_mat @ H_sol) & 1, M_rem.T)

        for i in range(npv):
            F_full = np.zeros(H_mix, dtype=np.uint8)
            G_full = np.zeros(H_mix, dtype=np.uint8)
            F_full[rem_rows] = H_sol[2 * i]
            G_full[rem_rows] = H_sol[2 * i + 1]
            yv = int(y_arr[i]); zv = int(z_arr[i])
            y_vec = np.array([(yv >> l) & 1 for l in range(L)], dtype=np.uint8)
            z_vec = np.array([(zv >> l) & 1 for l in range(L)], dtype=np.uint8)
            # Contribution to Mix: F_full[:, None] & y_vec[None, :] ^ G_full[:, None] & z_vec[None, :]
            # Wait: B_mat col 2*i was y*s (multiplied by F_full), col 2*i+1 was z*s (multiplied by G_full)!
            # In circuit: (y + G)(z + F) = y*F + z*G (+ pure high + pure low)!
            P_i = (F_full[:, None] & y_vec[None, :]) ^ (G_full[:, None] & z_vec[None, :])
            prev_P.append(P_i)
            all_writes.append((yv, zv, F_full, G_full, int(s_arr[i]) << off))

        stage_logs.append(f"b={b}(kill={len(killed_rows)},d={dt}/{d_phi},W={npv},{el:.1f}s)")
        off += b

    # Verify 100% exact reconstruction on ALL live cells of Mix!
    recon = np.zeros_like(Mix)
    for (yv, zv, F_full, G_full, s_full) in all_writes:
        y_vec = np.array([(yv >> l) & 1 for l in range(L)], dtype=np.uint8)
        z_vec = np.array([(zv >> l) & 1 for l in range(L)], dtype=np.uint8)
        P_i = (F_full[:, None] & y_vec[None, :]) ^ (G_full[:, None] & z_vec[None, :])
        for bj in range(m):
            if (s_full >> bj) & 1:
                recon[:, :, bj] ^= P_i
    assert np.array_equal(recon[live_mask], Mix[live_mask]), "SRRE reconstruction mismatch!"
    return len(all_writes), stage_logs


def get_batch_active(aw: np.ndarray, k: int, J: int) -> np.ndarray:
    K = math.ceil(75 / J)
    aw_pad = np.pad(aw.astype(np.int64), ((0, 0), (0, K * J - 75)))
    nxt = aw_pad[:, k * J : (k + 1) * J]
    prv = np.zeros_like(nxt) if k == 0 else aw_pad[:, (k - 1) * J : k * J]
    D_J = prv ^ nxt
    return np.stack([(D_J[:, j] >> b) & 1 for j in range(J) for b in range(6)], axis=1).astype(np.uint8)


def main():
    awA = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz")["angle_words"]
    awB = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v4apex_rtx5050_allgreen\submission_28_63_24_columns.npz")["angle_words"]

    configs = [
        # (label, target, J, M, H, enc, hi_base, Q, T_non, lam, grid_fn, groups)
        # Target A M=12, H=128 (enc=2, lo=0, hbits=7 -> hi_min = 128 - (1+7+(J-7)) = 127 - J)
        ("TargetA J=8  M=12 [16,16,16]",    "A",  8, 12, 128,  2, 119, 426, 6439, 46.925204247, build_grid_targetA_M12, [16, 16, 16]),
        ("TargetA J=9  M=12 [15,14,13,12]", "A",  9, 12, 128,  2, 118, 433, 6439, 46.925204247, build_grid_targetA_M12, [15, 14, 13, 12]),
        ("TargetA J=9  M=12 [18,18,18]",    "A",  9, 12, 128,  2, 118, 433, 6439, 46.925204247, build_grid_targetA_M12, [18, 18, 18]),
        ("TargetA J=10 M=12 [16,15,15,14]", "A", 10, 12, 128,  2, 117, 440, 6439, 46.925204247, build_grid_targetA_M12, [16, 15, 15, 14]),
        ("TargetA J=10 M=12 [14,13,12,11,10]", "A", 10, 12, 128, 2, 117, 440, 6439, 46.925204247, build_grid_targetA_M12, [14, 13, 12, 11, 10]),
        # Target A M=10, H=152+1 (enc=10, lo=0, hbits=8, sg=J -> sg_hi = J-6 -> hi_min = 153 - (9 + J - 6) = 150 - J)
        ("TargetA J=7  M=10 [21,21]",       "A",  7, 10, 153, 10, 143, 419, 6439, 46.925204247, build_grid_targetA_M10, [21, 21]),
        ("TargetA J=8  M=10 [25,23]",       "A",  8, 10, 153, 10, 142, 426, 6439, 46.925204247, build_grid_targetA_M10, [25, 23]),
        ("TargetA J=9  M=10 [20,18,16]",    "A",  9, 10, 153, 10, 141, 433, 6439, 46.925204247, build_grid_targetA_M10, [20, 18, 16]),
        # Target A M=9, H=168 (enc=10, lo=0, sg_hi = J-5 -> hi_min = 168 - (9 + J - 5) = 164 - J)
        ("TargetA J=7  M=9  [42]",          "A",  7,  9, 168, 10, 157, 419, 6439, 46.925204247, build_grid_targetA_M9,  [42]),
        ("TargetA J=8  M=9  [24,24]",       "A",  8,  9, 168, 10, 156, 426, 6439, 46.925204247, build_grid_targetA_M9,  [24, 24]),
        # Target A M=8, H=185 (enc=0, lo=0, sg_hi = J-4 -> hi_min = 185 - (9 + J - 4) = 180 - J)
        ("TargetA J=7  M=8  [42]",          "A",  7,  8, 185,  0, 173, 419, 6439, 46.925204247, lambda D: build_grid_power2(D, 8), [42]),
        # Target B M=16, H=115 (enc=0, lo=11-J, sg_hi=0 -> hi_min = 115 - 8 = 107)
        ("TargetB J=8  M=16 [9,9,8,8,7,7]",       "B",  8, 16, 115, 0, 110, 411, 5885, 46.929163043, lambda D: build_grid_power2(D, 16), [9, 9, 8, 8, 7, 7]),
        ("TargetB J=9  M=16 [9,9,9,9,9,9]",       "B",  9, 16, 115, 0, 109, 418, 5885, 46.929163043, lambda D: build_grid_power2(D, 16), [9, 9, 9, 9, 9, 9]),
        ("TargetB J=10 M=16 [9,9,9,8,8,8,8]",     "B", 10, 16, 115, 0, 108, 425, 5885, 46.929163043, lambda D: build_grid_power2(D, 16), [9, 9, 9, 8, 8, 8, 8]),
        ("TargetB J=10 M=16 [10,10,10,10,10,9]",  "B", 10, 16, 115, 0, 108, 425, 5885, 46.929163043, lambda D: build_grid_power2(D, 16), [10, 10, 10, 10, 10, 9]),
    ]

    for label, tgt, J, M, H, enc, hi_lo_min, Q, T_non, lam, gfn, grps in configs:
        aw = awA if tgt == "A" else awB
        D_act = get_batch_active(aw, k=1, J=J)
        if sum(grps) < D_act.shape[1]:
            D_act = D_act[:, : sum(grps)]  # simulate eliminated col on TargetB J=10
        Mix, lmask = gfn(D_act)
        try:
            W_tot, slogs = solve_srre(Mix, lmask, grps, seed=77)
            # Project full K-loader score (k=0 pays +J extra for no sign-gauge; k=K-1 has fewer bits)
            K = math.ceil(75 / J)
            n_last = 75 - (K - 1) * J
            c_mid = hi_lo_min + enc + W_tot
            c_0 = c_mid + J
            c_last = hi_lo_min + enc + int(round(W_tot * (n_last / J)))
            tot_pass = c_0 + (K - 2) * c_mid + c_last
            score = lam * Q * (T_non + 2 * tot_pass) / 1e6
            print(f"{label:36s} | W={W_tot:3d} mid={c_mid:3d} pass~{tot_pass:4d} | PROJ={score:6.2f}M | " + " + ".join(slogs), flush=True)
        except Exception as ex:
            print(f"{label:36s} | FAILED: {ex}", flush=True)


if __name__ == "__main__":
    main()
