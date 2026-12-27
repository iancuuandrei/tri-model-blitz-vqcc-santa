# SPDX-License-Identifier: Apache-2.0
"""Test involution61.dll generalized L=7 FWHT Beam Search + exact Theorem 9 dead-cell solving
on Target A (11,127,37) J=5 M=8!
"""
from __future__ import annotations
import ctypes, math, sys, time
from pathlib import Path
import numpy as np

WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon61_allgreen_753092_sub255m")
sys.path.insert(0, str(WS))
from phase1_optimize_dead_packing import (
    exact_deadmask, optimize_commuting_topo, optimize_row_perm_targetA, gf2_nullspace
)

lib = ctypes.CDLL(str(WS / "involution61.dll"))
lib.solve_pairs_beam_l7_gen.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
]
lib.solve_pairs_beam_l7_gen.restype = ctypes.c_int


def solve_flex_banks_theorem9(D_cur_blk, D_prev_blk, dead_blk, flex_banks, Q_rows):
    """Given Q_rows: (d, 210) uint8 over F_2 (satisfied by all rigid banks!),
    edit ONLY dead cells of D_cur_blk in `flex_banks` so Q_rows @ Mix[h] == 0 for EVERY flex bank h!
    Returns (ok, D_cur_edited).
    """
    d_q = Q_rows.shape[0]
    m = 30
    cur = D_cur_blk.copy()
    prev = D_prev_blk
    D_k = prev ^ cur
    D_act = np.stack([(D_k[:1472, j] >> b) & 1 for j in range(5) for b in range(6)], axis=1).astype(np.uint8)
    G = D_act.reshape(184, 8, m)
    Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (183, 7, 30)

    for h in flex_banks:
        # Collect all free dead variables (l in 0..7, j in 0..4, b in 0..5) in bank h!
        vars_info = []  # (l, j, b)
        cols = []       # list of d_q-bit ints (effect of flipping var on Q_rows @ Mix[h-1])
        for l in range(8):
            a = 8 * h + l
            for j in range(5):
                if not dead_blk[a, j]:
                    continue
                for b in range(6):
                    col_bit = 6 * j + b
                    if l >= 1:
                        # Flips ONLY Mix[h-1, l-1, col_bit] -> column is Q_rows[:, (l-1)*30 + col_bit]!
                        qcol = Q_rows[:, (l - 1) * m + col_bit]
                    else:
                        # Flips Mix[h-1, 0..6, col_bit] simultaneously!
                        qcol = np.bitwise_xor.reduce([Q_rows[:, ll * m + col_bit] for ll in range(7)], axis=0)
                    v = 0
                    for r in np.flatnonzero(qcol):
                        v |= 1 << int(r)
                    vars_info.append((l, j, b))
                    cols.append(v)
        # Current syndrome: Q_rows @ Mix[h-1].ravel()
        syn_vec = (Q_rows @ Mix[h - 1].reshape(210)) & 1
        syn = 0
        for r in np.flatnonzero(syn_vec):
            syn |= 1 << int(r)
        if syn == 0:
            continue
        # Solve over GF(2)
        piv = {}
        for vi, cv in enumerate(cols):
            x = cv; c = 1 << vi
            while x:
                pb = (x & -x).bit_length() - 1
                if pb in piv:
                    pv, pc = piv[pb]; x ^= pv; c ^= pc
                else:
                    piv[pb] = (x, c); break
        x = syn; sol = 0
        while x:
            pb = (x & -x).bit_length() - 1
            if pb not in piv:
                return False, None
            pv, pc = piv[pb]; x ^= pv; sol ^= pc
        # Apply flips to cur (and keep bit 6 = bit 5 ^ (cur>>6 ^ cur>>5)!)
        while sol:
            vi = (sol & -sol).bit_length() - 1
            sol ^= (1 << vi)
            l, j, b = vars_info[vi]
            a = 8 * h + l
            cur[a, j] ^= (1 << b)
            if b == 5:
                cur[a, j] ^= (1 << 6)  # preserve bit 6 ^ bit 5 invariant!
    # Double check ALL 183 rows satisfy Q_rows @ Mix == 0!
    D_k2 = prev ^ cur
    D_act2 = np.stack([(D_k2[:1472, j] >> b) & 1 for j in range(5) for b in range(6)], axis=1).astype(np.uint8)
    G2 = D_act2.reshape(184, 8, m)
    Mix2 = (G2 ^ G2[:, :1, :] ^ G2[:1, :, :] ^ G2[:1, :1, :])[1:, 1:, :]
    syn_all = (Mix2.reshape(183, 210) @ Q_rows.T) & 1
    assert not np.any(syn_all), "Theorem 9 verification failed!"
    return True, cur


def main():
    z = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz", allow_pickle=False)
    aw = np.asarray(z["angle_words"], dtype=np.int64)
    edges = np.asarray(z["tree_edges"], dtype=np.int64)
    dead = exact_deadmask(aw, edges)
    topo = optimize_commuting_topo(edges, dead, J=5)
    perm, ro_info, tot_banks = optimize_row_perm_targetA(dead[:, topo], R=11, B=127, J=5)
    aw_p = aw[perm][:, topo].copy()
    dead_p = dead[perm][:, topo]

    print(f"Testing generalized Beam-FWHT + exact Theorem 9 on Target A J=5 M=8 (tot_full_dead_banks={tot_banks}):", flush=True)
    tot_W = 0
    for k in range(15):
        sl = slice(5 * k, 5 * (k + 1))
        prev = np.zeros((1473, 5), dtype=np.int64) if k == 0 else aw_p[:, 5 * (k - 1) : 5 * k]
        cur = aw_p[:, sl].copy()
        d_blk = dead_p[:, sl]

        # First zero out full all-5-dead banks (copying row 0 or ref bank)
        d_banks = d_blk[:1472].reshape(184, 8, 5)
        full_dead = [h for h in range(1, 184) if np.all(d_banks[h])]

        # Flex banks: banks with >= 5 dead cells across l=0..7 (>= 30 free bits, easily solves d <= 24!)
        free_cnt = [int(d_banks[h].sum()) * 6 for h in range(1, 184)]
        flex = [h for h in range(1, 184) if free_cnt[h - 1] >= 30]
        rigid = [h for h in range(1, 184) if free_cnt[h - 1] < 30]

        D_k = prev ^ cur
        D_act = np.stack([(D_k[:1472, j] >> b) & 1 for j in range(5) for b in range(6)], axis=1).astype(np.uint8)
        G = D_act.reshape(184, 8, 30)
        Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]
        M_rigid = Mix[[h - 1 for h in rigid]].reshape(len(rigid), 210)
        phi0 = gf2_nullspace(M_rigid)
        d_phi = phi0.shape[0]
        phi_7 = np.zeros((d_phi, 7), dtype=np.uint64)
        wts = np.uint64(1) << np.arange(30, dtype=np.uint64)
        for l in range(7):
            phi_7[:, l] = (phi0[:, l * 30 : (l + 1) * 30].astype(np.uint64) @ wts).astype(np.uint64)
        phi_c = np.ascontiguousarray(phi_7, dtype=np.uint64)
        out_s = np.zeros(256, dtype=np.uint64)
        out_y = np.zeros(256, dtype=np.uint32)
        out_z = np.zeros(256, dtype=np.uint32)
        out_qlo = np.zeros(32, dtype=np.uint64)
        out_qhi = np.zeros(32, dtype=np.uint64)
        npv = ctypes.c_int(0)

        t0 = time.time()
        hit = None
        for dt in [24, 22, 20, 18]:
            if dt > d_phi: continue
            bw = 192 if dt >= 22 else 128
            nr = 8 if dt >= 22 else 4
            ok = lib.solve_pairs_beam_l7_gen(
                30, d_phi, dt, bw, phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                777 + 131 * k + 1000 * dt, nr, 8,
                out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_qlo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                out_qhi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.byref(npv),
            )
            if ok:
                # Reconstruct Q_rows (dt, 210) from out_qlo/out_qhi!
                Q_rows = np.zeros((dt, 210), dtype=np.uint8)
                for qi in range(dt):
                    m_full = int(out_qlo[qi]) | (int(out_qhi[qi]) << 64)
                    while m_full:
                        bit = (m_full & -m_full).bit_length() - 1
                        Q_rows[qi] ^= phi0[bit]
                        m_full ^= (1 << bit)
                ok9, cur_new = solve_flex_banks_theorem9(cur, prev, d_blk, flex, Q_rows)
                if ok9:
                    aw_p[:, sl] = cur_new
                    hit = (dt, int(npv.value), time.time() - t0)
                    break
        assert hit is not None
        dt, W, el = hit
        tot_W += W
        print(f"  Batch {k:2d}: full={len(full_dead):2d} flex={len(flex):2d} d_phi={d_phi:2d} -> EXACT Theorem9 hit d={dt:2d} W={W:2d} ({el:4.1f}s)", flush=True)
    print(f"TOTAL W across 15 batches = {tot_W} (vs 1440 in #59 -> -{1440 - tot_W} writes!!)")


if __name__ == "__main__":
    main()
