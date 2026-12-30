# SPDX-License-Identifier: Apache-2.0
"""Diagnostic 0: Inspect #148 table, per-batch algebraic structure, gauges, and existing .kmb costs."""
from __future__ import annotations

import numpy as np
from guard_n4 import INP_148_REL, INP_148_SUB, WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths

setup_apache_paths()
from verify136 import decode_kmb, is_zero_carrier_words, pack_u1, word_bit_vectors


def gf2_rank_ints(vecs: list[int]) -> int:
    piv = {}
    for v in vecs:
        x = int(v)
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                piv[p] = x
                break
    return len(piv)


def gf2_rank_mat(M: np.ndarray) -> int:
    rows = [int.from_bytes(np.packbits(r.astype(np.uint8), bitorder="little"), "little") for r in M]
    return gf2_rank_ints(rows)


def main():
    with np.load(INP_148_SUB, allow_pickle=False) as z:
        keys = list(z.keys())
        words = z["angle_words"].copy()
        print("NPZ keys:", keys)
        for k in keys:
            print(f"  {k}: shape={z[k].shape} dtype={z[k].dtype}")
    A, N_ang = words.shape
    print(f"A={A}, N_ang={N_ang}, min={words.min()}, max={words.max()}")

    # Analyze all 15 batches and existing .kmb files
    sel_bits = [pack_u1(((np.arange(A) >> b) & 1).astype(np.uint8)) for b in range(11)]
    all1 = (1 << A) - 1
    batches_info = []
    tot_ccx = 0
    for k in range(15):
        raw = (INP_148_REL / f"angle_k_{k}.kmb").read_bytes()
        nq, ops = decode_kmb(raw)
        ccx = sum(o[0] == "CCX" for o in ops)
        ccz = sum(o[0] == "CCZ" for o in ops)
        hmr = sum(o[0] == "HMR" for o in ops)
        tot_ccx += ccx + 0.5 * ccz

        prev = np.zeros((A, 5), dtype=np.uint8) if k == 0 else words[:, 5 * (k - 1) : 5 * k]
        nxt = words[:, 5 * k : 5 * (k + 1)]
        delta = prev ^ nxt

        # Check gauge bits b6^b5
        g_prev = ((prev >> 6) ^ (prev >> 5)) & 1
        g_nxt = ((nxt >> 6) ^ (nxt >> 5)) & 1
        g_same = bool(np.array_equal(g_prev, g_nxt))
        zc_nxt = is_zero_carrier_words(nxt)
        # Check if g_nxt is pure-high on M=16 (a>>4) or M=8 (a>>3)
        g_pure16 = all(np.all(g_nxt[16 * h : min(A, 16 * (h + 1))] == g_nxt[16 * h]) for h in range((A + 15) // 16))
        g_pure8 = all(np.all(g_nxt[8 * h : min(A, 8 * (h + 1))] == g_nxt[8 * h]) for h in range((A + 7) // 8))

        # Unpack delta into (A, 35) bits
        dbits = np.zeros((A, 35), dtype=np.uint8)
        for j in range(5):
            for b in range(7):
                dbits[:, 7 * j + b] = (delta[:, j] >> b) & 1

        # Compute mixed rank on M=16 (92 full banks) and M=8 (184 full banks)
        d16 = dbits[: 92 * 16].reshape(92, 16, 35)
        c16 = d16 ^ d16[:, :1, :] ^ d16[:1, :, :] ^ d16[:1, :1, :]
        # Output rank (m16)
        m16 = gf2_rank_mat(c16.reshape(-1, 35))
        # Low rank (L16)
        L16 = gf2_rank_mat(c16.transpose(1, 0, 2).reshape(16, -1))
        # High rank (H16)
        H16 = gf2_rank_mat(c16.reshape(92, -1))

        # M=8 (184 full banks)
        d8 = dbits[: 184 * 8].reshape(184, 8, 35)
        c8 = d8 ^ d8[:, :1, :] ^ d8[:1, :, :] ^ d8[:1, :1, :]
        m8 = gf2_rank_mat(c8.reshape(-1, 35))
        L8 = gf2_rank_mat(c8.transpose(1, 0, 2).reshape(8, -1))
        H8 = gf2_rank_mat(c8.reshape(184, -1))

        # Linear invariants in w (35 bits) on (prev, nxt): delta_bits rank
        rk_delta_lin = gf2_rank_mat(dbits.T)  # number of active linear word directions
        n_lin_inv = 35 - rk_delta_lin

        # Check how many pure-high controls exist in linear span of prev & nxt invariant space
        # Find nullspace of dbits (vectors u in GF(2)^35 s.t. dbits @ u == 0)
        info = dict(
            k=k, ccx=ccx, ccz=ccz, nq=nq, hmr=hmr,
            g_same=g_same, zc_nxt=zc_nxt, g_pure16=g_pure16, g_pure8=g_pure8,
            n_lin_inv=n_lin_inv, m16=m16, L16=L16, H16=H16, m8=m8, L8=L8, H8=H8,
        )
        batches_info.append(info)
        print(
            f"B{k:02d}: CCX={ccx:3d}+{ccz} Q={nq:3d} lin_inv={n_lin_inv:2d} "
            f"g_same={int(g_same)} g_p16={int(g_pure16)} zc={int(zc_nxt)} | "
            f"M16:(m={m16:2d},L={L16:2d},H={H16:2d}) M8:(m={m8:2d},L={L8:2d},H={H8:3d})"
        )

    print(f"Total CCX/pass = {tot_ccx}, Peak RSS = {peak_rss_bytes()/1e6:.2f} MB")

    # Check if gauge bits are identical across ALL 15 batches and what their exact algebraic degree/rank is!
    g_all = ((words >> 6) ^ (words >> 5)) & 1  # (A, 75)
    g0 = g_all[:, :5]
    all_match = all(np.array_equal(g0, g_all[:, 5 * k : 5 * (k + 1)]) for k in range(15))
    print(f"Gauge bits identical across all 15 batches: {all_match}")
    g0_h16 = g0[::16]  # (93, 5)
    print(f"Gauge on H16 (93x5): unique rows={len(np.unique(g0_h16, axis=0))}, col sums={g0_h16.sum(axis=0).tolist()}")
    # Check ANF degree of g0 on H16 (first 92 rows? or 128? Let's check rank with 1 + h0..h6)
    h16_bits = [pack_u1(((np.arange(93) >> b) & 1).astype(np.uint8)) for b in range(7)]
    h16_all1 = (1 << 93) - 1
    g_vecs = [pack_u1(g0_h16[:, j]) for j in range(5)]
    print(f"Rank(1, h0..h6) on 93 = {gf2_rank_ints([h16_all1] + h16_bits)}")
    print(f"Rank(1, h0..h6, g0..g4) on 93 = {gf2_rank_ints([h16_all1] + h16_bits + g_vecs)}")
    # Check if g0..g4 are quadratic in h0..h6!
    quad_h = [h16_bits[i] & h16_bits[j] for i in range(7) for j in range(i + 1, 7)]
    r_quad = gf2_rank_ints([h16_all1] + h16_bits + quad_h)
    r_quad_g = gf2_rank_ints([h16_all1] + h16_bits + quad_h + g_vecs)
    print(f"Quad span rank on 93: {r_quad}, with g0..g4: {r_quad_g} (is g0..g4 quadratic in h? {r_quad == r_quad_g})")

    safe_dump_json(WORK_DIR / "diag0_148_audit.json", dict(
        A=A, N_ang=N_ang, total_ccx=tot_ccx, gauge_all_match=all_match,
        gauge_is_quad=(r_quad == r_quad_g), batches=batches_info,
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    ))


if __name__ == "__main__":
    main()
