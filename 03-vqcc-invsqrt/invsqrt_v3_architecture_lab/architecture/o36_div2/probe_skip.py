# SPDX-License-Identifier: Apache-2.0
"""Probe m=7 Q=36 skip baseline: DIV2 invariants and FOLD_K feature spaces."""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

SKIP = Path(__file__).resolve().parents[1] / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from exception import adjust_pre_div2
from prefix import solve


def pack(v: np.ndarray) -> int:
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")


def cols(x: np.ndarray, n: int) -> list[np.ndarray]:
    return [((x >> i) & 1).astype(np.uint8) for i in range(n)]


def j1_carries(D_in: np.ndarray, v: np.ndarray) -> list[np.ndarray]:
    """Compute exact carries c_2..c_8 and top_out of DIV2 j=1 (same forward & reverse!)."""
    bits = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
    frame = bits[17] ^ 1  # ~s where s = u[18] = D_in[17]
    # div = [1, v0, v1, v2, v3, v4, v5, v6, 1], win = u[8..17]
    # i=0: div[0]=1, cin=0 => c1 = ~(win[0]^frame) = bits[8] ^ frame ^ 1? Wait:
    # Let's match scale.py low_carries!
    # In scale.py: frame = bits[17] ^ 1; carry = bits[8] ^ frame (wait: win_framed[0] = bits[8] ^ 1 ^ s = bits[8] ^ frame).
    # MAJ(1, win_framed[0], 0) = win_framed[0] = bits[8] ^ frame!
    # And in NW._form_b: a=ONE, cr=0 => alias(bw, 0), so c1 = bw_framed = bits[8] ^ frame!
    carry = bits[8] ^ frame
    out = []
    # i=1..7: div[i] = v[i-1] = bits[18 + i - 1], win_framed[i] = bits[8 + i] ^ frame
    for i in range(1, 8):
        ai = bits[17 + i]  # v[i-1]
        bi = bits[8 + i] ^ frame
        carry = carry ^ ((carry ^ ai) & (carry ^ bi))
        out.append(carry)
    # i=8: div[8] = 1, win_framed[8] = bits[16] ^ frame
    # top_out = MAJ(1, bits[16]^frame, c8) = (bits[16]^frame) | c8
    top_carry = (bits[16] ^ frame) | carry
    out.append(top_carry)
    return out  # [c2, c3, c4, c5, c6, c7, c8, c9(=top_carry)]


def probe_fold_k():
    print("=== 1. FOLD_K Feature Space Analysis (x = 1..255) ===")
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
    v = q_in - 128
    y_ge8 = (k_orig >= 8).astype(np.uint8)
    y_eq8 = (k_orig == 8).astype(np.uint8)
    y_eq9 = (k_orig == 9).astype(np.uint8)
    print(f"Counts in x=1..255: k=7: {np.sum(k_orig==7)}, k=8: {np.sum(y_eq8)}, k=9: {np.sum(y_eq9)}")

    base = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
    carries = j1_carries(D_in, v)  # c2..c8, c9 (8 features!)

    for n_c in (0, 1, 3, 5, 7, 8):
        feats = base + carries[:n_c]
        names = [f"D{i}" for i in range(18)] + [f"v{i}" for i in range(7)] + [f"c{i+2}" for i in range(n_c)]
        nf = len(feats)
        # Check affine separability of k=9 vs k=8 on the 63 points (k>=8)
        m63 = (k_orig >= 8)
        cols63 = [pack(np.ones(int(m63.sum()), dtype=np.uint8))] + [pack(f[m63]) for f in feats]
        sol_9_on_63 = solve(cols63, pack(y_eq9[m63]))
        # Check affine separability of k>=8, k=8, k=9 on ALL 255 points
        cols255 = [pack(np.ones(255, dtype=np.uint8))] + [pack(f) for f in feats]
        sol_ge8_255 = solve(cols255, pack(y_ge8))
        sol_eq9_255 = solve(cols255, pack(y_eq9))
        # Check how many GF(2) nullspace vectors exist on the 63 points!
        basis = {}
        rank63 = 0
        for col in cols63:
            w = col
            while w:
                p = w.bit_length() - 1
                if p not in basis:
                    basis[p] = w
                    rank63 += 1
                    break
                w ^= basis[p]
        # Also check on the 12 points of k=9: rank of cols on k=9
        m12 = (k_orig == 9)
        basis12 = {}
        rank12 = 0
        for col in [pack(np.ones(12, dtype=np.uint8))] + [pack(f[m12]) for f in feats]:
            w = col
            while w:
                p = w.bit_length() - 1
                if p not in basis12:
                    basis12[p] = w
                    rank12 += 1
                    break
                w ^= basis12[p]
        print(f"n_carries={n_c} ({nf} feats): "
              f"k9_affine_on_63={sol_9_on_63 is not None} (mask={sol_9_on_63}), "
              f"kge8_aff_255={sol_ge8_255 is not None}, k9_aff_255={sol_eq9_255 is not None}, "
              f"rank63={rank63}/{nf+1}, rank12={rank12}/{nf+1}")
        if sol_9_on_63 is not None and n_c <= 7:
            # Verify!
            val = np.zeros(255, dtype=np.uint8)
            if sol_9_on_63 & 1:
                val ^= 1
            for j, f in enumerate(feats):
                if (sol_9_on_63 >> (j + 1)) & 1:
                    val ^= f
            assert np.array_equal(val[m63], y_eq9[m63])
            # Also check how many k=7 points have val==1 vs val==0!
            k7_1 = int(val[k_orig == 7].sum())
            print(f"   -> LINEAR k9-on-63 FOUND! On k=7: {k7_1} ones, {192 - k7_1} zeros")


def probe_div2():
    print("\n=== 2. DIV2 Reachable State & Invariant Scan ===")
    N_ALL = 3133452
    rng = np.random.default_rng(12345)
    x = np.unique(np.r_[
        np.arange(1, 2049, dtype=np.int64),
        [4**j + d for j in range(1, 11) for d in (-2, -1, 0, 1, 2)],
        rng.integers(1, N_ALL + 1, 10000, dtype=np.int64),
    ])
    x = x[(x >= 1) & (x <= N_ALL)]
    k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
    v = q_in - 128
    print(f"Sample size={len(x)}: D_in in [{D_in.min()}, {D_in.max()}] "
          f"(18-bit signed range [-131072, 131071]), P in [{P.min()}, {P.max()}]")
    # Check bit17 vs bit16 of D_in!
    b17 = (D_in >> 17) & 1
    b16 = (D_in >> 16) & 1
    b15 = (D_in >> 15) & 1
    print(f"D_in: b16!=b17 count={np.sum(b16 != b17)}, b15!=b17 count={np.sum(b15 != b17)}")
    # Check quotient ratio |D_in| / (2*q_in + 1)
    ratio = np.abs(D_in) / (2.0 * q_in + 1.0)
    print(f"max |D_in| / (2q+1) = {ratio.max():.6f}")

    # Simulate exact bit-level DIV2 (m=7) step by step and check affine relations at every row!
    n = len(x)
    u = {i: ((D_in >> i) & 1).astype(np.uint8) for i in range(18)}
    u[18] = u[17].copy()
    div = [np.ones(n, dtype=np.uint8)] + [((v >> i) & 1).astype(np.uint8) for i in range(7)] + [np.ones(n, dtype=np.uint8)]

    def add_bits(src_list, tgt_list, cin_arr):
        """Return (new_tgt_list, carries_list) where carries[i] is carry OUT of position i (c_{i+1})."""
        L = len(tgt_list)
        c_cur = cin_arr.copy()
        new_t = []
        carries = []
        for i in range(L):
            a = src_list[i]
            b = tgt_list[i]
            s_bit = a ^ b ^ c_cur
            c_nxt = (a & b) | (a & c_cur) | (b & c_cur)
            new_t.append(s_bit)
            carries.append(c_nxt)
            c_cur = c_nxt
        return new_t, carries

    ones = np.ones(n, dtype=np.uint8)
    zeros = np.zeros(n, dtype=np.uint8)
    one_pk = pack(ones)

    for j in range(1, 19):
        if j == 12:
            u[-1] = u[8] ^ div[1]
        t = 9 - j
        lo = t if j <= 9 else (0 if j <= 11 else -1)
        s = u[19 - j]
        # Gather live basis BEFORE row j: u[lo..18] + v[0..6] + ONE
        live_keys = sorted(u.keys())
        basis_pre = [one_pk] + [pack(u[k]) for k in live_keys] + [pack(div[1 + i]) for i in range(7)]
        # Check if any u[k] in win is affine in OTHER live wires before row j!
        win_keys = list(range(lo, 19 - j))
        aff_pre = []
        for k in win_keys:
            idx = 1 + live_keys.index(k)
            b_wo = basis_pre[:idx] + [0] + basis_pre[idx + 1:]
            if solve(b_wo, basis_pre[idx]) is not None:
                aff_pre.append(k)

        if j <= 11:
            cin = zeros if j <= 9 else (s if j == 10 else div[1])
            src_arr = [div[k] for k in range(lo - t, 9)] + [zeros]
            tgt_framed = [u[k] ^ ones ^ s for k in win_keys]
            new_tf, carries = add_bits(src_arr, tgt_framed, cin)
            for k, val in zip(win_keys, new_tf):
                u[k] = val ^ ones ^ s
            # Check which carries c_1 .. c_{len-1} are affine in pre/post live wires!
            basis_post = [one_pk] + [pack(u[k]) for k in live_keys] + [pack(div[1 + i]) for i in range(7)]
            aff_c_pre = [i + 1 for i in range(len(carries) - 1) if solve(basis_pre, pack(carries[i])) is not None]
            aff_c_post = [i + 1 for i in range(len(carries) - 1) if solve(basis_post, pack(carries[i])) is not None]
            # Check constant carries
            const_c = [(i + 1, int(carries[i][0])) for i in range(len(carries) - 1) if carries[i].min() == carries[i].max()]
            print(f"j={j:2d} (len={len(win_keys):2d}): aff_pre_u={aff_pre}, aff_c_pre={aff_c_pre}, aff_c_post={aff_c_post}, const_c={const_c}")
        elif j <= 17:
            a, b = div[lo - 2 - t], div[lo - 1 - t]
            h = a ^ (s & (a ^ b))
            src_arr = [div[k] for k in range(lo - t, 9)] + [zeros]
            tgt_framed = [u[k] ^ ones ^ s for k in win_keys]
            new_tf, carries = add_bits(src_arr, tgt_framed, h)
            for k, val in zip(win_keys, new_tf):
                u[k] = val ^ ones ^ s
            basis_post = [one_pk] + [pack(u[k]) for k in live_keys] + [pack(div[1 + i]) for i in range(7)]
            all_c = [h] + carries[:-1]
            aff_c_pre = [i + 1 for i in range(len(all_c)) if solve(basis_pre, pack(all_c[i])) is not None]
            aff_c_post = [i + 1 for i in range(len(all_c)) if solve(basis_post, pack(all_c[i])) is not None]
            print(f"j={j:2d} (len={len(win_keys)+1:2d}): aff_pre_u={aff_pre}, aff_c_pre={aff_c_pre}, aff_c_post={aff_c_post}")
        else:
            a18, b18 = div[6], div[7]
            h18 = a18 ^ (s & (a18 ^ b18))
            x18 = u[-1] ^ ones ^ s
            u[0] = u[0] ^ x18 ^ h18 ^ (x18 & h18)
            basis_post = [one_pk] + [pack(u[k]) for k in live_keys] + [pack(div[1 + i]) for i in range(7)]
            print(f"j=18: aff_pre_u={aff_pre}, h18_aff_pre={solve(basis_pre, pack(h18)) is not None}, "
                  f"h18_aff_post={solve(basis_post, pack(h18)) is not None}, "
                  f"y18_delta_aff_post={solve(basis_post, pack(x18 | h18)) is not None}")

    # Verify exact match with P!
    P_got = np.zeros(n, dtype=np.int64)
    for i in range(18):
        P_got |= ((u[i] ^ 1).astype(np.int64) << i)
    P_got |= (u[18].astype(np.int64) << 18)
    P_got = np.where(P_got >= (1 << 18), P_got - (1 << 19), P_got)
    print(f"Exact P match check: mismatches = {int(np.sum(P_got != P))}")


if __name__ == "__main__":
    probe_fold_k()
    probe_div2()
