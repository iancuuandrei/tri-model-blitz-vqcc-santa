# SPDX-License-Identifier: Apache-2.0
"""Audit m=6 r160-style 0-T tap GF(2) rank (full BM_HEAD+BM vs short_body vs t=0-only)
and exact 18-row / 17-row DIV2 Tape(35) costs for P_19 and P_18."""
from __future__ import annotations

import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
SHORT = ARCH / "neon58_short"
O35LIN = ARCH / "o35_lin_sub58"
O35DIV2 = ARCH / "o35_div2"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, O35LIN, O35DIV2, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
from core import Tape, ONE, NW, K, row, plus
import full_domain_verify as FD
from phase1_screen import SN0
from div1_div2_lin_m6 import _compute_dm1_cout, _erase_dm1_cout


def gf2_rank(A: np.ndarray) -> int:
    # A: (N, M) uint8 -> pack rows or transpose to (M, N) and eliminate over M columns
    M = A.shape[1]
    # Pack columns into python ints or do Gaussian elim on M x M Gram? No, direct row elim on M x N_sample!
    rows = [0] * M
    # Sample first 2048 rows (way > M)
    N_s = min(A.shape[0], 2048)
    for c in range(M):
        v = 0
        col = A[:N_s, c]
        for idx in np.flatnonzero(col):
            v |= 1 << int(idx)
        rows[c] = v
    basis = {}
    for v in rows:
        while v:
            msb = v.bit_length() - 1
            if msb in basis:
                v ^= basis[msb]
            else:
                basis[msb] = v
                break
    return len(basis)


def audit_m6_taps():
    rng = np.random.default_rng(123)
    xs = np.concatenate([np.arange(1, 256, dtype=np.int64), rng.integers(256, 3133453, 1800, dtype=np.int64)])
    k, n, q, dl = FD.norm_root_full_m(xs, 6, small_n=SN0)
    v = q - 64
    d = 2 * q + 1
    k_sat = np.minimum(k, 7)
    c0 = d << 3
    eps = dl.astype(np.float64) / (c0.astype(np.float64) ** 2)
    u = np.clip(np.rint((1.0 / np.sqrt(1.0 + eps) - 1.0) * (1 << 27)).astype(np.int64), -(1 << 20) + 16, (1 << 20) - 16) & ~1

    # 1) short_body.py taps (const, v, k, input 1..13, post14..1)
    cols_body = [np.ones(len(xs), np.uint8)]
    for b in range(6): cols_body.append(((v >> b) & 1).astype(np.uint8))
    for b in range(3): cols_body.append(((k_sat >> b) & 1).astype(np.uint8))
    for b in range(1, 14): cols_body.append(((u >> b) & 1).astype(np.uint8))

    # Full r160-style BM_HEAD + BM taps (matching q36_back_end/bm_opt.py legal keys!):
    cols_full = [np.ones(len(xs), np.uint8)]
    for b in range(6): cols_full.append(((v >> b) & 1).astype(np.uint8))
    for b in range(3): cols_full.append(((k_sat >> b) & 1).astype(np.uint8))
    for b in range(1, 21): cols_full.append(((u >> b) & 1).astype(np.uint8))

    rem = (1 << 27) + u - 3 * d * (1 << 18)
    for b in range(18, 23):  # init (excluding z=23!)
        cols_full.append(((rem >> b) & 1).astype(np.uint8))
    for t in (17, 16, 15):
        s = (rem >= 0).astype(np.int64)
        for b in range(t, 22):  # orient (excluding 22, 23)
            cols_full.append((((rem >> b) & 1) ^ s).astype(np.uint8))
        rem = rem - (2 * s - 1) * (d << t)
        for b in range(t, 23 if t > 15 else 24):  # post15 can tap 23? Check: post14 in m=7 could tap 23; in m=6 post15 can tap 23!
            val = ((rem >> b) & 1) ^ (s if b < 23 else 0)
            cols_full.append(val.astype(np.uint8))
    # t = 14..1
    for t in range(14, 0, -1):
        rem = rem - np.where(rem < 0, -d, d) * (1 << t)
        for b in range(t, min(23, t + 9)):
            bit = ((rem >> b) & 1).astype(np.uint8)
            cols_body.append(bit)
            cols_full.append(bit)

    # At t = 0 (if U[0] is delayed until right before BM row t=0!):
    # Live wires at t=0: v[0..5], k[0..2], r[1..9] = rem[1..9] after t=1, r[10..22] = sign bits of t=14..1?
    # Wait: after t=1, r[1..9] holds rem_post1[1..9], and r[10..22] holds the 13 sign bits s[13..1]!
    rem2 = (1 << 27) + u - 3 * d * (1 << 18)
    s_bits = []
    for t in range(17, 0, -1):
        s_t = (rem2 < 0).astype(np.uint8)
        rem2 = rem2 - np.where(rem2 < 0, -d, d) * (1 << t)
        if t <= 14:
            s_bits.append(s_t)
    cols_t0 = [np.ones(len(xs), np.uint8)]
    for b in range(6): cols_t0.append(((v >> b) & 1).astype(np.uint8))
    for b in range(3): cols_t0.append(((k_sat >> b) & 1).astype(np.uint8))
    for b in range(1, 10): cols_t0.append(((rem2 >> b) & 1).astype(np.uint8))
    for sb in s_bits[1:]:  # 13 sign bits in r[10..22] (t=13..1)
        cols_t0.append(sb)

    A_body = np.column_stack(cols_body)
    A_full = np.column_stack(cols_full)
    A_t0 = np.column_stack(cols_t0)
    print(f"m=6 Tap GF(2) Ranks (on {len(xs)} inputs):", flush=True)
    print(f"  short_body.py (BM only)        : cols={A_body.shape[1]:3d}, rank={gf2_rank(A_body):3d}", flush=True)
    print(f"  FULL r160-style (BM_HEAD + BM) : cols={A_full.shape[1]:3d}, rank={gf2_rank(A_full):3d}", flush=True)
    print(f"  t=0 ONLY (U[0] delayed!)       : cols={A_t0.shape[1]:3d}, rank={gf2_rank(A_t0):3d}", flush=True)


def bench_div2_r18_lin():
    """Exact Tape(35) cost of 18-row DIV2 (D20 -> P19) with F2=0 (u[0] IS guard wire, retired -> 6 clean!)
    and F2=1 (dm1 / mux18) vs 19-row DIV2 (228.00 / 243.50 T)!"""
    print("\n=== EXACT TAPE(35) AUDIT OF 18-ROW & 17-ROW DIV2 (D20 -> P19 / P18) ===", flush=True)
    # 1) F2=0, rows=18 (u[0] retired via HMR + replay -> 0 u[-1] wire, 5 clean throughout, 6 clean at exit!):
    # Actually let's just price rows j=1..18 in F2=0 dm1/mux AND F2=1 dm1/mux directly on Tape(35)!
    # Notice: in div2_from_D20_m6 (mode='f2_0d'), j=1..12 cost 12 rows, j=13..18 cost 6 rows, j=19 was 0 T (c.x(u[0])).
    # Wait: if we KEEP u[0] as garbage? No, we must UNCOMPUTE u[0] when retiring it to get 6 clean wires!
    # Uncomputing u[0] takes a replay of j=11..18 on u[0] (just like DIV2_LOW)!
    # Let's check: in mode='f2_0m' (19 rows), total was 230.50 T WITHOUT retiring u[0].
    # If we drop j=19 (2.0 T) and retire u[0] (which is already updated by j=11..18), let's measure exact Tape(35) for
    # keeping u[0] vs retiring u[0] vs F2=1 dm1!
    for label, rows, F2, mode in [
        ("D20->P20 r19 F2=1 dm1 (ref)", 19, 1, "dm1"),
        ("D20->P19 r18 F2=1 dm1 (no retire u0)", 18, 1, "dm1"),
        ("D20->P19 r18 F2=0 dm1 (no retire u0)", 18, 0, "dm1"),
        ("D20->P19 r18 F2=0 mux (no retire u0)", 18, 0, "mux"),
        ("D20->P18 r17 F2=1 dm1 (no retire u0,1)", 17, 1, "dm1"),
    ]:
        c = Tape(35)
        c.reclaim(range(22, 30))  # 30 live (D:20, v:6, k:4) -> 5 free
        D = list(range(20)); v = list(range(20, 26))
        u = dict(enumerate(D)); div = [ONE] + v + [ONE]
        c.tag("DIV2")
        if F2 == 0:
            for j in range(1, 13):
                sh = 11 - j; lo = max(0, sh); s = u[20 - j]
                win = [u[i] for i in range(lo, 20 - j)]
                row(c, s, div[lo - sh:], win, None if j <= 11 else s)
            for j in range(13, rows + 1):
                sh = 11 - j; s = u[20 - j]; win = [u[i] for i in range(0, 20 - j)]; sub = div[-sh:]
                if mode == "dm1":
                    row(c, s, sub, win, div[-1 - sh])
                else:
                    a, b = div[-2 - sh], div[-1 - sh]
                    for w_i in win: c.xor(w_i, ONE, s)
                    c.xor(s, a); plus(c, [a] + sub, [b] + win, s); c.xor(s, a); c.cx(s, b)
                    for w_i in win: c.xor(w_i, ONE, s)
        else:
            for j in range(1, 14):
                sh = 11 - j; lo = max(0, sh); s = u[20 - j]
                win = [u[i] for i in range(lo, 20 - j)]
                row(c, s, div[lo - sh:], win, None if j <= 11 else (s if j == 12 else div[1]))
            u7 = u[7]
            for j in range(14, min(rows + 1, 19)):
                sj = u[20 - j]; tgt = [u[i] for i in range(0, 20 - j)]
                c_in = div[j - 13]; a_lo = div[j - 12]; src_hi = div[j - 11:] + [None]
                pos_j = len(c.ops)
                w_c = _compute_dm1_cout(c, sj, u7, c_in, a_lo)
                for z in tgt: c.xor(z, ONE, sj)
                dj = NW.fwd(c, src_hi, tgt, w_c)
                for z in tgt: c.xor(z, ONE, sj)
                _erase_dm1_cout(c, sj, u7, c_in, a_lo, w_c)
                def undo_j(sj=sj, tgt=tgt, c_in=c_in, a_lo=a_lo, src_hi=src_hi, dj=dj):
                    wr = _compute_dm1_cout(c, sj, u7, c_in, a_lo)
                    for z in tgt: c.xor(z, ONE, sj)
                    c.flip(tgt)
                    NW.game_add(c, src_hi, tgt, wr, dj, len(c.free))
                    c.flip(tgt)
                    for z in tgt: c.xor(z, ONE, sj)
                    _erase_dm1_cout(c, sj, u7, c_in, a_lo, wr)
                c.install(pos_j, undo_j)
            if rows == 19:
                s19 = u[1]
                c.cx(v[5], u[0]); c.cx(u7, s19); c.x(s19); c.x(v[5])
                c.ccx(s19, v[5], u[0]); c.x(v[5]); c.x(s19); c.cx(u7, s19)
        s = c.summary()[0]
        print(f"  {label:40s} | peak={c.peak} | fwd={s[3]:6.2f} rev={s[4]:6.2f} TOT={s[3]+s[4]:6.2f} T", flush=True)


if __name__ == "__main__":
    audit_m6_taps()
    bench_div2_r18_lin()
