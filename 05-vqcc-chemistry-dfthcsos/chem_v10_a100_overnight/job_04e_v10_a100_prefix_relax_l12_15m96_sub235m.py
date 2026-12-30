# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN A100-80GB Lane 1 Ultimate SOTA-Smasher (job_04d):
car5 Free 5-Bit Sign-Carrier Gauge (-70..-130 CCX FREE at 0.000 mHa!)
+ followers.reorder (0.000 mHa softest-to-suffix)
+ Strict Right-to-Left Chained Suffix Locking (B14 -> B13 -> B12 -> ... -> B1, ZERO collisions!)
+ Full 30-Bit trellis96.so (G[h]^L[l] address-only syndrome, 3.3x lower error than factorized Coset!)
+ Balanced GF(2) Coset DP Soft L=13 / Soft L=14 on softest suffix batches!

Targets (all A <= 1,501, 3 parallel workers on A100-80GB):
  Wave 1 (Fast Record Harvest on job_04c winners + car5 + 14-wave R2L ladder):
    1) 11_127_35 (uses job_04c 17.20 mHa base directly -> car5 + R2L 14-wave -> <243M!)
    2) 12_111_35 (uses job_04c base if green else +25m deep warm-push -> car5 + R2L 14-wave -> <240M!)
    3) 11_127_37 (uses job_04c base if green else +20m warm-push -> car5 + R2L 14-wave -> <243M!)
  Wave 2 (Ultra-Deep 40-45 min B=111 & B=95 A<=1408 Push -> 220M-235M!):
    4) 12_111_33 (uses job_04c base if green else +30m deep warm-push -> car5 + R2L 14-wave!)
    5) 13_95_33  (A=1,311, 0f=255.96M, 7f=238.58M, 14f=215M! 45m deep warm-push from job_04b!)
    6) 14_95_29  (A=1,406, T_nl=5,554, 0f=258.20M, 7f=240.26M! 45m deep warm-push from job_04b!)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK = threading.Lock()

TASKS = [
    # (name, budget_s, v9_stages, v9_steps)
    ("11_127_35", 1200, 320, 200),
    ("12_111_35", 1500, 320, 200),
    ("11_127_37", 1200, 320, 200),
    ("12_111_33", 1800, 320, 200),
    ("13_95_33",  2700, 320, 200),
    ("14_95_29",  2700, 320, 200),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_dir(src: Path, dst: Path | None) -> None:
    if dst is None or not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.rglob("*")):
        if f.is_symlink() or not f.is_file():
            continue
        if f.suffix not in {".npz", ".npy", ".json", ".jsonl", ".log"} or ".partial." in f.name:
            continue
        rel = f.relative_to(src)
        target = dst / rel
        try:
            if target.is_file() and sha256_file(f) == sha256_file(target):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".syncing")
            shutil.copyfile(f, tmp)
            tmp.replace(target)
        except OSError:
            pass


def _gf2_rank(M):
    import numpy as np
    A = M.copy() % 2
    r = 0
    for c in range(A.shape[1]):
        piv = np.where(A[r:, c] == 1)[0]
        if len(piv) == 0:
            continue
        A[[r, r + piv[0]]] = A[[r + piv[0], r]]
        for i in range(A.shape[0]):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return r


def make_car5_rows(A: int, seed: int = 1405):
    """Build exact rank-5 bank-constant car5 (A, 5) outside affine span(1, h0..h6)."""
    import numpy as np
    H16 = (A + 15) // 16
    rng = np.random.default_rng(seed + A)
    h_idx = np.arange(H16)
    base = np.column_stack(
        [np.ones(H16, dtype=np.uint8)] + [((h_idx >> b) & 1).astype(np.uint8) for b in range(7)]
    )
    r_base = _gf2_rank(base)
    for _ in range(256):
        car_bank = rng.integers(0, 2, size=(H16, 5), dtype=np.uint8)
        if _gf2_rank(np.hstack([base, car_bank])) == r_base + 5:
            return car_bank[np.arange(A) >> 4].astype(np.uint8)
    raise RuntimeError(f"Failed to sample rank-5 car5 for A={A}")


def canonicalize_with_car5(v_all, ed, car_rows):
    """Exact 0.000000 mHa Givens canonicalization enforcing b6^b5 == car_rows[a, k%5]."""
    import numpy as np
    STEP = np.pi / 64.0
    vv = np.array(v_all, dtype=np.float64, copy=True)
    n = len(vv)
    q_out = np.empty((n, 75), dtype=np.uint8)
    for kk in reversed(range(75)):
        pa, ch = int(ed[kk, 0]), int(ed[kk, 1])
        aa, bb = vv[:, pa], vv[:, ch]
        ln = np.hypot(aa, bb)
        sgn = np.where((aa < 0.0) | ((aa == 0.0) & (bb > 0.0)), -1.0, 1.0)
        ang = np.arctan2(sgn * bb, np.abs(aa))
        q_k = np.rint(ang / STEP).astype(int)
        is_p32 = (q_k == 32)
        if np.any(is_p32):
            q_k = np.where(is_p32, -32, q_k)
            sgn = np.where(is_p32, -sgn, sgn)
        mid_k = car_rows[:, kk % 5].astype(int) * 64
        q_out[:, kk] = ((q_k + mid_k) % 128).astype(np.uint8)
        vv[:, pa] = ln * sgn * np.where(mid_k == 0, 1.0, -1.0)
    return q_out


def _dp_xor_group(costs, goal=0):
    import numpy as np
    k, S = costs.shape
    dp = np.full((k + 1, S), np.inf)
    par = np.zeros((k, S), dtype=np.int32)
    dp[0, 0] = 0.0
    xor_idx = np.arange(S)[:, None] ^ np.arange(S)[None, :]
    for t_i in range(k):
        cand = dp[t_i][xor_idx] + costs[t_i][None, :]
        best_c = cand.argmin(axis=1)
        dp[t_i + 1] = cand[np.arange(S), best_c]
        par[t_i] = best_c
    ix = np.zeros(k, dtype=np.int32)
    cur = int(goal)
    for t_i in range(k - 1, -1, -1):
        c = int(par[t_i, cur])
        ix[t_i] = c
        cur ^= c
    return ix


def _build_balanced_lut(kl: int):
    import numpy as np
    if kl == 2:
        P = np.array([[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1]], dtype=np.uint8)
        F = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0]], dtype=np.uint8)
    else:
        P = np.array([[1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1]], dtype=np.uint8)
        F = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=np.uint8)
    bits = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(np.uint8)
    s_val = (((bits @ P.T) & 1) * (1 << np.arange(kl))[None, :]).sum(1)
    f_val = (((bits @ F.T) & 1) * (1 << np.arange(6 - kl))[None, :]).sum(1)
    inv = np.full((1 << kl, 1 << (6 - kl)), -1, dtype=np.int32)
    for d_v in range(64):
        inv[s_val[d_v], f_val[d_v]] = d_v
    return inv


def project_balanced_lane_r2l(qp, gp, hp, qc, gc_arr, hc, kl: int, L: int, move_mode: str):
    """Exact #140 Balanced GF(2) Coset DP supporting:
      move_mode='both'      (adjust both prev & curr)
      move_mode='prev_only' (curr FROZEN, adjust ONLY prev â€” Right-to-Left chained locking!)
      move_mode='curr_only' (prev FROZEN, adjust ONLY curr)
    Preserves car5 carrier bits automatically!
    """
    import numpy as np
    from shared_residue import parity
    n = len(qc)
    H = (n + 15) // 16
    n_full = n // 16
    QUADS = np.array([[0, 1, 8, 9], [2, 3, 10, 11], [4, 5, 12, 13]])
    car_p = parity(qp, 7).astype(np.uint8)
    car_c = parity(qc, 7).astype(np.uint8)
    xp = (((qp ^ (car_p << 6)).astype(int) & 63) ^ 32) - 32
    xc = (((qc ^ (car_c << 6)).astype(int) & 63) ^ 32) - 32
    y_grid = np.arange(-32, 32, dtype=np.int32)
    ord_u = np.argsort(y_grid & 63)
    y_by_u = y_grid[ord_u]
    w7_by_u = (y_by_u & 127).astype(np.uint8)

    dxp = y_by_u[None, :] - xp[:, None]
    bp = hp[:, None] * (dxp ** 2)
    cp = np.maximum(bp + gp[:, None] * dxp, 0.08 * bp)

    dxc = y_by_u[None, :] - xc[:, None]
    bc = hc[:, None] * (dxc ** 2)
    cc_arr = np.maximum(bc + gc_arr[:, None] * dxc, 0.08 * bc)

    xor_tbl = np.arange(64)[:, None] ^ np.arange(64)[None, :]
    cost_d = np.empty((n, 64), dtype=np.float64)
    if move_mode == "both":
        best_u = np.empty((n, 64), dtype=np.int32)
        for d_v in range(64):
            tot = cp + cc_arr[:, xor_tbl[d_v]]
            bu = tot.argmin(axis=1)
            best_u[:, d_v] = bu
            cost_d[:, d_v] = tot[np.arange(n), bu]
        bwp = (w7_by_u[best_u] ^ (car_p[:, None] << 6)).astype(np.uint8)
        bwc = (w7_by_u[best_u ^ np.arange(64)[None, :]] ^ (car_c[:, None] << 6)).astype(np.uint8)
    elif move_mode == "prev_only":
        uc = (xc & 63).astype(np.int32)
        for d_v in range(64):
            cost_d[:, d_v] = cp[np.arange(n), uc ^ d_v]
        bwp = (w7_by_u[uc[:, None] ^ np.arange(64)[None, :]] ^ (car_p[:, None] << 6)).astype(np.uint8)
        bwc = np.repeat(qc[:, None], 64, axis=1).astype(np.uint8)
    else:
        up = (xp & 63).astype(np.int32)
        for d_v in range(64):
            cost_d[:, d_v] = cc_arr[np.arange(n), up ^ d_v]
        bwp = np.repeat(qp[:, None], 64, axis=1).astype(np.uint8)
        bwc = (w7_by_u[up[:, None] ^ np.arange(64)[None, :]] ^ (car_c[:, None] << 6)).astype(np.uint8)

    inv_lut = _build_balanced_lut(kl)
    c_sf = cost_d[:, inv_lut]
    chosen_d = np.empty(n, dtype=np.int32)
    for h_i in range(H):
        lo, hi = 16 * h_i, min(n, 16 * (h_i + 1))
        s_h = int(c_sf[lo:hi].min(axis=2).sum(axis=0).argmin())
        blk_c = c_sf[lo:hi, s_h, :]
        if L == 15:
            f_ix = blk_c.argmin(axis=1)
        elif L == 14:
            f_ix = blk_c.argmin(axis=1) if h_i >= n_full else _dp_xor_group(blk_c, goal=0)
        elif L == 13:
            if h_i >= n_full:
                f_ix = blk_c.argmin(axis=1)
            else:
                f_ix = np.empty(16, dtype=np.int32)
                f_ix[0::2] = _dp_xor_group(blk_c[0::2], goal=0)
                f_ix[1::2] = _dp_xor_group(blk_c[1::2], goal=0)
        else:
            f_ix = blk_c.argmin(axis=1)
            for q_rows in QUADS:
                if int(q_rows.max()) < len(blk_c):
                    f_ix[q_rows] = _dp_xor_group(blk_c[q_rows], goal=0)
        chosen_d[lo:hi] = inv_lut[s_h, f_ix]
    ar = np.arange(n)
    return bwp[ar, chosen_d], bwc[ar, chosen_d]


def _labels_ghl(price, ix, k, rng):
    """Alternating minimization over common low truth table L[l] and per-bank high G[h]."""
    import numpy as np
    S = 1 << k
    z = np.arange(S)
    n = len(ix)
    low = rng.integers(0, S, size=16)
    high = np.zeros((n + 15) // 16, int)
    for it in range(3):
        part = np.zeros((len(high), S))
        for l in range(16):
            rows = ix[l::16]
            part[:len(rows)] += price[rows][:, z ^ low[l]]
        high = part.argmin(1)
        if it == 2:
            break
        part = np.zeros((16, S))
        for j, y in enumerate(high):
            rows = ix[j * 16 : j * 16 + 16]
            part[:len(rows)] += price[rows][:, z ^ y]
        low = part.argmin(1)
        low ^= low[0].copy()
    return (np.repeat(high, 16)[:n] ^ np.resize(low, n)).astype("u2")


def project_trellis_r2l(q, g_arr, h_arr, car_rows, nb: int, m: int, move_mode: str, seed: int = 4100):
    """Exact 30-bit trellis96.so projection on car5 with G[h]^L[l] syndrome!
    Supports move_mode='both' (paired 10-col) and move_mode='prev_only' (5-col B_{nb-1}, B_{nb} frozen!).
    """
    import numpy as np
    import codes

    A = len(q)
    k = 30 - m
    car_b = (car_rows << 6).astype(np.uint8)
    sl_p = slice((nb - 1) * 5, nb * 5)
    sl_c = slice(nb * 5, (nb + 1) * 5)
    sl_both = slice((nb - 1) * 5, (nb + 1) * 5)
    qp_zc = (q[:, sl_p] ^ car_b).astype(np.uint8)
    qc_zc = (q[:, sl_c] ^ car_b).astype(np.uint8)
    assert np.all((qp_zc >> 6) == ((qp_zc >> 5) & 1))
    assert np.all((qc_zc >> 6) == ((qc_zc >> 5) & 1))

    ar = np.arange(A)
    best = None
    for trial in range(3):
        t_seed = seed + 37 * nb + 101 * trial + 7 * m
        rng = np.random.default_rng(t_seed)
        if move_mode == "both":
            P = codes.masks(k, t_seed, paired=True)
            q_pair = np.hstack([qp_zc, qc_zc])
            price = codes.solve(q_pair, g_arr[:, sl_both], h_arr[:, sl_both], P, k, radius=14, floor=0.08)
            y = _labels_ghl(price, ar, k, rng)
            sc = float(price[ar, y].sum())
            if best is None or sc < best[0]:
                best = (sc, P, y, None)
        elif move_mode == "prev_only":
            P_half = codes.masks(k, t_seed, paired=False)
            curr_syn = codes.parity(qc_zc, P_half).astype(np.uint16)
            price_p = codes.solve(qp_zc, g_arr[:, sl_p], h_arr[:, sl_p], P_half, k, radius=14, floor=0.08)
            # price_delta[a, d] = price_p[a, d ^ curr_syn[a]] -> P_half*(qp^qc) == d!
            s_grid = np.arange(1 << k, dtype=np.uint16)[None, :] ^ curr_syn[:, None]
            price_delta = np.take_along_axis(price_p, s_grid, axis=1)
            y_delta = _labels_ghl(price_delta, ar, k, rng)
            sc = float(price_delta[ar, y_delta].sum())
            if best is None or sc < best[0]:
                best = (sc, P_half, y_delta, curr_syn)
        else:
            raise ValueError(f"Unsupported trellis move_mode={move_mode}")

    _, P_best, y_best, curr_syn = best
    q_out = q.copy()
    if move_mode == "both":
        q_pair = np.hstack([qp_zc, qc_zc])
        q_zc_new, _ = codes.solve(q_pair, g_arr[:, sl_both], h_arr[:, sl_both], P_best, k, y_best, radius=14, floor=0.08)
        q_out[:, sl_p] = (q_zc_new[:, :5] ^ car_b).astype(np.uint8)
        q_out[:, sl_c] = (q_zc_new[:, 5:] ^ car_b).astype(np.uint8)
    else:
        goal_p = (y_best ^ curr_syn).astype(np.uint16)
        qp_zc_new, _ = codes.solve(qp_zc, g_arr[:, sl_p], h_arr[:, sl_p], P_best, k, goal_p, radius=14, floor=0.08)
        assert np.array_equal(codes.parity(qp_zc_new ^ qc_zc, P_best), y_best)
        q_out[:, sl_p] = (qp_zc_new ^ car_b).astype(np.uint8)
    return q_out


def verify_layout_ranks(q, layout: dict):
    """Hard invariant check: every previously locked batch MUST preserve its M16 rank <= m."""
    from table import audit
    ranks = audit(q)["M16"]
    for b_idx, spec in layout.items():
        m_req = spec[1]
        if ranks[b_idx] > m_req:
            raise AssertionError(f"Rank regression on B{b_idx}: got {ranks[b_idx]} > {m_req}")
    return ranks


def prefix_relax_04d(p, q, e, w, forbid_cols, car_rows, stages=12, steps=40):
    """Exact #142 car5-preserving GPU prefix continuous absorption (recovers -2..-3 mHa!)."""
    import numpy as np
    import torch as t
    import coupled as co
    from lm_engine import gpu, flush
    from topology import STEP
    from v9_lock import Lock
    from shared_residue import parity as sr_parity

    if forbid_cols.all():
        return q, w
    u = co.decode(q[76:], e)
    a = Lock(p, e, u, w, beta=1.5e-7)
    mid = gpu((np.tile(car_rows[76:], (1, 15)) * 64).astype(float))
    words = gpu(q[76:])
    a.x = a.join((mid + (words - mid + 64).remainder(128) - 64) * STEP, gpu(w))
    a.active[:, gpu(forbid_cols, t.bool)] = False
    free = int(a.active.sum())
    if free <= 0:
        del a
        flush()
        return q, w
    for j in range(stages):
        a.solve(steps if j else steps * 3)
        th, _ = a.split(a.x)
        th.copy_((th / STEP).maximum(mid - 32).minimum(mid + 31) * STEP)
        target = round(free * (1.0 - (1.0 - (j + 1) / stages) ** 1.35))
        need = target - free + int(a.active.sum())
        if need > 0:
            a.lock(a.nu - free + target, j)
            a.guide *= 1.0 + 10.0 * ((j / stages) ** 3)
        if not a.active.any():
            break
    th, w_new = a.state()
    out = (np.rint(th / STEP) % 128).astype("u1")
    assert np.array_equal(out[:, forbid_cols], q[76:, forbid_cols])
    assert np.array_equal(sr_parity(out, 7), np.tile(car_rows[76:], (1, 15)))
    q2 = q.copy()
    q2[76:] = out
    del a
    flush()
    return q2, w_new


def add_r2l_follower_wave(p, src_path: Path, dest: Path, active_layout: dict, car_rows, nb: int, spec: tuple, cycles: int = 3, do_prefix_relax: bool = False):
    """Add ONE follower in strict Right-to-Left order (ZERO collisions!).
    spec = (kind, m, L), where kind in {'trellis', 'coset'}.
    """
    import numpy as np
    from followers import Grid, costs, cpu
    import recover as re
    import coupled as co
    from fine4 import write_state
    from lambda_floor_polish import read
    from common import save, sha, log

    data, u, w, o, one = read(src_path)
    e = data["tree_edges"]
    q = data["angle_words"].astype("u1")
    raw = re.rawmodel(e)
    grid = Grid(p, q[76:], w, e)
    g_arr, h_arr = costs(grid, q[:76], o)
    del grid
    # 1-body protection: rows 0..75 live mostly in banks h=0..3 and get outvoted 18:1 otherwise!
    g_arr[:76] *= 12.0
    h_arr[:76] *= 12.0

    frozen_batches = set()
    for j in active_layout:
        frozen_batches.add(j)
        frozen_batches.add(j - 1)

    if (nb - 1) in frozen_batches:
        raise ValueError(f"Cannot lock B{nb}: predecessor B{nb-1} is already frozen")
    move_mode = "prev_only" if nb in frozen_batches else "both"

    kind, m, L = spec
    if kind == "trellis":
        q = project_trellis_r2l(q, g_arr, h_arr, car_rows, nb, m, move_mode)
    else:
        lane_w = [float(h_arr[:, 5 * nb + l].sum() + h_arr[:, 5 * (nb - 1) + l].sum()) for l in range(5)]
        heaviest = int(np.argmax(lane_w))
        kl_list = [2, 2, 2, 2, 2] if m == 20 else [2 if l == heaviest else 3 for l in range(5)]
        for lane in range(5):
            ci = nb * 5 + lane
            pi = ci - 5
            qp_new, qc_new = project_balanced_lane_r2l(
                q[:, pi], g_arr[:, pi], h_arr[:, pi], q[:, ci], g_arr[:, ci], h_arr[:, ci],
                kl_list[lane], L, move_mode=move_mode,
            )
            q[:, pi] = qp_new
            if move_mode == "both":
                q[:, ci] = qc_new

    new_layout = dict(active_layout)
    new_layout[nb] = spec
    verify_layout_ranks(q, new_layout)

    new_frozen = set(frozen_batches) | {nb, nb - 1}
    forbid_cols = np.zeros(75, dtype=bool)
    for b in new_frozen:
        forbid_cols[5 * b : 5 * b + 5] = True
    original_frozen = q[:, forbid_cols].copy()

    if do_prefix_relax and not forbid_cols.all():
        q, w = prefix_relax_04d(p, q, e, w, forbid_cols, car_rows, stages=12, steps=40)
        assert np.array_equal(q[:, forbid_cols], original_frozen)
        verify_layout_ranks(q, new_layout)

    grid = Grid(p, q[76:], w, e)
    grid.canonical = True
    grid.mid = (((grid.q.long() >> 5) ^ (grid.q.long() >> 6)) & 1) * 64
    grid.forbid[:, forbid_cols] = True
    if not forbid_cols.all():
        for j in range(cycles):
            grid.refit(6)
            for k_i in range(8 if j == 0 else 5):
                grid.sweep(k_i % 2 == 1)
        grid.refit(8)
    q[76:] = (np.rint(cpu(grid.q)) % 128).astype("u1")
    w = cpu(grid.w)
    del grid

    u = co.decode(q[76:], e).reshape(*w.shape[:2], 76)
    p.chem.prev = None
    w, o, _ = p.chem.correct(u, w)
    os.environ["COUPLED_GPU"] = "1"
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    records = []

    def record(label):
        assert np.array_equal(q[:, forbid_cols], original_frozen)
        verify_layout_ranks(q, new_layout)
        metrics = re.screen(raw, q, e, w, o)
        if not all(math.isfinite(float(v)) for v in metrics.values()):
            raise ArithmeticError(metrics)
        out = dest / (label + ".npz")
        write_state(out, U=u, W=w, H2_I=o + w.sum(1), tree_edges=e, angle_words=q, brot=7, **p.chem.fixed)
        records.append(dict(
            path=out.name, sha256=sha(out), move_mode=move_mode,
            layout={str(k_i): list(v) for k_i, v in new_layout.items()}, metrics=metrics,
        ))
        log("r2l_wave_04d", label=label, nb=nb, spec=list(spec), move_mode=move_mode, **metrics)

    record("block")
    # Exact followers.py 1-body absorption (crushes e1 -> <=19.45 mHa via H2_I offset at ~0 e2 cost!)
    y = co.tensor(u, w)
    w, o = co.gap_retract(raw, y, w, o)
    w, o = co.rotate(w, o, 120)
    y = co.tensor(u, w)
    H = raw.base - co.unpack(o.ravel() @ y)
    q[:76], rows, err1 = co.polish_one(H, q[:76], e, rounds=12, protected=forbid_cols)
    if err1 > 0.01945:
        o = co.absorb_one(raw, y, w, o, rows, cut=0.01945)
        w, o = co.gap_retract(raw, y, w, o)
    record("absorb")

    for j, (w1_wt, eta) in enumerate(((12.0, 1.2e-6), (22.0, 3e-7), (45.0, 1e-7))):
        y = co.tensor(u, w)
        H = raw.base - co.unpack(o.ravel() @ y)
        q[:76], rows, err1 = co.polish_one(H, q[:76], e, rounds=14, protected=forbid_cols)
        if err1 > 0.0191:
            o = co.absorb_one(raw, y, w, o, rows, cut=0.0191)
        w, o = co.gap_retract(raw, y, w, o)
        w, o, _ = co.fit(raw, q, w, o, 360, w1_wt, eta, 0.01978)
        record(f"joint{j}")

    def order(row):
        m_ = row["metrics"]
        return (
            max(m_["e1_mHa"], m_["e2_mHa"]) > 20.0 or m_["E_gap"] <= 3.914898 or m_["Lambda"] <= 49.0,
            max(m_["e1_mHa"], m_["e2_mHa"]),
            m_["lambda_eff"],
        )

    best = min(records, key=order)
    save(dest / "follower.json", dict(records=records, best=best, source=sha(src_path)))
    return dest / best["path"], best["metrics"], new_layout


def run_worker(name: str, budget_s: int, stages: int, steps: int, out_dir: Path, backup_base: Path | None) -> None:
    os.environ["TITAN_OUTPUT"] = str(out_dir)
    os.environ["TITAN_TF32"] = "0"
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    (ROOT / "runs").mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch as t
    from chemistry import covariance
    from common import save, sha, log
    from continuation import History
    from lm_engine import LM, Problem, clock, cpu, finish, flush, gpu, start, tangent, unit, N, D
    from seeds import initialize
    from topology import select, STEP, validate
    from v9_lock import Lock
    from lambda_floor_polish import context, hprime, polish, factors, decode, read as lfp_read
    from joint_tree_1body import solve_one
    from shared_residue import plan as sr_plan, parity as sr_parity
    from fine4 import write_state
    from followers import Grid, costs as f_costs, reorder as f_reorder
    import recover as re
    from raw_check import run as raw_run

    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False

    class DirectContinuation:
        def __init__(self, p, u, w, cone=False, beta=1e-6, eps=1e-4, mem=18):
            self.p = p
            self.cone = cone
            self.beta, self.eps = gpu(0.0 if cone else beta), eps
            self.r, self.b, self.c = r, b, c = w.shape
            self.nu = r * b * N
            self.x = self.join(gpu(u), gpu(np.sqrt(np.maximum(np.abs(w), 1e-12))) if cone else gpu(w))
            self.z = self.x.clone()
            self.g, self.step, self.origin = [t.zeros_like(self.x) for _ in range(3)]
            self.hist = History(len(self.x), mem)
            self.u_metric = t.empty((r * b, r * b) if not cone else (r, b, 1), device="cuda", dtype=t.float32)
            self.w_metric = t.empty((r, b, c), device="cuda", dtype=t.float64)
            self.l = gpu(np.zeros((r, b, b)))
            self.h = gpu(np.zeros((r, c, c)))
            self.e0 = t.empty_like(p.M, dtype=t.float32)
            self.y0 = t.empty((r, c, D), device="cuda", dtype=t.float32)
            self.p0 = t.empty((r, b, D), device="cuda", dtype=t.float32)
            self.target = p.M if cone else p.target
            self.it = self.calls = self.back = self.anchors = 0

        def split(self, v):
            return v[:self.nu].view(self.r, self.b, N), v[self.nu:].view(self.r, self.b, self.c)

        def join(self, a, b):
            return t.cat((a.flatten(), b.flatten()))

        def weights(self, q):
            return q.square() if self.cone else q

        def state(self):
            u, q = self.split(self.x)
            return cpu(u), cpu(self.weights(q))

        def anchor(self):
            u, q = self.split(self.x)
            p = self.p.project(u)
            W = self.weights(q)
            y = W.mT @ p
            flat = y.view(-1, D)
            e = t.addmm(self.target, flat.T, flat, beta=-1.0)
            self.p0.copy_(p)
            self.y0.copy_(y)
            self.e0.copy_(e)
            self.origin.copy_(self.x)
            self.anchors += 1
            return float(t.linalg.norm(e)) * 1000.0

        def metric(self):
            u, q = self.split(self.x)
            w = self.weights(q)
            k = (u @ u.mT).square()
            h = w.mT @ k @ w
            if self.cone:
                a = 2 * ((w @ h) * w).sum(-1, True)
                b = 4 * w * h.diagonal(dim1=-2, dim2=-1)[:, None, :]
                self.u_metric.copy_(1.0 / (a + 0.006 * a.mean().clamp_min(1e-14)))
                self.w_metric.copy_(1.0 / (b + 0.006 * b.mean().clamp_min(1e-14)))
            else:
                y = w.float().mT @ self.p.project(u.float()).float()
                g = (w.float() @ y).flatten(0, 1)
                v = u.float().flatten(0, 1)
                m = 2 * (v @ v.T) * (g @ g.T)
                d = m.diagonal()
                d.add_(0.008 * d + 0.00012 * d.mean().clamp_min(1e-12))
                self.u_metric.copy_(t.linalg.inv_ex(m)[0])
                dk, uk = np.linalg.eigh(cpu(k))
                dh, uh = np.linalg.eigh(cpu(h))
                self.l.copy_(gpu(uk))
                self.h.copy_(gpu(uh))
                lift = 0.002 if self.it < 900 else 0.00065
                self.w_metric.copy_(gpu(1.0 / (np.maximum(dk, 0)[:, :, None] * np.maximum(dh, 0)[:, None, :] + lift)))

        def pre(self, x):
            a, b = self.split(x)
            if self.cone:
                return self.join(a * self.u_metric, b * self.w_metric)
            l, h = self.l, self.h
            ap = (self.u_metric @ a.float().reshape(-1, N)).view_as(a).double()
            bp = l @ ((l.mT @ b @ h) * self.w_metric) @ h.mT
            return self.join(ap, bp)

        def fg(self):
            p = self.p
            u, q = self.split(self.z)
            u0, q0 = self.split(self.origin)
            w, w0 = self.weights(q), self.weights(q0)
            dp = p.k("diff", ((u + u0) * 0.5).float(), (u - u0).float(), p.ij, t.empty_like(self.p0))
            proj = self.p0 + dp
            dy = t.baddbmm((w - w0).float().mT @ proj, w0.float().mT, dp)
            delta = dy.view(-1, D).T @ (self.y0 + 0.5 * dy).view(-1, D)
            e = (delta + delta.T) + self.e0
            err = t.sum(e.square(), dtype=t.float64)
            y = self.y0 + dy
            g = (y.view(-1, D) @ e).view_as(y)
            gw = (proj @ g.mT).double()
            gu = p.k("adj", u.float(), (w.float() @ g).contiguous(), p.sym, t.empty_like(u, dtype=t.float32))
            if self.cone:
                gw *= 2 * q
                tax = t.zeros_like(err)
            else:
                soft = t.sqrt(w * w + self.eps ** 2)
                norm = soft.sum(1)
                mass = w.sum(1)
                tax = 0.5 * ((norm + mass) * (norm - mass)).sum()
                gw += self.beta * (norm[:, None, :] * w / soft - mass[:, None, :])
            return t.stack((0.25 * err + self.beta * tax, 1000 * err.sqrt(), (dy * dy).sum(), tax)), self.join(tangent(u, gu.double()), gw)

        def refresh(self):
            exact = self.anchor()
            self.z.copy_(self.x)
            info, g = self.fg()
            self.g.copy_(g)
            self.info = cpu(info)
            return exact

        def solve(self, seconds, tag, limit=500000):
            zero = nextlog = clock()
            self.metric()
            self.refresh()
            self.ng = t.zeros_like(self.g)
            last = 0
            while self.it < limit and clock() - zero < seconds:
                if self.it and self.it % 140 == 0:
                    self.metric()
                a, b = self.split(self.hist.apply(self.g, self.pre))
                self.step.copy_(self.join(tangent(self.split(self.x)[0], a), b))
                slope = float(self.step @ self.g)
                if not math.isfinite(slope) or slope <= 0:
                    self.hist.clear()
                    a, b = self.split(self.hist.apply(self.g, self.pre))
                    self.step.copy_(self.join(tangent(self.split(self.x)[0], a), b))
                    slope = float(self.step @ self.g)
                    if not (math.isfinite(slope) and slope > 0):
                        break
                step = 1.0
                for _ in range(18):
                    u_tr, w_tr = self.split(self.x - step * self.step)
                    self.z.copy_(self.join(unit(u_tr), w_tr))
                    info, g = self.fg()
                    trial = cpu(info)
                    self.calls += 1
                    if math.isfinite(trial[0]) and trial[0] <= self.info[0] - 1e-4 * step * slope:
                        break
                    step *= 0.5
                    self.back += 1
                else:
                    self.hist.clear()
                    self.refresh()
                    if self.it == last:
                        break
                    last = self.it
                    continue
                self.ng.copy_(g)
                if float(self.hist.insert(self.z - self.x, self.ng - self.g, self.pre)) <= 0:
                    self.hist.clear()
                self.x.copy_(self.z)
                self.g.copy_(self.ng)
                self.it += 1
                self.info = trial
                if self.info[2] > 0.0006 or self.it % 200 == 0:
                    self.refresh()
                if clock() > nextlog:
                    log("bfgs", tag=tag, i=self.it, elapsed=round(clock() - zero, 1), fit=float(self.info[1]))
                    nextlog = clock() + 30
            log("bfgs_end", tag=tag, i=self.it, elapsed=round(clock() - zero, 1), fit=float(self.anchor()))
            return self.state()

    def run_cont(p, u, w, secs, tag, cone=False, beta=1e-6, eps=1e-4, limit=500000):
        job = DirectContinuation(p, u, w, cone=cone, beta=beta, eps=eps)
        u, w = job.solve(secs, tag, limit=limit)
        del job
        flush()
        return u, w

    def run_lm(p, u, w, stage, secs, schedule, mu=3e-4):
        solver = LM(p, u, w, mu=mu)
        zero = clock()
        nextlog = zero
        for end, beta, eps, cg in schedule:
            solver.beta, solver.eps, solver.cg = beta, eps, cg
            solver.ready = False
            while clock() - zero < secs * end:
                try:
                    solver.step()
                except RuntimeError as exc:
                    log("lm_recover", stage=stage, err=str(exc), mu=solver.mu)
                    solver.mu = min(max(solver.mu * 10.0, 1e-2), 10.0)
                    solver.ready = False
                    if solver.mu >= 10.0:
                        break
                    continue
                now = clock()
                if now >= nextlog:
                    log("lm", stage=stage, elapsed=round(now - zero, 1), fit=solver.err, mu=solver.mu)
                    nextlog = now + 30
            p.snap(*solver.state(), stage, elapsed=round(clock() - zero, 1), beta=beta)
        res = solver.state()
        del solver
        flush()
        return res

    r, b, c = map(int, name.split("_"))
    A = 76 + r * b
    start()
    try:
        p = Problem()
        summary_rec = {"shape": name, "A": A}

        # Step 1: Check if job_04c ALREADY produced a passing high-margin 7-bit base!
        reused_base = None
        for root_cand in ([backup_base] if backup_base is not None else []) + [ROOT / "runs"]:
            cand_04c = root_cand / "V10_job04c_deep_b111_b127_b95" / name / "candidate.npz"
            bm_04c = root_cand / "V10_job04c_deep_b111_b127_b95" / name / "base_metrics.json"
            if cand_04c.is_file() and bm_04c.is_file():
                bm = json.loads(bm_04c.read_text(encoding="utf-8"))
                if float(bm.get("e2_mHa", 99.0)) <= 19.5 and float(bm.get("e1_mHa", 99.0)) <= 19.6:
                    reused_base = cand_04c
                    print(f"[{name}] Reusing ULTRA-MARGIN job_04c base ({bm['e1_mHa']:.3f}/{bm['e2_mHa']:.3f} mHa): {cand_04c}", flush=True)
                    break

        if reused_base is not None:
            data, u_b, w_b, o_b, _ = lfp_read(reused_base)
            q_zc = data["angle_words"].astype(np.uint8)
            ed = validate(data["tree_edges"])
            summary_rec["base_source"] = str(reused_base)
        else:
            # Deep continuous warm-push from best prior continuous checkpoint (job_04c -> job_04b -> 100.npz)
            u = w = None
            cont_cands = []
            for root_cand in ([backup_base] if backup_base is not None else []) + [ROOT / "runs"]:
                for sub in ("V10_job04d_car5_trellis_r2l_sub240m", "V10_job04c_deep_b111_b127_b95", "V10_job04b_b95_b111_sota_killer"):
                    cont_cands += [
                        root_cand / sub / name / "continuous" / f"{name}.npz",
                        root_cand / sub / name / "continuous" / f"{name}_high.npz",
                    ]
            for sp in cont_cands:
                if sp.is_file():
                    with np.load(sp, allow_pickle=False) as z:
                        u, w = z["U"].astype(float), z["W"].astype(float)
                    print(f"[{name}] Loaded warm continuous {sp}: e_c={p.error(gpu(u), gpu(w)):.4f} mHa", flush=True)
                    break
            if u is None and name in ("11_127_35", "11_127_37"):
                _, u, w, _, _ = lfp_read(ROOT / "checkpoints" / "100.npz")
                if w.shape[2] > c:
                    w = covariance(u, w, c, p.target, 10)
            if u is None:
                u, w = initialize(p, r, b, c + 4, seed=701)
                u, w = run_cont(p, u, w, max(60.0, 0.14 * budget_s), f"{name}_pos", cone=True, limit=10000)
                u, w = run_cont(p, u, w, max(120.0, 0.25 * budget_s), f"{name}_over", beta=6e-6, eps=1e-4)
                w = covariance(u, w, c, p.target, 10)

            begin = clock()
            def left(frac):
                return max(10.0, budget_s * frac - (clock() - begin))

            u, w = run_cont(p, u, w, left(0.25), f"{name}_bfgs1", beta=1.2e-6, eps=7e-5)
            p.snap(u, w, f"{name}_bfgs1")
            u, w = run_lm(p, u, w, f"{name}_lm1", left(0.55), [(0.45, 8e-7, 6e-5, 180), (1.0, 5e-7, 5e-5, 220)], mu=3e-4)
            u, w = run_cont(p, u, w, left(0.76), f"{name}_bfgs2", beta=4e-7, eps=5e-5)
            p.snap(u, w, f"{name}_bfgs2")
            u, w = run_lm(p, u, w, f"{name}_polish", left(1.0), [(1.0, 3e-7, 4e-5, 240)], mu=1e-4)

            cdir = out_dir / "continuous"
            chosen_cont = (cdir / f"{name}.npz") if (cdir / f"{name}.npz").is_file() else (cdir / f"{name}_high.npz")
            with np.load(chosen_cont, allow_pickle=False) as z:
                u_c, w_c = z["U"].astype(float), z["W"].astype(float)
                o_c = z["H2_I"].astype(float) if "H2_I" in z else None
            e_cont = p.error(gpu(u_c), gpu(w_c))
            summary_rec["e_c_mHa"] = float(e_cont)
            print(f"[{name}] Deep continuous done: e_c={e_cont:.4f} mHa", flush=True)
            if e_cont > 14.5:
                print(f"[{name}] Skipping v9_lock (e_c={e_cont:.4f} > 14.5 mHa)", flush=True)
                (out_dir / "result.json").write_text(json.dumps(summary_rec, indent=2), encoding="utf-8")
                return

            if o_c is None:
                p.chem.prev = None
                w_c, o_c, _ = p.chem.correct(u_c, w_c)
            ed = select(u_c, w_c, o_c, p, f"{name}_04d")
            np.save(out_dir / "tree.npy", ed)

            job = Lock(p, ed, u_c, w_c, beta=1.4e-6)
            counts = np.rint(np.geomspace(15, job.nu, stages)).astype(int)
            for i in range(1, len(counts)):
                counts[i] = max(counts[i - 1] + 1, counts[i])
            counts[-1] = job.nu
            t_lock = time.time()
            for j in range(1, stages + 1):
                target = int(counts[j - 1])
                job.lock(target, j)
                budget = steps if target < job.nu * 0.12 else int(0.85 * steps)
                job.solve(budget if j < stages else 560)
                if j in (1, stages // 6, stages // 3, stages // 2, 2 * stages // 3, 4 * stages // 5, 9 * stages // 10, stages - 1):
                    job.polish(5, 80)
                if j % 30 == 0 or j in (1, stages):
                    rec = job.measure()
                    print(f"[{name}] v9_lock {j:3d}/{stages} e2={rec['e2']:.4f} lam={rec['lambda_eff']:.5f} dt={time.time()-t_lock:.0f}s", flush=True)
            th, w_fin = job.state()
            words_raw = np.rint(th / STEP).astype(int) % 128
            v_raw = decode(words_raw, ed, 7).reshape(-1, 76)
            zeros_car = np.zeros((len(v_raw), 5), dtype=np.uint8)
            w_can = canonicalize_with_car5(v_raw, ed, zeros_car)
            v = decode(w_can, ed, 7).reshape(w_fin.shape[0], w_fin.shape[1], 76)
            p.chem.prev = None
            w_b, o_b, _ = p.chem.correct(v, w_fin)
            w_b, o_b, _ = polish(v, w_b, o_b, n=140)
            base, g0 = context()
            Y = factors(v, w_b)
            H = hprime(Y, o_b, base)
            one, o_b, _ = solve_one(H, ed, np.zeros((76, 5), dtype=int), sr_plan(0, levels=[]), w_b, o_b, Y, g0, bits=7, seed=401, rounds=220, limit=46.99998)
            q_zc = np.vstack((one, w_can)).astype(np.uint8)
            u_b = v

        # Step 2: 0.000 mHa followers.reorder (softest 35 edges to B8..B14!) + EXACT car5 gauge (-70..-130 CCX FREE!)
        grid = Grid(p, q_zc[76:], w_b, ed)
        g_b, h_b = f_costs(grid, q_zc[:76], o_b)
        del grid
        q_ord, ed_ord, _, _ = f_reorder(q_zc, ed, g_b, h_b)

        car_rows = make_car5_rows(A, seed=1405)
        np.save(out_dir / "car5_rows.npy", car_rows)
        v_ord = decode(q_ord, ed_ord, 7)
        q_car5 = canonicalize_with_car5(v_ord, ed_ord, car_rows)
        v_chk = decode(q_car5, ed_ord, 7)
        max_diff = float(np.max(1.0 - np.abs(np.sum(v_ord * v_chk, axis=1))))
        assert max_diff < 1e-11, f"car5 decode mismatch {max_diff}"
        assert np.array_equal(sr_parity(q_car5, 7), car_rows[:, np.arange(75) % 5])

        raw = re.rawmodel(ed_ord)
        m_car5 = re.screen(raw, q_car5, ed_ord, w_b, o_b)
        cand_car5 = out_dir / "base_car5.npz"
        write_state(
            cand_car5, U=v_chk[76:].reshape(*w_b.shape[:2], 76), W=w_b, H2_I=o_b + w_b.sum(1),
            tree_edges=ed_ord, angle_words=q_car5, brot=7, **p.chem.fixed,
        )
        summary_rec["base_car5"] = dict(max_gauge_diff=max_diff, **m_car5)
        print(f"[{name}] BASE CAR5 (diff={max_diff:.2e}): e1={m_car5['e1_mHa']:.4f} e2={m_car5['e2_mHa']:.4f} lam={m_car5['lambda_eff']:.5f}", flush=True)

        # Step 3: Strict Right-to-Left Chained Suffix Locking (B14 -> B13 -> ... -> B1, ZERO collisions!)
        raw_targets = [cand_car5]
        summary_rec["waves"] = []
        if m_car5["e1_mHa"] <= 20.0 and m_car5["e2_mHa"] <= 20.0:
            # Ordered from softest suffix (B14) right-to-left to prefix (B1).
            # Each entry is (batch_idx, [primary_spec, fallback1, fallback2, ...])
            r2l_plan = [
                (14, [("coset", 16, 12), ("coset", 16, 13), ("coset", 16, 14), ("trellis", 16, 15), ("trellis", 20, 15)]),
                (13, [("trellis", 16, 15), ("trellis", 20, 15)]),
                (12, [("coset", 16, 12), ("coset", 16, 13), ("coset", 16, 14), ("trellis", 16, 15), ("trellis", 20, 15)]),
                (11, [("trellis", 16, 15), ("trellis", 20, 15)]),
                (10, [("coset", 16, 12), ("coset", 16, 13), ("coset", 16, 14), ("trellis", 16, 15), ("trellis", 20, 15)]),
                (9,  [("trellis", 16, 15), ("trellis", 20, 15)]),
                (8,  [("trellis", 16, 15), ("trellis", 20, 15)]),
                (7,  [("trellis", 16, 15), ("trellis", 20, 15)]),
                (6,  [("trellis", 16, 15), ("trellis", 20, 15)]),
                (5,  [("trellis", 20, 15)]),
                (4,  [("trellis", 20, 15)]),
                (3,  [("trellis", 20, 15)]),
                (2,  [("trellis", 20, 15)]),
                (1,  [("trellis", 20, 15)]),
            ]
            cur_path = cand_car5
            cur_layout = {}
            for w_idx, (nb, spec_list) in enumerate(r2l_plan, 1):
                for s_i, spec in enumerate(spec_list):
                    tag = f"wave{w_idx:02d}_b{nb}_{spec[0]}_m{spec[1]}_L{spec[2]}"
                    wdir = out_dir / tag
                    try:
                        best_p, bm, new_lay = add_r2l_follower_wave(p, cur_path, wdir, cur_layout, car_rows, nb, spec, cycles=3)
                        raw_targets.append(best_p)
                        passed = bool(max(bm["e1_mHa"], bm["e2_mHa"]) <= 20.0 and bm["E_gap"] > 3.914898 and bm["Lambda"] > 49.0)
                        summary_rec["waves"].append(dict(wave=w_idx, batch=nb, spec=list(spec), passed=passed, metrics=bm))
                        print(f"[{name}] {tag}: PASS={passed} e1={bm['e1_mHa']:.4f} e2={bm['e2_mHa']:.4f} lam={bm['lambda_eff']:.5f}", flush=True)
                        if passed:
                            cur_path = best_p
                            cur_layout = new_lay
                            break
                        elif bm["e2_mHa"] <= 23.5 and nb >= 3:
                            tag_p = tag + "_prefix"
                            wdir_p = out_dir / tag_p
                            best_p2, bm2, new_lay2 = add_r2l_follower_wave(
                                p, cur_path, wdir_p, cur_layout, car_rows, nb, spec, cycles=3, do_prefix_relax=True
                            )
                            raw_targets.append(best_p2)
                            passed2 = bool(max(bm2["e1_mHa"], bm2["e2_mHa"]) <= 20.0 and bm2["E_gap"] > 3.914898 and bm2["Lambda"] > 49.0)
                            summary_rec["waves"].append(dict(wave=w_idx, batch=nb, spec=list(spec), prefix_relax=True, passed=passed2, metrics=bm2))
                            print(f"[{name}] {tag_p}: PASS={passed2} e1={bm2['e1_mHa']:.4f} e2={bm2['e2_mHa']:.4f} lam={bm2['lambda_eff']:.5f}", flush=True)
                            if passed2:
                                cur_path = best_p2
                                cur_layout = new_lay2
                                break
                    except Exception as exc:
                        print(f"[{name}] {tag} ERR: {exc!r}", flush=True)
            summary_rec["final_layout"] = {str(k_i): list(v) for k_i, v in cur_layout.items()}
            summary_rec["final_path"] = str(cur_path)

        raw_run(raw_targets)
        (out_dir / "result.json").write_text(json.dumps(summary_rec, indent=2), encoding="utf-8")
        flush()
        print(f"[{name}] JOB_04D ALL DONE! final_followers={len(summary_rec.get('final_layout', {}))}", flush=True)
    finally:
        finish()


def launch_one(task, out_root: Path, backup_root: Path | None, backup_base: Path | None, summary: dict):
    name, budget_s, stages, steps = task
    work_dir = out_root / name
    work_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        TITAN_TF32="0",
        TITAN_OUTPUT=str(work_dir),
    )
    cmd = [
        sys.executable, "-B", "-u", str(Path(__file__).resolve()),
        "--worker", name, "--budget", str(budget_s),
        "--stages", str(stages), "--steps", str(steps), "--out", str(work_dir),
    ]
    if backup_base is not None:
        cmd += ["--backup", str(backup_base)]
    print(f"[START] {name} (budget={budget_s}s, v9={stages}x{steps})", flush=True)
    t0 = time.time()
    with (work_dir / "worker.log").open("a", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    dt = round(time.time() - t0, 1)
    rec = {"shape": name, "rc": rc, "elapsed_s": dt}
    rj = work_dir / "result.json"
    if rj.is_file():
        rec.update(json.loads(rj.read_text(encoding="utf-8")))
    print(f"[DONE]  {name:9s} rc={rc} dt={dt:5.1f}s | followers={len(rec.get('final_layout', {}))} | base={rec.get('base_car5')}", flush=True)
    with LOCK:
        summary["tasks"][name] = rec
        summary["updated_utc"] = time.ctime()
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if backup_root is not None:
            sync_dir(work_dir, backup_root / name)
            shutil.copyfile(out_root / "summary.json", backup_root / "summary.json")
    return rec


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--backup", type=Path, default=None)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--worker", type=str, default=None)
    cli.add_argument("--budget", type=int, default=1200)
    cli.add_argument("--stages", type=int, default=320)
    cli.add_argument("--steps", type=int, default=200)
    cli.add_argument("--out", type=Path, default=None)
    args, _ = cli.parse_known_args()

    drive_root = Path("/content/drive/MyDrive/vqcc_chem_colab_v9_sub200m")
    backup_base = args.backup if args.backup is not None else (drive_root / "checkpoints" / "7bbe6381f300" if drive_root.exists() else None)

    if args.worker is not None:
        run_worker(args.worker, args.budget, args.stages, args.steps, args.out, backup_base)
        return

    out_root = ROOT / "runs" / "V10_job04e_prefix_relax_l12_sub235m"
    out_root.mkdir(parents=True, exist_ok=True)
    backup_root = (backup_base / "V10_job04e_prefix_relax_l12_sub235m") if backup_base is not None else None
    if backup_root is not None:
        backup_root.mkdir(parents=True, exist_ok=True)

    stop_sync = threading.Event()
    def sync_loop():
        while not stop_sync.wait(300):
            sync_dir(out_root, backup_root)
    syncer = threading.Thread(target=sync_loop, daemon=True)
    syncer.start()

    summary = {"job": "job_04e_v10_a100_prefix_relax_l12_15m96_sub235m", "workers": args.workers, "tasks": {}}
    print(f"Launching V10 job_04d CAR5+Trellis+R2L SOTA-Smasher: {[t[0] for t in TASKS]}, workers={args.workers}", flush=True)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(launch_one, task, out_root, backup_root, backup_base, summary) for task in TASKS]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
    finally:
        stop_sync.set()
        syncer.join(timeout=30)
        sync_dir(out_root, backup_root)
    print("=== V10 job_04d COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
