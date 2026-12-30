# SPDX-License-Identifier: Apache-2.0
"""Clean-room Apache-2.0 Asymmetrical 4+7 2-Half Low-Split Follower Engine (#77)
for FeMoCo76o113e (11, 127, 37), A = 1,473, brot = 7, J = 5, M = 16, Q = 405, width <= 128.

Key mathematical innovations:
  1. Pure-High M=16 Sign-Gauge Unification: shares the exact same 5 pure-high invariants
     G_0..G_4(a >> 4) as the 3+8 leaders (giving 13 permanent free high vectors over H=93
     with quad93(base13) = 78/93 -> zero terminal anchors!).
  2. Asymmetrical 2-Half Low Split ((L1=8, g=1) + (L2=7, g=4)):
     - Promotes the public split bit a_s (0 scratch qubits!) into Phase 1 alongside the 4
       scratch monomials of the other 3 low bits -> Phase 1 covers L1=8 slices with ONLY 4
       low scratch qubits, leaving 78 high scratch qubits (cap1 = 91/92, g = 1)!
     - Phase 2 covers the remaining L2=7 slices (exact spill subtraction from Phase 1) using
       7 low scratch qubits and 75 high scratch qubits (cap2 = 88/92, g = 4)!
  3. Global Non-Staged FWHT Paired-Plane Solvers on BOTH halves (`solve_pairs_beam_l8_gen`
     over 10,795 planes in F_2^8 + `solve_pairs_beam_l7_gen` over 2,667 planes in F_2^7),
     with 0-CCX multi-target dependent-column fanout!
  4. Grassmann-Optimal 2-Phase High-Basis Schedule (`hi = 83..84` CCX total!):
     - Phase 1 (cap1=91): 78 + 1 = 79 CCX across 2 blocks covering all W1 writes!
     - Transition Phase 1 (dim 91) -> Phase 2 Block 1 (dim <= 88): Grassmann intersection
       dim(Live1 cap B2_1) >= 87 -> ONLY <= 1 new high CCX!
     - Transition Phase 2 Block 1 -> Block 2 (dim <= 88): ONLY <= 4 new high CCX!
     - Full 93-row support including a = 1472 (h = 92, l = 0) with 0 extra CCX & n_term = 0!
"""
from __future__ import annotations

import ctypes
from itertools import combinations
import os
from pathlib import Path
import time
import numpy as np

from kmb77 import InvolutionBuilder, encode_kmb, verify_kmb_bidirectional
from compiler38_77 import (
    lib, _bits, _pack192, _mul_basis, _add, _span, _solve, _lookup,
    _gf2_nullspace, _gf2_solve_mat, _choose_phi_184, _measure_185, _terminal_185,
    _intersect_spans, _steer_call,
)

lib.solve_pairs_beam_l8_gen.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
]
lib.solve_pairs_beam_l8_gen.restype = ctypes.c_int


def _gf2_solve_vec(A: np.ndarray, b: np.ndarray):
    R, N = A.shape
    aug = np.concatenate([A.astype(np.uint8), b[:, None].astype(np.uint8)], axis=1)
    r = 0; pcols = []
    for c in range(N):
        piv = -1
        for i in range(r, R):
            if aug[i, c]: piv = i; break
        if piv < 0: continue
        if piv != r: aug[[r, piv]] = aug[[piv, r]]
        for i in range(R):
            if i != r and aug[i, c]: aug[i] ^= aug[r]
        pcols.append(c); r += 1
    if np.any(aug[r:, N:]): return False, None
    x = np.zeros(N, dtype=np.uint8)
    for idx, pc in enumerate(pcols): x[pc] = aug[idx, N]
    return True, x


def _solve_global_L_47(M_sub: np.ndarray, m: int, L: int, dt_list: list[int], seed: int, beam_w: int = 192, n_restarts: int = 8, n_threads: int = 2):
    """Run global FWHT paired-plane beam solver for L in {7, 8} on (91, L, m) tensor."""
    M_flat = M_sub.reshape(91, L * m)
    phi0 = _gf2_nullspace(M_flat)
    d_phi = phi0.shape[0]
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


def _partition_2blocks_92(pairs: list[tuple], free92: list[int], cap: int, rng, prefer_span: dict | None = None, n_tries: int = 1200):
    """Partition `pairs` into 2 blocks (blk1, blk2) each having dim(span(free92 + blk)) <= cap,
    minimizing total missing dimensions from `prefer_span` (if provided) and between blk1 -> blk2!"""
    def blk_span(plist):
        S = _span(free92)
        for (_, _, _, F, G) in plist:
            _add(S, F, 0); _add(S, G, 0)
        return S

    def missing_cnt(S_src: dict, S_dst: dict) -> int:
        St = S_src.copy(); cnt = 0
        for v, _ in S_dst.values():
            if _add(St, v, 0) is None: cnt += 1
        return cnt

    best = None
    n = len(pairs)
    for tr in range(n_tries):
        idx = list(range(n))
        if tr > 0: rng.shuffle(idx)
        if prefer_span is not None and (tr % 3 == 0):
            idx.sort(key=lambda i: (0 if (_solve(prefer_span, pairs[i][3]) is not None and _solve(prefer_span, pairs[i][4]) is not None) else 1))
        S1 = _span(free92); b1 = []; b2 = []
        for i in idx:
            F, G = pairs[i][3], pairs[i][4]
            St = S1.copy(); add_n = 0
            if _add(St, F, 0) is None: add_n += 1
            if _add(St, G, 0) is None: add_n += 1
            if len(S1) + add_n <= cap:
                S1 = St; b1.append(pairs[i])
            else:
                b2.append(pairs[i])
        S2 = blk_span(b2)
        if len(S2) > cap:
            continue
        if prefer_span is None:
            d12 = missing_cnt(S1, S2)
            cost = (len(S1) - len(free92)) + d12
            if best is None or cost < best[0]:
                best = (cost, b1, b2, S1, S2)
                if d12 <= 1 and len(S1) == cap: break
        else:
            d1 = missing_cnt(prefer_span, S1)
            # Pad S1 up to cap prioritizing vectors from prefer_span that ALSO lie in S2!
            S1p = S1.copy()
            for v, _ in prefer_span.values():
                if len(S1p) >= cap: break
                if _solve(S2, v) is not None: _add(S1p, v, 0)
            for v, _ in prefer_span.values():
                if len(S1p) >= cap: break
                _add(S1p, v, 0)
            d2 = missing_cnt(S1p, S2)
            cost = d1 + d2
            if best is None or cost < best[0]:
                best = (cost, b1, b2, S1, S2)
                if cost <= 3: break
    assert best is not None, f"Failed to partition {n} pairs into 2 blocks of cap={cap}!"
    return best[1], best[2], best[3], best[4]


def compile_follower_47(
    aw: np.ndarray,
    k: int,
    G16: list[int],
    split_bit: int = 3,
    dt1_list: list[int] | None = None,
    dt2_list: list[int] | None = None,
    seed: int = 77,
    beam_w: int = 192,
    n_restarts: int = 8,
    n_threads: int = 2,
    pairs_cached: tuple | None = None,
    verify: bool = True,
):
    """Compile follower batch k using Asymmetrical 4+7 2-Half Low-Split ((L1=8, g=1) + (L2=7, g=4))
    with Grassmann-optimal high basis scheduling (`hi = 83..84`, `lo = 11`, `nq = 128`, `n_term = 0`).
    """
    t0 = time.time()
    A = aw.shape[0]; assert A == 1473 and k >= 1
    ns, brot, J = 11, 7, 5
    next_J = aw[:, k * J : (k + 1) * J].astype(np.int64).copy()
    prev_J = aw[:, (k - 1) * J : k * J].astype(np.int64).copy()
    D_J = prev_J ^ next_J

    # Verify M=16 pure-high sign-gauge invariants hold on all 1,473 addresses
    for a in range(A):
        h16 = a >> 4
        for j in range(J):
            b65 = ((int(next_J[a, j]) >> 6) ^ (int(next_J[a, j]) >> 5)) & 1
            assert b65 == ((G16[j] >> h16) & 1), f"Bad M16 sign-gauge at k={k} a={a} j={j}"
            d65 = ((int(D_J[a, j]) >> 6) ^ (int(D_J[a, j]) >> 5)) & 1
            assert d65 == 0

    D_active = np.stack([(D_J[:, j] >> b) & 1 for j in range(J) for b in range(6)], axis=1).astype(np.uint8)
    G = D_active[:1472].reshape(92, 16, 30)
    M16 = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (91, 15, 30)

    # Extract independent & dependent columns (m = 23 or 24)
    piv = {}; ind = []
    for c in range(30):
        v = 0
        for idx in np.flatnonzero(M16[:, :, c].ravel()): v |= 1 << int(idx)
        vc = v
        while vc:
            b = (vc & -vc).bit_length() - 1
            if b in piv: vc ^= piv[b]
            else: piv[b] = vc; ind.append(c); break
    m = len(ind)
    M16_ind_flat = M16[:, :, ind].reshape(91 * 15, m)
    dep = []
    for c in range(30):
        if c not in ind:
            ok, coeff = _gf2_solve_vec(M16_ind_flat, M16[:, :, c].ravel()); assert ok
            dep.append((c, coeff))

    fanout_30 = [1 << ind[o] for o in range(m)]
    for (c_dep, coeff) in dep:
        for o in np.flatnonzero(coeff):
            fanout_30[int(o)] |= 1 << c_dep

    # Set up generalized split_bit geometry!
    ob = [b for b in range(4) if b != split_bit]  # 3 other low address qubits b0, b1, b2
    b0, b1, b2 = ob[0], ob[1], ob[2]
    sb = split_bit

    # S1_lows (len 8): 7 non-zero combos of (b0,b1,b2) with sb=0, plus (1<<sb)
    S1_lows = [(((ci & 1) << b0) | (((ci >> 1) & 1) << b1) | (((ci >> 2) & 1) << b2)) for ci in range(1, 8)] + [1 << sb]
    # S2_lows (len 7): 7 non-zero combos of (b0,b1,b2) with sb=1
    S2_lows = [l_c | (1 << sb) for l_c in S1_lows[:7]]

    M_ind = M16[:, :, ind]  # (91, 15, m)
    M_p1 = np.stack([M_ind[:, l_c - 1, :] for l_c in S1_lows], axis=1)  # (91, 8, m)
    M_p2 = np.stack([M_ind[:, S2_lows[i] - 1, :] ^ M_ind[:, S1_lows[i] - 1, :] ^ M_ind[:, S1_lows[7] - 1, :] for i in range(7)], axis=1)  # (91, 7, m)

    if dt1_list is None: dt1_list = [16, 14] if m == 24 else [16, 14, 12]
    if dt2_list is None: dt2_list = [14, 12] if m == 24 else [15, 13, 11]

    if pairs_cached is not None:
        pairs1_raw, dt1, pairs2_raw, dt2 = pairs_cached
    else:
        pairs1_raw, dt1 = _solve_global_L_47(M_p1, m, 8, dt1_list, seed=seed + 7919 * k, beam_w=beam_w, n_restarts=n_restarts, n_threads=n_threads)
        pairs2_raw, dt2 = _solve_global_L_47(M_p2, m, 7, dt2_list, seed=seed + 15839 * k, beam_w=beam_w, n_restarts=n_restarts, n_threads=n_threads)

    # Lift s_m -> s30 (including 0-CCX dependent-column fanout!)
    def lift_s30(pairs_list):
        out = []
        for (sm, y, z, F, G) in pairs_list:
            s30 = 0
            for o in _bits(sm): s30 ^= fanout_30[o]
            out.append((s30, y, z, F, G))
        return out

    pairs1 = lift_s30(pairs1_raw)
    pairs2 = lift_s30(pairs2_raw)
    W1, W2 = len(pairs1), len(pairs2)

    # Low-basis ANF maps over full 15-bit truth tables (bit l-1 for l=1..15):
    # Phase 1: 8 basis functions: b0, b1, b0&b1, b2, b0&b2, b1&b2, b0&b1&b2, sb
    def mon_tt15(bits_list):
        v = 0
        for l in range(1, 16):
            ok = 1
            for bit_i in bits_list:
                if not ((l >> bit_i) & 1): ok = 0; break
            if ok: v |= 1 << (l - 1)
        return v

    p1_mons = [[b0], [b1], [b0, b1], [b2], [b0, b2], [b1, b2], [b0, b1, b2], [sb]]
    p2_mons = [[b0, sb], [b1, sb], [b2, sb], [b0, b1, sb], [b0, b2, sb], [b1, b2, sb], [b0, b1, b2, sb]]
    p1_tt15 = [mon_tt15(ms) for ms in p1_mons]
    p2_tt15 = [mon_tt15(ms) for ms in p2_mons]
    # Also restricted truth tables on S1_lows (8 bits) and S2_lows (7 bits):
    p1_tt8 = [sum((((tt >> (S1_lows[i] - 1)) & 1) << i) for i in range(8)) for tt in p1_tt15]
    p2_tt7 = [sum((((tt >> (S2_lows[i] - 1)) & 1) << i) for i in range(7)) for tt in p2_tt15]

    S_p1_8 = {}; S_p2_7 = {}; S_lo15 = {}
    for i, t8 in enumerate(p1_tt8): assert _add(S_p1_8, t8, 1 << i) is None
    for i, t7 in enumerate(p2_tt7): assert _add(S_p2_7, t7, 1 << i) is None
    for i, t15 in enumerate(p1_tt15 + p2_tt15): assert _add(S_lo15, t15, 1 << i) is None

    # Set up H=92 / H_full=93 high basis!
    H_full = 93; H_steer = 92; mask92 = (1 << 92) - 1
    base93 = {128: (1 << 93) - 1}
    for j in range(7):
        base93[4 + j] = sum((((h >> j) & 1) << h) for h in range(93))
    for j in range(J):
        base93[ns + brot * j + 6] = G16[j]
    free92 = [v & mask92 for v in base93.values()]
    n_base = len(base93)  # 13
    first_scr = ns + brot * J  # 46
    all_scr = list(range(first_scr, 128))  # 82 scratch qubits

    cap1 = n_base + (82 - 4)  # 91
    cap2 = n_base + (82 - 7)  # 88

    rng = np.random.default_rng(seed + 1009 * k)
    # Partition Phase 1 into 2 blocks of cap1=91, and Phase 2 into 2 Grassmann-optimal blocks of cap2=88!
    b1_1, b1_2, S1_1, S1_2 = _partition_2blocks_92(pairs1, free92, cap1, rng, prefer_span=None, n_tries=300)
    # Predict Live_1 span after B1_2 (S1_2 padded up to cap1 using S1_1)
    S_live1_pred = S1_2.copy()
    for v, _ in S1_1.values():
        if len(S_live1_pred) >= cap1: break
        _add(S_live1_pred, v, 0)
    b2_1, b2_2, S2_1, S2_2 = _partition_2blocks_92(pairs2, free92, cap2, rng, prefer_span=S_live1_pred, n_tries=1600)

    # Event scheduler over q93 (width <= 128!)
    q93 = base93.copy()
    events = []
    n_high_ccx = 0
    lo1_wires = all_scr[:4]  # [46, 47, 48, 49]
    lo2_wires = None
    reserved_low = set(lo1_wires)

    def free_hi_wires():
        used = set(q93.keys()) | reserved_low
        return [w for w in all_scr if w not in used]

    def create_high(wa: int, wb: int, prod93: int) -> int:
        nonlocal n_high_ccx
        fw = free_hi_wires(); assert fw, "No free scratch qubit!"
        t = fw[0]
        events.append(("A", t, wa, wb, prod93))
        q93[t] = prod93
        n_high_ccx += 1
        return t

    def release_high(protect_92: list[int]):
        live_92 = [v & mask92 for v in q93.values()]
        phi = _choose_phi_184(live_92, protect_92, free92, H_steer)
        hits = [w for w, v in q93.items() if ((v & mask92) & phi).bit_count() & 1]
        assert hits and min(hits) >= first_scr
        t = hits[0]
        for w in hits[1:]:
            q93[w] ^= q93[t]; events.append(("C", t, w))
        events.append(_measure_185(q93, t, H_full))

    def steer_block_92(target_vecs_92: list[int], cap_now: int):
        """Steer all missing directions of `target_vecs_92` into q93 (evicting strictly outside intersection if full!)."""
        while True:
            S_cur = _lookup(q93, mask92)
            missing = []
            St = S_cur.copy()
            for v in target_vecs_92:
                if _add(St, v, 0) is None: missing.append(v)
            if not missing:
                break
            if len(q93) >= cap_now:
                live_92 = [v & mask92 for v in q93.values()]
                keep = _intersect_spans(live_92, free92 + target_vecs_92, H_steer)
                release_high(keep)
            # Steer 1 direction inside span(q93 + missing)!
            z0 = 1 if all((v & 1) == 0 for v in missing) else 0
            got = _steer_call(H_steer, q93, missing, rng, 200_000, n_threads, z0)
            if got is None:
                got = _steer_call(H_steer, q93, missing, rng, 4_000_000, n_threads, 0)
            assert got is not None, f"92-dim steer failed at d={len(q93)}, |missing|={len(missing)}!"
            create_high(got[0], got[1], got[2])

    def emit_block_pairs(plist: list[tuple], phase_tag: str):
        S92 = _lookup(q93, mask92)
        for (s30, y, z, F92, G92) in plist:
            wF = _solve(S92, F92); wG = _solve(S92, G92)
            assert wF is not None and wG is not None, f"Endpoint missing in {phase_tag}!"
            events.append((phase_tag, wG, wF, s30, y, z, F92, G92))

    # --- PHASE 1 (L1=8, lo1 = 4 scratch, cap1 = 91) ---
    events.append(("L1_BUILD",))
    b1_1_vecs = [x for (_, _, _, F, G) in b1_1 for x in (F, G)]
    steer_block_92(b1_1_vecs, cap1)
    emit_block_pairs(b1_1, "P1")

    b1_2_vecs = [x for (_, _, _, F, G) in b1_2 for x in (F, G)]
    steer_block_92(b1_2_vecs, cap1)
    emit_block_pairs(b1_2, "P1")

    # --- TRANSITION PHASE 1 -> PHASE 2 (4 low -> 7 low, cap1=91 -> cap2=88) ---
    events.append(("L1_UNBUILD",))
    reserved_low = set()  # lo1_wires are now free!

    b2_1_vecs = [x for (_, _, _, F, G) in b2_1 for x in (F, G)]
    # Check how many new high dims B2_1 needs beyond current q93:
    S_cur_92 = _lookup(q93, mask92)
    St_need21 = S_cur_92.copy(); need_21 = 0
    for v in b2_1_vecs:
        if _add(St_need21, v, 0) is None: need_21 += 1
    # Evict from q93 outside (q93 cap B2_1) until len(q93) <= cap2 - need_21 (leaving >= 7 + need_21 free scratch!)
    target_hi_before_l2 = min(cap2, cap2 - need_21)
    while len(q93) > target_hi_before_l2:
        live_92 = [v & mask92 for v in q93.values()]
        keep = _intersect_spans(live_92, free92 + b2_1_vecs, H_steer)
        release_high(keep)
    fw_now = free_hi_wires()
    assert len(fw_now) >= 7 + need_21, f"Not enough free scratch for L2: {len(fw_now)} < {7 + need_21}"
    lo2_wires = fw_now[:7]
    reserved_low = set(lo2_wires)
    events.append(("L2_BUILD", list(lo2_wires)))

    # --- PHASE 2 (L2=7, lo2 = 7 scratch, cap2 = 88) ---
    steer_block_92(b2_1_vecs, cap2)
    emit_block_pairs(b2_1, "P2")

    b2_2_vecs = [x for (_, _, _, F, G) in b2_2 for x in (F, G)]
    steer_block_92(b2_2_vecs, cap2)
    emit_block_pairs(b2_2, "P2")

    # Replay all events over 93 high rows (1,473 addresses!) to compute exact pure-high & pure-low residuals!
    all_hist_93 = list(base93.values()) + [ev[4] for ev in events if ev[0] == "A"]
    S_hist93 = {}
    for idx_h, v93 in enumerate(all_hist_93): _add(S_hist93, v93, 1 << idx_h)

    q_sim = base93.copy(); p_replay = []
    for ev in events:
        op = ev[0]
        if op == "A": q_sim[ev[1]] = ev[4]
        elif op == "C": q_sim[ev[2]] ^= q_sim[ev[1]]
        elif op == "M": del q_sim[ev[1]]
        elif op in ("P1", "P2"):
            _, wG, wF, s30, y_m, z_m, _, _ = ev
            vG = 0
            for w in _bits(wG): vG ^= q_sim[w]
            vF = 0
            for w in _bits(wF): vF ^= q_sim[w]
            # Convert y_m, z_m to exact 16-bit truth tables over l in 0..15 (bit l, with bit 0 = 0!)
            if op == "P1":
                ay = _solve(S_p1_8, y_m); az = _solve(S_p1_8, z_m)
                y16 = (_mul_basis(ay, p1_tt15)) << 1
                z16 = (_mul_basis(az, p1_tt15)) << 1
            else:
                ay = _solve(S_p2_7, y_m); az = _solve(S_p2_7, z_m)
                y16 = (_mul_basis(ay, p2_tt15)) << 1
                z16 = (_mul_basis(az, p2_tt15)) << 1
            p_replay.append((s30, y16, z16, vG, vF))

    res_1473 = [0] * 30
    for b in range(30):
        v = 0
        for a in np.flatnonzero(D_active[:, b]): v |= 1 << int(a)
        res_1473[b] = v

    for s30, y16, z16, valG, valF in p_replay:
        c00 = y16 & z16; c01 = y16 & (z16 ^ 0xFFFF); c10 = (y16 ^ 0xFFFF) & z16; c11 = (y16 ^ 0xFFFF) & (z16 ^ 0xFFFF)
        p_vec = 0
        for h in range(92):
            gb = (valG >> h) & 1; fb = (valF >> h) & 1
            w16 = (c11 if fb else c10) if gb else (c01 if fb else c00)
            p_vec |= w16 << (16 * h)
        if ((valG >> 92) & 1) and ((valF >> 92) & 1):
            p_vec |= 1 << 1472
        for b in _bits(s30): res_1473[b] ^= p_vec

    high_targets_93 = []; low_targets_15 = [0] * 30
    for b in range(30):
        r = res_1473[b]; h93 = 0
        for h in range(93):
            if (r >> (16 * h)) & 1: h93 |= 1 << h
        rem = r
        for h in range(92):
            if (h93 >> h) & 1: rem ^= 0xFFFF << (16 * h)
        if (h93 >> 92) & 1: rem ^= 1 << 1472
        l16 = rem & 0xFFFF; assert (l16 & 1) == 0
        for h in range(92):
            assert ((rem >> (16 * h)) & 0xFFFF) == l16, f"Mixed resid on 4+7 at b={b} h={h}!"
        assert ((rem >> 1472) & 1) == 0
        high_targets_93.append(h93); low_targets_15[b] = l16 >> 1

    # Unbuild L2 before any rare ex93 completion & terminal erasure!
    events.append(("L2_UNBUILD", list(lo2_wires)))
    reserved_low = set()

    # Check if S_hist93 misses any pure-high target (usually 0!)
    n_extra_93 = 0
    while any(_solve(S_hist93, ht) is None for ht in high_targets_93):
        if len(q93) >= n_base + 82:
            release_high(free92)
        all_w = [w for w in q93 if w != 128]; S_qcur = _lookup(q93); found = None
        for _ in range(2000):
            wa = 0
            for w in all_w:
                if int(rng.integers(0, 2)): wa ^= 1 << w
            if wa == 0: continue
            wb = 0
            for w in all_w:
                if int(rng.integers(0, 2)): wb ^= 1 << w
            if wb == 0 or wb == wa: continue
            vx = 0
            for w in _bits(wa): vx ^= q93[w]
            vy = 0
            for w in _bits(wb): vy ^= q93[w]
            p93 = vx & vy
            if _solve(S_qcur, p93) is not None: continue
            if _solve(S_hist93, p93) is None: found = (wa, wb, p93); break
        assert found is not None
        create_high(found[0], found[1], found[2])
        _add(S_hist93, found[2], 1 << len(all_hist_93))
        all_hist_93.append(found[2]); n_extra_93 += 1

    # Terminal 0-CCX quadratic-intersection bootstrap erasure over H_full=93!
    n_term = 0
    end_events = _terminal_185(base93, q93, H_full)
    assert end_events is not None, "Unexpected terminal_93 failure!"

    # Fanout maps
    high_fan = [0] * len(all_hist_93)
    for b in range(30):
        sol = _solve(S_hist93, high_targets_93[b]); assert sol is not None
        for idx_h in _bits(sol): high_fan[idx_h] |= 1 << b

    low_fan_p1 = [0] * 8
    low_fan_p2 = [0] * 7
    for b in range(30):
        anf15 = _solve(S_lo15, low_targets_15[b]); assert anf15 is not None
        for i in range(8):
            if (anf15 >> i) & 1: low_fan_p1[i] |= 1 << b
        for i in range(7):
            if (anf15 >> (8 + i)) & 1: low_fan_p2[i] |= 1 << b

    def out_wire(b: int) -> int:
        return ns + brot * (b // 6) + (b % 6)

    p1_wire_for_bit = [b0, b1, lo1_wires[0], b2, lo1_wires[1], lo1_wires[2], lo1_wires[3], sb]

    def p1_low_wires(y8: int) -> list[int]:
        anf = _solve(S_p1_8, y8); assert anf is not None
        return [p1_wire_for_bit[i] for i in _bits(anf)]

    def p2_low_wires(y7: int, l2_w: list[int]) -> list[int]:
        anf = _solve(S_p2_7, y7); assert anf is not None
        return [l2_w[i] for i in _bits(anf)]

    # Emit full Kickmix v2 quantum circuit!
    bld = InvolutionBuilder(ns, brot, J)
    bld.emit_gauge_conjugation()
    for idx_b, w_wire in enumerate(base93.keys()):
        for b in _bits(high_fan[idx_b]):
            tw = out_wire(b)
            if w_wire == 128: bld.add("X", tw)
            else: bld.add("CX", w_wire, tw)

    pos_hist = len(base93)
    cur_l2 = None
    for ev in events:
        op = ev[0]
        if op == "L1_BUILD":
            bld.add("CCX", b0, b1, lo1_wires[0])
            bld.add("CCX", b0, b2, lo1_wires[1])
            bld.add("CCX", b1, b2, lo1_wires[2])
            bld.add("CCX", lo1_wires[0], b2, lo1_wires[3])
            for idx_m, lw in enumerate(p1_wire_for_bit):
                for b in _bits(low_fan_p1[idx_m]): bld.add("CX", lw, out_wire(b))
        elif op == "L1_UNBUILD":
            bld.emit_hmr_and_repair(lo1_wires[3], [(lo1_wires[0], b2)])
            bld.emit_hmr_and_repair(lo1_wires[2], [(b1, b2)])
            bld.emit_hmr_and_repair(lo1_wires[1], [(b0, b2)])
            bld.emit_hmr_and_repair(lo1_wires[0], [(b0, b1)])
        elif op == "L2_BUILD":
            cur_l2 = ev[1]
            bld.add("CCX", b0, sb, cur_l2[0])
            bld.add("CCX", b1, sb, cur_l2[1])
            bld.add("CCX", b2, sb, cur_l2[2])
            bld.add("CCX", cur_l2[0], b1, cur_l2[3])
            bld.add("CCX", cur_l2[0], b2, cur_l2[4])
            bld.add("CCX", cur_l2[1], b2, cur_l2[5])
            bld.add("CCX", cur_l2[3], b2, cur_l2[6])
            for idx_m, lw in enumerate(cur_l2):
                for b in _bits(low_fan_p2[idx_m]): bld.add("CX", lw, out_wire(b))
        elif op == "L2_UNBUILD":
            l2 = ev[1]
            bld.emit_hmr_and_repair(l2[6], [(l2[3], b2)])
            bld.emit_hmr_and_repair(l2[5], [(l2[1], b2)])
            bld.emit_hmr_and_repair(l2[4], [(l2[0], b2)])
            bld.emit_hmr_and_repair(l2[3], [(l2[0], b1)])
            bld.emit_hmr_and_repair(l2[2], [(b2, sb)])
            bld.emit_hmr_and_repair(l2[1], [(b1, sb)])
            bld.emit_hmr_and_repair(l2[0], [(b0, sb)])
            cur_l2 = None
        elif op == "A":
            _, t_w, wa, wb, _ = ev
            c_u = 1 if (wa >> 128) & 1 else 0; c_v = 1 if (wb >> 128) & 1 else 0
            U = [w for w in _bits(wa) if w != 128]; V = [w for w in _bits(wb) if w != 128]
            bld.emit_product_to_target(U, c_u, V, c_v, t_w)
            for b in _bits(high_fan[pos_hist]): bld.add("CX", t_w, out_wire(b))
            pos_hist += 1
        elif op == "C":
            bld.add("CX", ev[1], ev[2])
        elif op == "M":
            bld.emit_hmr_and_repair(ev[1], ev[2])
        elif op == "P1":
            _, wG, wF, s30, y8, z8, _, _ = ev
            c_u = 1 if (wG >> 128) & 1 else 0; c_v = 1 if (wF >> 128) & 1 else 0
            U = [w for w in _bits(wG) if w != 128] + p1_low_wires(y8)
            V = [w for w in _bits(wF) if w != 128] + p1_low_wires(z8)
            bld.emit_product_fanout_inplace(U, c_u, V, c_v, [out_wire(b) for b in _bits(s30)])
        elif op == "P2":
            _, wG, wF, s30, y7, z7, _, _ = ev
            c_u = 1 if (wG >> 128) & 1 else 0; c_v = 1 if (wF >> 128) & 1 else 0
            U = [w for w in _bits(wG) if w != 128] + p2_low_wires(y7, cur_l2)
            V = [w for w in _bits(wF) if w != 128] + p2_low_wires(z7, cur_l2)
            bld.emit_product_fanout_inplace(U, c_u, V, c_v, [out_wire(b) for b in _bits(s30)])

    assert pos_hist == len(all_hist_93)
    for ev in end_events:
        if ev[0] == "C": bld.add("CX", ev[1], ev[2])
        elif ev[0] == "M": bld.emit_hmr_and_repair(ev[1], ev[2])
    bld.emit_gauge_conjugation()

    raw_kmb = encode_kmb(bld.ops, ns, brot, J)
    stats = {
        "k": k, "mode": f"4+7_asym(sb={split_bit})", "m16": m, "W1": W1, "dt1": dt1, "W2": W2, "dt2": dt2,
        "W": W1 + W2, "lo": 11, "hi": n_high_ccx, "n_extra_93": n_extra_93, "n_term": n_term,
        "ccx": bld.ccx_count, "hmr": bld.next_bit, "n_gates": len(bld.ops),
        "elapsed_s": round(time.time() - t0, 2),
    }
    if verify:
        vinfo = verify_kmb_bidirectional(raw_kmb, A, ns, brot, J, prev_J, next_J, run_mutations=True, seed=7700 + k)
        assert vinfo["ccx"] == bld.ccx_count
        stats.update(vinfo)
    return raw_kmb, stats
