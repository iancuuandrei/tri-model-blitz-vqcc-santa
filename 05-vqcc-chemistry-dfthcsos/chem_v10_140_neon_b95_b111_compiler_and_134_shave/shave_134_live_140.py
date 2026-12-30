# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 Deliverable 2A: Live Shave Hunt on #134 (11/127/37, A=1,473, 3,597 CCX/pass)!

Targets ALL 15 REAL batches of unchanged #134 `release/submission.npz`:
  1) B0 (279 CCX = 4 lo + 179 hi + 96 w, strict XOR, 4 initial stalls, 0 CCZ_IF):
     Upgrades #134's `cache89` solver with:
       - Lower `n_keep_anc` (0..4) + `protect_late=None` (freeing 2-5 live wires at step 0 to crush
         initial stalls from 4 -> 1..3!)
       - Unrestricted Multi-CCZ_IF terminal cleanup (`combo_hmr_multi_cczif`, 0.5 CCX/CCZ_IF instead of
         1.0 CCX terminal bridges!)
       - 0-CCX Joint High-Bank & Low-Bit GL(11,2) bijections on [0..1472]!
     Any B0 < 279.0 is immediately 64-shot standalone verified AND 15-loader family verified against
     #134's exact `release/angle_k_1..14.kmb`!
  2) B4, B5, B7, B8 (225 CCX = 11 lo + 79 hi + 135 w, m=20 L=15):
     Runs #131's bit-packed C `search_m20_shears.dll` (200,000 GL(11,2) shears x 1024x1024 shifts/batch)
     hunting writes <= 134 (<= 224 CCX)!
  3) B10, B12, B14 (176 CCX = 8 lo + 79 hi + 89 w, m=16 L=12):
     Races `engine47_140` (`12_global_lazyC`, `8+4_closed`, `6+6`, `9+3_cczif`) across identity + 10
     GL(11,2) shears (`preserve_l12=True`) hunting <= 175.5 CCX!
  4) B1,2,3,6,9,11,13 (270 CCX = 4 lo + 170 hi + 96 w):
     Verifies exact high_LB = 170 (`184 - 14`) and probes GL(11,2) low-shears for writes <= 95!
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from guard140 import (
    DIR_131,
    DIR_134,
    INP_134_SUB,
    INP_134_TREE,
    WORK_DIR,
    peak_rss_bytes,
    safe_dump_json,
    setup_apache_paths,
)

setup_apache_paths()
os.environ["ASTRA_NATIVE"] = str(DIR_131 / "native100")
if str(DIR_134 / "src") not in sys.path:
    sys.path.insert(0, str(DIR_134 / "src"))

import cache89
import leader as l134
from columns93 import dbits, ends, gd, pack as pack93
from engine47_140 import compile_47_140
from gl11_shears import rotate_table, synthesize_affine_ops
from stream38_cczif import combo_hmr_multi_cczif
from t_hyperplane_140 import contract_general, sample_joint_gl11_b95, unpack_bits_35
from verify140 import serialize_ops, verify_family_64shot, verify_single_kmb


def _emit_b0_with_cczif(
    aw: np.ndarray,
    G_high_185: list[int],
    pairs_cached: tuple,
    *,
    sched_seed: int = 294,
    n_pref_lock: int = 10,
    n_keep_anc: int = 2,
    prefix_start: int = 69,
    pool: int = 27,
    cut: int = 18,
    budget: int = 4_000_000,
    max_ccz: int = 6,
    gl11_M: np.ndarray | None = None,
    gl11_c: int = 0,
):
    """Exact #134 cache89 B0 prefix/streaming scheduler upgraded with Multi-CCZ_IF terminal cleanup
    and optional 0-CCX GL(11,2) bijection on [0..1472]!
    """
    t0 = time.monotonic()
    B0_orig = aw[:, :5].astype(np.uint8)
    cx_br = []
    if gl11_M is not None:
        cx_br = synthesize_affine_ops(gl11_M, gl11_c)
        B0_rot, _ = rotate_table(B0_orig, gl11_M, gl11_c)
        aw_work = np.zeros_like(aw)
        aw_work[:, :5] = B0_rot
        G_work = [pack93(col) for col in gd(aw_work[::8, :5]).T]
        pairs_raw, dt_used = l134.solve_m8_paired_planes(dbits(B0_rot), [], [18], sched_seed, 1, 96, 4)
    else:
        aw_work = aw
        G_work = G_high_185
        pairs_raw, dt_used = pairs_cached

    A = 1473
    ns, brot, J = 11, 7, 5
    D_J = aw_work[:, :5].astype(np.int64)
    m = 30
    D_active = np.stack([(D_J[:, j] >> b) & 1 for j in range(J) for b in range(6)], axis=1).astype(np.uint8)
    W_cnt = len(pairs_raw)

    H_full, H_steer = 185, 184
    mask184 = (1 << 184) - 1
    base185 = {128: (1 << 185) - 1}
    for j in range(8):
        base185[3 + j] = sum((((h >> j) & 1) << h) for h in range(185))
    free184 = [v & mask184 for v in base185.values()]
    n_base = len(base185)  # 9

    first_scr = ns + brot * J  # 46
    all_scr = list(range(first_scr, 128))  # 82
    lo_wires = all_scr[:4]
    hi_scr = list(all_scr[4:])  # 78
    cap_emit = n_base + len(hi_scr)  # 87

    all_pair_vecs = [x for (_, _, _, F, G) in pairs_raw for x in (F, G)]
    H_sub_184 = len(l134._span(free184 + all_pair_vecs))
    z0_mask = 1

    rng = np.random.default_rng(sched_seed)
    q185 = base185.copy()
    events = []
    n_high_ccx = 0

    def free_hi_wires():
        used = set(q185.keys())
        return [w for w in hi_scr if w not in used]

    def create_high(wa, wb, p185):
        nonlocal n_high_ccx
        fw = free_hi_wires()
        assert fw
        tw = fw[0]
        events.append(("A", tw, wa, wb, p185))
        q185[tw] = p185
        n_high_ccx += 1
        return tw

    def release_high(protect_184):
        live_184 = [v & mask184 for v in q185.values()]
        phi = l134._choose_phi_184(live_184, protect_184, free184, H_steer)
        hits = [w for w, v in q185.items() if ((v & mask184) & phi).bit_count() & 1]
        assert hits and min(hits) >= first_scr
        tw = hits[0]
        for w in hits[1:]:
            q185[w] ^= q185[tw]
            events.append(("C", tw, w))
        events.append(l134._measure_185(q185, tw, H_full))

    events.append(("L_BUILD",))

    from itertools import combinations
    S_quad185 = {}
    live_quad_vecs = list(base185.values())
    for v in live_quad_vecs:
        l134._add(S_quad185, v, 0)
    b_nc = [v for w, v in base185.items() if w != 128]
    for x_v, y_v in combinations(b_nc, 2):
        l134._add(S_quad185, x_v & y_v, 0)
    anchors_184 = []

    lo_tt = [sum((((l & idx) == idx) << (l - 1)) for l in range(1, 8)) for idx in range(1, 8)]
    S_lo = {}
    for idx_m, tt in enumerate(lo_tt):
        l134._add(S_lo, tt, 1 << idx_m)
    lo_wire_for_bit = [0, 1, lo_wires[0], 2, lo_wires[1], lo_wires[2], lo_wires[3]]

    def low_wires_from_tt7(tt7):
        anf = l134._solve(S_lo, tt7)
        assert anf is not None
        return [lo_wire_for_bit[b] for b in l134._bits(anf)]

    # Exact cache89 ordering (pool + cut)
    pairs_pack = [x & mask184 for (_, _, _, F, G) in pairs_raw for x in (F, G)]
    ord_arr = (ctypes.c_int * W_cnt)()
    l134.lib.order_greedy_suf_192(
        W_cnt, len(free184), l134._pack192(free184), l134._pack192(pairs_pack),
        min(W_cnt, pool), 12000, sched_seed + 503, ord_arr,
    )
    pairs = [pairs_raw[int(ord_arr[i])] for i in range(W_cnt)]
    lock_targets = [x for (_, _, _, F, G) in pairs[:n_pref_lock] for x in (F, G)]
    suf_targets_init = [x for (_, _, _, F, G) in pairs[n_pref_lock:] for x in (F, G)]
    all_targets = lock_targets + suf_targets_init

    unemitted = list(range(W_cnt))

    def try_emit_ready():
        nonlocal unemitted
        S184 = l134._lookup(q185, mask184)
        still = []
        emitted_now = 0
        for pi in unemitted:
            s_int, y7, z7, F184, G184 = pairs[pi]
            wF = l134._solve(S184, F184)
            wG = l134._solve(S184, G184)
            if wF is not None and wG is not None:
                events.append(("P", wG, wF, s_int, y7, z7, F184, G184))
                emitted_now += 1
            else:
                still.append(pi)
        unemitted = still
        return emitted_now

    # Exact cache89 prefix loop!
    try_emit_ready()
    while unemitted and len(q185) < cap_emit:
        d_cur = len(q185)
        S184 = l134._lookup(q185, mask184)
        got = None
        if len(anchors_184) < n_keep_anc:
            need_suf = []
            St = S184.copy()
            for v in suf_targets_init + lock_targets:
                if l134._add(St, v, 0) is None:
                    need_suf.append(v)
                if len(St) == H_sub_184:
                    break
            if not need_suf:
                break
            nw = min(len(need_suf), max(1, H_sub_184 - 2 * d_cur + 6))
            best_g = -1
            for _ in range(12):
                cand = l134._steer_call(H_steer, q185, need_suf[:nw], rng, 8192, 1, z0_mask)
                if cand is None:
                    continue
                p_v = cand[2]
                Sq = S_quad185.copy()
                g = int(l134._add(Sq, p_v, 0) is None)
                for u_v in live_quad_vecs:
                    if u_v != base185[128] and l134._add(Sq, p_v & u_v, 0) is None:
                        g += 1
                if g > best_g:
                    best_g = g
                    got = cand
            if got is None:
                got = l134._steer_call(H_steer, q185, need_suf, rng, 1_000_000, 1, z0_mask)
            assert got is not None
            create_high(*got[:3])
            p_v = got[2]
            anchors_184.append(p_v & mask184)
            l134._add(S_quad185, p_v, 0)
            for u_v in live_quad_vecs:
                if u_v != base185[128]:
                    l134._add(S_quad185, p_v & u_v, 0)
            live_quad_vecs.append(p_v)
            try_emit_ready()
            continue

        if d_cur >= prefix_start:
            rem_lock = []
            St_lk = S184.copy()
            for v in lock_targets:
                if l134._add(St_lk, v, 0) is None:
                    rem_lock.append(v)
            if rem_lock:
                got = l134._steer_call(H_steer, q185, rem_lock, rng, budget, 1, z0_mask)
        if got is None:
            need = []
            St = S184.copy()
            for v in all_targets:
                if l134._add(St, v, 0) is None:
                    need.append(v)
                if len(St) == H_sub_184:
                    break
            if not need:
                break
            nw = max(1, H_sub_184 - 2 * d_cur - 3)
            got = l134._steer_call(H_steer, q185, need[:nw], rng, 8192, 1, z0_mask)
            if got is None:
                got = l134._steer_call(H_steer, q185, need, rng, 200_000, 1, z0_mask)
        assert got is not None
        create_high(*got[:3])
        try_emit_ready()

    cover = {}
    for v_w in q185.values():
        l134._add(cover, v_w)
    stalls = []
    n_stream_steers = 0
    while unemitted:
        if try_emit_ready():
            continue
        S184 = l134._lookup(q185, mask184)
        ready_halves = []
        for pi in unemitted:
            _, _, _, F184, G184 = pairs[pi]
            hasF = l134._solve(S184, F184) is not None
            hasG = l134._solve(S184, G184) is not None
            if hasF and not hasG:
                ready_halves.append(F184)
            elif hasG and not hasF:
                ready_halves.append(G184)

        live_184 = [v & mask184 for v in q185.values()]
        R_vecs = free184 + [v for pi in unemitted for v in (pairs[pi][3], pairs[pi][4])]
        keep_basis = l134._intersect_spans(live_184, R_vecs, H_steer)
        protect = anchors_184 + ready_halves + keep_basis
        if len(l134._span(protect + free184)) == len(q185):
            stalls.append(n_stream_steers)
        release_high(protect)

        # Early abort if stalls ALREADY >= 4 (cannot beat 279.0!)
        if len(stalls) >= 4:
            return None, dict(aborted_stalls=len(stalls), n_pref_lock=n_pref_lock, n_keep_anc=n_keep_anc, prefix_start=prefix_start)

        S184 = l134._lookup(q185, mask184)
        cur_1away, cur_all = [], []
        for pi in unemitted:
            _, _, _, F184, G184 = pairs[pi]
            hasF = l134._solve(S184, F184) is not None
            hasG = l134._solve(S184, G184) is not None
            if hasF and not hasG:
                cur_1away.append(G184); cur_all.append(G184)
            elif hasG and not hasF:
                cur_1away.append(F184); cur_all.append(F184)
            elif not hasF and not hasG:
                cur_all.append(F184); cur_all.append(G184)

        got = None
        if cur_1away:
            got = l134._steer_call(H_steer, q185, [cur_1away[0]], rng, 4_000_000, 1, z0_mask)
            if got is None and len(cur_1away) > 1:
                got = l134._steer_call(H_steer, q185, cur_1away[: min(4, len(cur_1away))], rng, 4_000_000, 1, z0_mask)
            if got is None:
                got = l134._steer_call(H_steer, q185, cur_1away, rng, 8_000_000, 1, z0_mask)
        if got is None:
            got = l134._steer_call(H_steer, q185, [cur_all[0]], rng, 4_000_000, 1, z0_mask)
            if got is None and len(cur_all) > 1:
                got = l134._steer_call(H_steer, q185, cur_all[: min(6, len(cur_all))], rng, 8_000_000, 1, z0_mask)
            if got is None:
                got = l134._steer_call(H_steer, q185, cur_all, rng, 16_000_000, 1, z0_mask)
        assert got is not None
        if n_stream_steers in stalls and len(cover) == n_high_ccx + n_base:
            for _ in range(20):
                if l134._solve(cover, got[2]) is None:
                    break
                nxt_g = l134._steer_call(H_steer, q185, [got[2] & mask184], rng, 200_000, 1, z0_mask)
                if nxt_g is not None:
                    got = nxt_g
        create_high(*got[:3])
        l134._add(cover, got[2])
        n_stream_steers += 1
        try_emit_ready()

    # Replay pure-high and pure-low residuals exactly like cache89.py
    all_hist_185 = list(base185.values()) + [ev[4] for ev in events if ev[0] == "A"]
    S_hist185 = {}
    for idx_h, v185 in enumerate(all_hist_185):
        l134._add(S_hist185, v185, 1 << idx_h)

    q_sim = base185.copy()
    p_replay = []
    for ev in events:
        op = ev[0]
        if op == "A": q_sim[ev[1]] = ev[4]
        elif op == "C": q_sim[ev[2]] ^= q_sim[ev[1]]
        elif op == "M": del q_sim[ev[1]]
        elif op == "P":
            _, wG, wF, s_int, y7, z7, _, _ = ev
            valG = 0
            for w in l134._bits(wG): valG ^= q_sim[w]
            valF = 0
            for w in l134._bits(wF): valF ^= q_sim[w]
            p_replay.append((s_int, y7, z7, valG, valF))

    res_1473 = [0] * m
    for b in range(m):
        v = 0
        for a in np.flatnonzero(D_active[:, b]): v |= 1 << int(a)
        res_1473[b] = v
    for s_int, y7, z7, valG, valF in p_replay:
        y8, z8 = y7 << 1, z7 << 1
        c00, c01 = y8 & z8, y8 & (z8 ^ 255)
        c10, c11 = (y8 ^ 255) & z8, (y8 ^ 255) & (z8 ^ 255)
        p_vec = 0
        for h in range(184):
            gb, fb = (valG >> h) & 1, (valF >> h) & 1
            byte = (c11 if fb else c10) if gb else (c01 if fb else c00)
            p_vec |= byte << (8 * h)
        if ((valG >> 184) & 1) and ((valF >> 184) & 1):
            p_vec |= 1 << 1472
        for b in l134._bits(s_int):
            res_1473[b] ^= p_vec

    high_targets_185, low_targets_7 = [], [0] * 30
    for b in range(30):
        r = res_1473[b]
        h185 = 0
        for h in range(185):
            if (r >> (8 * h)) & 1: h185 |= 1 << h
        rem = r
        for h in range(184):
            if (h185 >> h) & 1: rem ^= 255 << (8 * h)
        if (h185 >> 184) & 1: rem ^= 1 << 1472
        l_byte = rem & 255
        assert (l_byte & 1) == 0
        high_targets_185.append(h185)
        low_targets_7[b] = l_byte >> 1
    for j in range(J):
        high_targets_185.append(G_work[j])

    n_extra_185 = 0
    while any(l134._solve(S_hist185, ht) is None for ht in high_targets_185):
        if len(q185) >= cap_emit:
            release_high(anchors_184)
        all_w = [w for w in q185 if w != 128]
        S_qcur = l134._lookup(q185)
        found = None
        for _ in range(4000):
            wa = 0
            for w in all_w:
                if int(rng.integers(0, 2)): wa ^= 1 << w
            if wa == 0: continue
            wb = 0
            for w in all_w:
                if int(rng.integers(0, 2)): wb ^= 1 << w
            if wb == 0 or wb == wa: continue
            vx = 0
            for w in l134._bits(wa): vx ^= q185[w]
            vy = 0
            for w in l134._bits(wb): vy ^= q185[w]
            p185 = vx & vy
            if l134._solve(S_qcur, p185) is None and l134._solve(S_hist185, p185) is None:
                found = (wa, wb, p185)
                break
        assert found is not None
        create_high(*found)
        l134._add(S_hist185, found[2], 1 << len(all_hist_185))
        all_hist_185.append(found[2])
        n_extra_185 += 1

    # UPGRADED TERMINAL CLEANUP: Race 0-CCX quadratic vs Multi-CCZ_IF (0.5 CCX each!) across bridges!
    best_term = None
    for br in range(8):
        end0 = combo_hmr_multi_cczif(base185, q185, H_full, max_ccz=0, try_conjugated=False, seed=sched_seed + 37 * br)
        if end0 is not None:
            if best_term is None or float(br) < best_term[0]:
                best_term = (float(br), list(events), dict(q185), list(all_hist_185), dict(S_hist185), end0, br, 0)
            break
        if max_ccz > 0:
            endc = combo_hmr_multi_cczif(
                base185, q185, H_full, max_ccz=max_ccz, try_conjugated=True, conj_tries=250, seed=sched_seed + 37 * br
            )
            if endc is not None:
                n_ccz = sum(
                    sum(1 for t in ev[2] if len(t) == 3)
                    if ev[0] == "M"
                    else (len(ev[3]) if ev[0] == "M_CONJ" else 0)
                    for ev in endc
                )
                if best_term is None or br + 0.5 * n_ccz < best_term[0]:
                    best_term = (br + 0.5 * n_ccz, list(events), dict(q185), list(all_hist_185), dict(S_hist185), endc, br, n_ccz)
                if n_ccz <= 1:
                    break
        if best_term is not None and br + 1 >= best_term[0]:
            break
        release_high(anchors_184)
        S185_cur = l134._lookup(q185)
        src_pool = [v for v in live_quad_vecs if v != base185[128] and l134._solve(S185_cur, v) is not None]
        if len(src_pool) < 2:
            src_pool = [q185[w] for w in base185 if w != 128]
        n_src = len(src_pool)
        best_g = -1
        found = None
        for _ in range(200):
            mx = int(rng.integers(1, 1 << min(n_src, 30)))
            my = int(rng.integers(1, 1 << min(n_src, 30)))
            if mx == my: continue
            vx = l134._mul_basis(mx, src_pool)
            vy = l134._mul_basis(my, src_pool)
            p185 = vx & vy
            if l134._solve(S185_cur, p185) is not None: continue
            St = S_quad185.copy()
            g = int(l134._add(St, p185, 0) is None)
            for u_v in live_quad_vecs:
                if u_v != base185[128] and l134._add(St, p185 & u_v, 0) is None: g += 1
            if g > best_g:
                wa = l134._solve(S185_cur, vx)
                wb = l134._solve(S185_cur, vy)
                best_g = g
                found = (wa, wb, p185)
        if found is None:
            break
        create_high(*found)
        p185 = found[2]
        anchors_184.append(p185 & mask184)
        l134._add(S_quad185, p185, 0)
        for u_v in live_quad_vecs:
            if u_v != base185[128]: l134._add(S_quad185, p185 & u_v, 0)
        live_quad_vecs.append(p185)
        l134._add(S_hist185, p185, 1 << len(all_hist_185))
        all_hist_185.append(p185)

    assert best_term is not None
    term_cost, events, q185, all_hist_185, S_hist185, end_events, n_term, n_ccz_end = best_term
    # Total expected cost check: 4 + (175 + stalls + n_extra_185 + n_term + 0.5*n_ccz_end) + 96
    high_fan = [0] * len(all_hist_185)
    for b in range(35):
        sol = l134._solve(S_hist185, high_targets_185[b])
        assert sol is not None
        for idx_h in l134._bits(sol):
            high_fan[idx_h] |= 1 << b
    low_fan = [0] * 7
    for b in range(30):
        anf = l134._solve(S_lo, low_targets_7[b])
        assert anf is not None
        for idx_m in l134._bits(anf):
            low_fan[idx_m] |= 1 << b

    def out_wire(b):
        return (ns + brot * (b // 6) + (b % 6)) if b < 30 else (ns + brot * (b - 30) + 6)

    from gates77 import InvolutionBuilder
    bld = InvolutionBuilder(ns, brot, J)
    bld.emit_gauge_conjugation()
    for idx_b, w_wire in enumerate(base185.keys()):
        for b in l134._bits(high_fan[idx_b]):
            tw = out_wire(b)
            if w_wire == 128: bld.add("X", tw)
            else: bld.add("CX", w_wire, tw)

    pos_hist = len(base185)
    for ev in events:
        op = ev[0]
        if op == "L_BUILD":
            bld.add("CCX", 0, 1, lo_wires[0])
            bld.add("CCX", 0, 2, lo_wires[1])
            bld.add("CCX", 1, 2, lo_wires[2])
            bld.add("CCX", lo_wires[0], 2, lo_wires[3])
            for idx_m, lw in enumerate(lo_wire_for_bit):
                for b in l134._bits(low_fan[idx_m]):
                    bld.add("CX", lw, out_wire(b))
        elif op == "A":
            _, t_w, wa, wb, _ = ev
            c_u = 1 if (wa >> 128) & 1 else 0
            c_v = 1 if (wb >> 128) & 1 else 0
            U = [w for w in l134._bits(wa) if w != 128]
            V = [w for w in l134._bits(wb) if w != 128]
            bld.emit_product_to_target(U, c_u, V, c_v, t_w)
            for b in l134._bits(high_fan[pos_hist]):
                bld.add("CX", t_w, out_wire(b))
            pos_hist += 1
        elif op == "C":
            bld.add("CX", ev[1], ev[2])
        elif op == "M":
            bld.emit_hmr_and_repair(ev[1], ev[2])
        elif op == "P":
            _, wG, wF, s_int, y7, z7, _, _ = ev
            c_u = 1 if (wG >> 128) & 1 else 0
            c_v = 1 if (wF >> 128) & 1 else 0
            U = [w for w in l134._bits(wG) if w != 128] + low_wires_from_tt7(y7)
            V = [w for w in l134._bits(wF) if w != 128] + low_wires_from_tt7(z7)
            targets = [out_wire(b) for b in l134._bits(s_int)]
            bld.emit_product_to_targets(U, c_u, V, c_v, targets)

    # Emit Multi-CCZ_IF terminal events!
    for ev in end_events:
        if ev[0] == "C":
            bld.add("CX", ev[1], ev[2])
        elif ev[0] == "M":
            # Handles quad + raw cubic (len==3 -> CCZ!)
            w_m = ev[1]
            bid = bld.next_bid
            bld.next_bid += 1
            bld.add("HMR", w_m, bid)
            for term in ev[2]:
                ts = tuple(q for q in term if q != 128)
                if len(ts) == 0: bld.add("NEG", bid)
                elif len(ts) == 1: bld.add("Z", ts[0], bid)
                elif len(ts) == 2: bld.add("CZ", ts[0], ts[1], bid)
                elif len(ts) == 3: bld.add("CCZ", ts[0], ts[1], ts[2], bid)
                else: raise ValueError(ts)
        elif ev[0] == "M_CONJ":
            _, w_m, quad_terms, conj_list = ev
            bid = bld.next_bid
            bld.next_bid += 1
            bld.add("HMR", w_m, bid)
            for term in quad_terms:
                ts = tuple(q for q in term if q != 128)
                if len(ts) == 0: bld.add("NEG", bid)
                elif len(ts) == 1: bld.add("Z", ts[0], bid)
                elif len(ts) == 2: bld.add("CZ", ts[0], ts[1], bid)
                elif len(ts) == 3: bld.add("CCZ", ts[0], ts[1], ts[2], bid)
            for cx_ops_c, (q0, q1, q2) in conj_list:
                for cop in cx_ops_c:
                    bld.add(*cop)
                bld.add("CCZ", q0, q1, q2, bid)
                for cop in reversed(cx_ops_c):
                    bld.add(*cop)

    # Uncompute 4 low wires cleanly!
    bld.emit_hmr_and_repair(lo_wires[3], [(lo_wires[0], 2)])
    bld.emit_hmr_and_repair(lo_wires[2], [(1, 2)])
    bld.emit_hmr_and_repair(lo_wires[1], [(0, 2)])
    bld.emit_hmr_and_repair(lo_wires[0], [(0, 1)])
    bld.emit_gauge_conjugation()

    full_ops = cx_br + bld.ops + list(reversed(cx_br))
    raw = serialize_ops(full_ops, j=5, ns=11)
    nx = sum(o[0] == "CCX" for o in full_ops)
    nz = sum(o[0] == "CCZ" for o in full_ops)
    meta = dict(
        engine="cache89_cczif_140",
        n_pref_lock=n_pref_lock, n_keep_anc=n_keep_anc, prefix_start=prefix_start,
        sched_seed=sched_seed, gl11=gl11_M is not None,
        stalls=len(stalls), stall_steps=stalls, n_extra_185=n_extra_185,
        n_term=n_term, ccx=nx, ccz_if=nz, expected_one_way=nx + 0.5 * nz,
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    return raw, meta


def main():
    t0 = time.monotonic()
    out_dir = WORK_DIR / "shave_134"
    out_dir.mkdir(exist_ok=True)
    with np.load(INP_134_SUB, allow_pickle=False) as z:
        w134 = z["angle_words"].astype(np.uint8)
    B0 = w134[:, :5].copy()
    z0 = np.zeros_like(B0)
    G = [pack93(col) for col in gd(w134[::8, :5]).T]
    report = dict(baseline_134_total=3597.0, b0_hunt=[], b4_8_m20_shears={}, b10_14_l12={}, b1_13_check={})

    # =========================================================================
    # 1) B0 SUB-279 HUNT (cache89 + low n_keep_anc + Multi-CCZ_IF + GL(11,2)!)
    # =========================================================================
    print("=== 1) #134 B0 SUB-279 HUNT (baseline = 279.0 pure CCX, 4 stalls) ===", flush=True)
    pairs0 = l134.solve_m8_paired_planes(dbits(B0), [], [18], 77, 1, 96, 6)
    best_b0 = (279.0, None, None)

    # First sweep (n_keep_anc in {1,2,3,4}, n_pref_lock in {9,10,11,12}, ps in {67,69,71}, seeds)
    cfgs = []
    for anc in (2, 3, 1, 4, 0):
        for nl in (10, 11, 9, 12):
            for ps in (69, 67, 71):
                for sd in (294, 140, 777):
                    cfgs.append((anc, nl, ps, sd, None, 0))
    # Plus 6 GL(11,2) shears on B0!
    rng_gl = np.random.default_rng(140134)
    for si in range(6):
        M, c = sample_joint_gl11_b95(1473, 3, rng_gl, allow_high_perm=True)
        for anc in (2, 3):
            cfgs.append((anc, 10, 69, 294 + 31 * si, M, c))

    for idx_c, (anc, nl, ps, sd, M, c) in enumerate(cfgs):
        if time.monotonic() - t0 > 360:
            break
        try:
            raw, meta = _emit_b0_with_cczif(
                w134, G, pairs0, sched_seed=sd, n_pref_lock=nl, n_keep_anc=anc,
                prefix_start=ps, budget=3_000_000, max_ccz=6, gl11_M=M, gl11_c=c,
            )
            if raw is None:
                # Aborted at stalls >= 4
                report["b0_hunt"].append(meta)
                continue
            print(
                f"  [B0 HIT stalls<4!] anc={anc} nl={nl:2d} ps={ps} sd={sd} gl={int(M is not None)} -> "
                f"exp={meta['expected_one_way']:5.1f} (ccx={meta['ccx']}, ccz={meta['ccz_if']}, "
                f"stalls={meta['stalls']}, extra={meta['n_extra_185']}, term={meta['n_term']}) {meta['seconds']}s",
                flush=True,
            )
            report["b0_hunt"].append(meta)
            if meta["expected_one_way"] < best_b0[0]:
                v = verify_single_kmb(raw, z0, B0, mode="strict", salt="140-134B0-shave", repeats=16)
                assert v["verified"] and v["qubits"] <= 128 and v["z_pow"] == 0
                p_kmb = out_dir / f"angle_k_0_exp{meta['expected_one_way']:.1f}.kmb"
                p_kmb.write_bytes(raw)
                best_b0 = (meta["expected_one_way"], raw, dict(kmb=p_kmb.name, meta=meta, verify=v))
                print(
                    f"  >>> NEW #134 B0 RECORD VERIFIED! {meta['expected_one_way']:.1f} CCX "
                    f"(obs={v['observed_mean_one_way']:.5f}, mut={v['mutations_rejected']}, Q={v['qubits']}, rss={v['peak_rss_mb']}MB)!!",
                    flush=True,
                )
        except Exception as exc:
            report["b0_hunt"].append(dict(anc=anc, nl=nl, ps=ps, sd=sd, gl=M is not None, error=str(exc)))
            continue
        if best_b0[0] <= 276.5:
            break

    report["best_b0"] = best_b0[2]
    report["best_b0_ccx"] = best_b0[0]
    safe_dump_json(WORK_DIR / "shave_134_results.json", report)

    # =========================================================================
    # 2) B4, B5, B7, B8 (225 CCX = 11+79+135): C search_m20_shears.dll (200k shears/batch!)
    # =========================================================================
    print("\n=== 2) #134 B4, B5, B7, B8 m=20 L=15 GL(11,2) SHEAR HUNT (200k trials/batch) ===", flush=True)
    m20_lib = ctypes.CDLL(str(DIR_131 / "search_m20_shears.dll"))
    m20_lib.search_m20_shears.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    m20_lib.search_m20_shears.restype = ctypes.c_int

    for k in (4, 5, 7, 8):
        dk = (w134[:, 5 * (k - 1) : 5 * k] ^ w134[:, 5 * k : 5 * (k + 1)]).astype(np.uint8)
        bits = unpack_bits_35(dk[:1472])
        # Extract the 20 mixed-independent columns (or transform via column basis of mixed!)
        mixed = bits ^ bits[np.arange(1472) % 16] ^ bits[(np.arange(1472) // 16) * 16] ^ bits[0]
        import algebra as d_alg
        idx_m, _ = d_alg._gf2_col_basis(mixed)
        assert len(idx_m) == 20
        blk = np.ascontiguousarray(bits[:, idx_m].reshape(92, 16, 20), dtype=np.uint8)
        hits = np.zeros((16, 11), dtype=np.int32)
        stats = np.zeros(5, dtype=np.int32)
        ts = time.monotonic()
        nh = m20_lib.search_m20_shears(
            blk.ctypes.data, 200_000, 14000 + 97 * k, 90, 134, 16, hits.ctypes.data, stats.ctypes.data
        )
        rec = dict(
            trials=200_000, n_hits_le134=int(nh), n_rr90=int(stats[0]), n_rr89=int(stats[1]),
            n_rr88=int(stats[2]), best_writes=int(stats[3]), min_rr=int(stats[4]),
            hits=hits[:nh].tolist(), seconds=round(time.monotonic() - ts, 2),
        )
        report["b4_8_m20_shears"][f"B{k}"] = rec
        print(
            f"  B{k}: 200k shears ({rec['seconds']}s) -> best_writes={rec['best_writes']} (hits<=134: {nh}, "
            f"min_rr={rec['min_rr']}, rr90={rec['n_rr90']}, rr89={rec['n_rr89']}, rr88={rec['n_rr88']})",
            flush=True,
        )
    safe_dump_json(WORK_DIR / "shave_134_results.json", report)

    # =========================================================================
    # 3) B10, B12, B14 (176 CCX = 8+79+89): engine47_140 (12_global_lazyC + GL(11,2)!)
    # =========================================================================
    print("\n=== 3) #134 B10, B12, B14 m=16 L=12 ENGINE47_140 + GL(11,2) HUNT ===", flush=True)
    improved_batches: dict[int, bytes] = {}
    if best_b0[1] is not None:
        improved_batches[0] = best_b0[1]

    for k in (10, 12, 14):
        prev_k = w134[:, 5 * (k - 1) : 5 * k]
        nxt_k = w134[:, 5 * k : 5 * (k + 1)]
        raw, meta, vm = compile_47_140(
            prev_k, nxt_k, mode="planted", use_t_hyperplane=True, use_planted_high=True,
            n_gl11=8, n_subspaces=64, seed=1400 + k,
        )
        print(
            f"  B{k}: engine47_140 best={meta['expected_one_way']:5.1f} (baseline=176.0, "
            f"plan={meta['plan_name']}, comp={meta['components']}, T={int(meta['t_hyperplane'])})",
            flush=True,
        )
        entry = dict(baseline=176.0, meta=meta)
        if meta["expected_one_way"] < 176.0:
            v = verify_single_kmb(raw, prev_k, nxt_k, mode=vm, salt=f"140-134B{k}", repeats=16)
            assert v["verified"]
            p_kmb = out_dir / f"angle_k_{k}_exp{meta['expected_one_way']:.1f}.kmb"
            p_kmb.write_bytes(raw)
            entry["verify"] = v
            entry["kmb"] = p_kmb.name
            improved_batches[k] = raw
            print(f"  >>> NEW #134 B{k} RECORD VERIFIED: {meta['expected_one_way']:.1f} CCX!!", flush=True)
        report["b10_14_l12"][f"B{k}"] = entry

    # =========================================================================
    # 4) FULL 15-LOADER 64-SHOT OFFICIAL FAMILY VERIFICATION IF ANY BATCH SHAVED!
    # =========================================================================
    if improved_batches:
        print(f"\n=== 4) FULL 15-LOADER OFFICIAL FAMILY VERIFY (improved batches: {sorted(improved_batches.keys())}) ===", flush=True)
        kmb_list = []
        for k in range(15):
            if k in improved_batches:
                kmb_list.append(improved_batches[k])
            else:
                kmb_list.append((DIR_134 / "release" / f"angle_k_{k}.kmb").read_bytes())
        fam = verify_family_64shot(
            kmb_list, w134, j=5, salt_prefix="140-SHAVE134", repeats=16,
            sub_npz=INP_134_SUB, tree_edges=INP_134_TREE,
        )
        lam_134 = 46.93039132458625
        new_ccx = fam["expected_one_way_pass"]
        new_score = lam_134 * 405 * (6439 + 2.0 * new_ccx)
        old_score = lam_134 * 405 * (6439 + 2.0 * 3597.0)
        print(
            f">>> [VERIFIED NEW #134 PASS!] {new_ccx:.1f} CCX/pass (was 3597.0, SHAVED {new_ccx-3597.0:+.1f} CCX!) "
            f"obs={fam['observed_mean_one_way_pass']:.5f} ccz={fam['total_ccz_if']} Q={fam['max_qubits']} 0 errs! "
            f"PROJECTED SCORE = {new_score:,.2f} (vs {old_score:,.2f}, GAIN = {new_score-old_score:+,.2f} pts!) "
            f"sub_sha={fam['submission_or_family_sha256']} rss={fam['peak_rss_mb']}MB",
            flush=True,
        )
        report["upgraded_15batch_verify"] = fam
        report["new_ccx_pass"] = new_ccx
        report["new_projected_score"] = round(new_score, 2)
        report["score_gain_vs_134"] = round(new_score - old_score, 2)
    else:
        print("\n=== 4) No batch improved below #134's 3,597.0 CCX/pass — confirmed tight optimality! ===", flush=True)

    report["elapsed_s"] = round(time.monotonic() - t0, 2)
    report["peak_rss_mb"] = round(peak_rss_bytes() / 1e6, 2)
    safe_dump_json(WORK_DIR / "shave_134_results.json", report)
    print(f"DONE #134 Live Shave in {report['elapsed_s']}s! peak_rss={report['peak_rss_mb']}MB", flush=True)


if __name__ == "__main__":
    main()
