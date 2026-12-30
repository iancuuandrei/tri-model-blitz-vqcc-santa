# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 True cache89-Pool + Multi-CCZ_IF Surgical Strike on #134 B0 (279 -> <279 CCX!).

Exact #134 B0 anatomy (from #134 `b0_131.py` + `cache89.py`):
  - `cache89` builds a `pool=27` quadratic pool and intersects it with `pairs[cut:]` so the
    `n_keep_anc` anchors live INSIDE `R_vecs` (0 extra protect dimensions!).
  - With `n_pref_lock=10`, at streaming step 0 `dim(R_vecs) = 9 + 2*(96-10) = 181 -> keep_basis = 84`
    (`3` dead wires out of 87), causing `stalls = [0, 1, 2, 3]` -> `high = 175 + 4 = 179` -> `279.0` CCX!
  - Increasing `n_pref_lock` to `11` (`5` dead wires!) or `12` (`7` dead wires!) cuts initial stalls
    from `4` to `0..2`, AND upgrading `_terminal_185` to `#136`'s `combo_hmr_multi_cczif` (0.5 CCX/CCZ_IF)
    lets us close the terminal HMR WITHOUT needing 4 rolling quadratics or +2 terminal bridges!
"""
from __future__ import annotations

import ctypes
import os
import sys
import time
from itertools import combinations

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

import leader as l134
from columns93 import dbits, gd, pack as pack93
from stream38_cczif import combo_hmr_multi_cczif
from verify140 import serialize_ops, verify_family_64shot, verify_single_kmb


def run_b0_pool_cczif(
    aw: np.ndarray,
    G_high_185: list[int],
    pairs_cached: tuple,
    *,
    sched_seed: int = 294,
    n_pref_lock: int = 11,
    n_keep_anc: int = 4,
    prefix_start: int = 67,
    pool: int = 27,
    cut: int = 18,
    budget: int = 12_000_000,
    max_ccz: int = 6,
    abort_stalls: int = 4,
):
    t0 = time.monotonic()
    ns, brot, J = 11, 7, 5
    D_J = aw[:, :5].astype(np.int64)
    m = 30
    D_active = np.stack([(D_J[:, j] >> b) & 1 for j in range(J) for b in range(6)], axis=1).astype(np.uint8)
    pairs_raw, _ = pairs_cached
    W_cnt = len(pairs_raw)

    H_full, H_steer = 185, 184
    mask184 = (1 << 184) - 1
    base185 = {128: (1 << 185) - 1}
    for j in range(8):
        base185[3 + j] = sum((((h >> j) & 1) << h) for h in range(185))
    free184 = [v & mask184 for v in base185.values()]
    n_base = len(base185)  # 9

    first_scr = 46
    all_scr = list(range(first_scr, 128))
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

    lo_tt = [sum((((l & idx) == idx) << (l - 1)) for l in range(1, 8)) for idx in range(1, 8)]
    S_lo = {}
    for idx_m, tt in enumerate(lo_tt):
        l134._add(S_lo, tt, 1 << idx_m)
    lo_wire_for_bit = [0, 1, lo_wires[0], 2, lo_wires[1], lo_wires[2], lo_wires[3]]

    def low_wires_from_tt7(tt7):
        anf = l134._solve(S_lo, tt7)
        assert anf is not None
        return [lo_wire_for_bit[b] for b in l134._bits(anf)]

    # Exact cache89 ordering!
    pairs_pack = [x & mask184 for (_, _, _, F, G) in pairs_raw for x in (F, G)]
    ord_arr = (ctypes.c_int * W_cnt)()
    l134.lib.order_greedy_suf_192(
        W_cnt, len(free184), l134._pack192(free184), l134._pack192(pairs_pack),
        min(W_cnt, n_pref_lock), 12000, sched_seed, ord_arr,
    )
    pairs = [pairs_raw[int(ord_arr[i])] for i in range(W_cnt)]
    lock_targets = [x for (_, _, _, F, G) in pairs[:n_pref_lock] for x in (F, G)]
    all_targets = [x for (_, _, _, F, G) in pairs for x in (F, G)]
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

    # Exact cache89 quadratic pool + suffix-intersecting anchors!
    ws = list(base185)[1:]
    pool_values = []
    while len(pool_values) < pool:
        a, b = [sum(1 << w for w in ws if rng.integers(2)) for _ in range(2)]
        v = l134._mul_basis(a, [base185.get(i, 0) for i in range(128)]) & l134._mul_basis(
            b, [base185.get(i, 0) for i in range(128)]
        )
        if l134._solve(l134._lookup(q185, mask184), v & mask184) is None:
            create_high(a, b, v)
            pool_values.append(v)

    S_quad185 = {}
    live_quad_vecs = list(base185.values())
    for v in live_quad_vecs:
        l134._add(S_quad185, v, 0)
    b_nc = [v for w, v in base185.items() if w != 128]
    for x, y in combinations(b_nc, 2):
        l134._add(S_quad185, x & y, 0)
    anchors_184 = []
    cands = l134._intersect_spans(
        [x & mask184 for x in pool_values],
        free184 + [x for p in pairs[cut:] for x in p[3:]],
        184,
    )
    for x in cands:
        if len(anchors_184) == n_keep_anc:
            break
        p = l134._mul_basis(l134._solve(l134._lookup(q185, mask184), x), [q185.get(i, 0) for i in range(129)])
        anchors_184.append(x)
        live_quad_vecs.append(p)
        l134._add(S_quad185, p)
        for u in live_quad_vecs:
            l134._add(S_quad185, p & u)
    if len(anchors_184) < n_keep_anc:
        return None, dict(error=f"only {len(anchors_184)} anchors in suffix", seconds=round(time.monotonic() - t0, 2))

    # Exact cache89 prefix lock loop!
    try_emit_ready()
    while unemitted and len(q185) < cap_emit:
        d_cur = len(q185)
        St_lk = l134._lookup(q185, mask184)
        rem_lock = [v for v in lock_targets if l134._add(St_lk, v, 0) is None]
        got = None
        if rem_lock and d_cur >= prefix_start:
            lim = budget if d_cur <= prefix_start + 3 else max(100_000, min(budget, 1 << max(12, 190 - 2 * d_cur - len(rem_lock))))
            got = l134._steer_call(H_steer, q185, rem_lock, rng, lim, 1, z0_mask)
        if got is None:
            St = l134._lookup(q185, mask184)
            need = [v for v in all_targets if l134._add(St, v, 0) is None]
            nw = max(1, H_sub_184 - 2 * d_cur - 3)
            got = l134._steer_call(H_steer, q185, need[:nw], rng, 8192, 1, z0_mask)
            if got is None:
                got = l134._steer_call(H_steer, q185, need, rng, 100_000, 1, z0_mask)
        assert got is not None
        create_high(*got[:3])
        try_emit_ready()

    emitted_pref = W_cnt - len(unemitted)
    cover = {}
    for w_v in q185.values():
        l134._add(cover, w_v)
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
            if len(stalls) >= abort_stalls:
                return None, dict(
                    aborted_stalls=len(stalls), emitted_pref=emitted_pref,
                    n_pref_lock=n_pref_lock, n_keep_anc=n_keep_anc, prefix_start=prefix_start,
                    seconds=round(time.monotonic() - t0, 2),
                )
        release_high(protect)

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
            got = l134._steer_call(H_steer, q185, [cur_1away[0]], rng, 8_000_000, 1, z0_mask)
            if got is None and len(cur_1away) > 1:
                got = l134._steer_call(H_steer, q185, cur_1away[: min(4, len(cur_1away))], rng, 8_000_000, 1, z0_mask)
            if got is None:
                got = l134._steer_call(H_steer, q185, cur_1away, rng, 16_000_000, 1, z0_mask)
        if got is None:
            got = l134._steer_call(H_steer, q185, [cur_all[0]], rng, 8_000_000, 1, z0_mask)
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
        create_high(got[0], got[1], got[2])
        l134._add(cover, got[2])
        n_stream_steers += 1
        try_emit_ready()

    # Exact high/low residue & 185-bit completion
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
        for a in np.flatnonzero(D_active[:, b]):
            v |= 1 << int(a)
        res_1473[b] = v
    for s_int, y7, z7, valG_185, valF_185 in p_replay:
        y8, z8 = y7 << 1, z7 << 1
        c00, c01, c10, c11 = y8 & z8, y8 & (z8 ^ 255), (y8 ^ 255) & z8, (y8 ^ 255) & (z8 ^ 255)
        p_vec = 0
        for h in range(184):
            gb = (valG_185 >> h) & 1
            fb = (valF_185 >> h) & 1
            byte = (c11 if fb else c10) if gb else (c01 if fb else c00)
            p_vec |= byte << (8 * h)
        if ((valG_185 >> 184) & 1) and ((valF_185 >> 184) & 1):
            p_vec |= 1 << 1472
        for b in l134._bits(s_int):
            res_1473[b] ^= p_vec

    high_targets_185 = []
    low_targets_7 = [0] * 30
    for b in range(30):
        r = res_1473[b]
        h185 = 0
        for h in range(185):
            if (r >> (8 * h)) & 1:
                h185 |= 1 << h
        rem = r
        for h in range(184):
            if (h185 >> h) & 1:
                rem ^= 255 << (8 * h)
        if (h185 >> 184) & 1:
            rem ^= 1 << 1472
        l_byte = rem & 255
        high_targets_185.append(h185)
        low_targets_7[b] = l_byte >> 1
    for j in range(J):
        high_targets_185.append(G_high_185[j])

    n_extra_185 = 0
    while any(l134._solve(S_hist185, ht) is None for ht in high_targets_185):
        if len(q185) >= cap_emit:
            release_high(anchors_184)
        all_w = [w for w in q185 if w != 128]
        S_qcur = l134._lookup(q185)
        found = None
        for _ in range(4000):
            wa = sum(1 << w for w in all_w if int(rng.integers(0, 2)))
            wb = sum(1 << w for w in all_w if int(rng.integers(0, 2)))
            if wa == 0 or wb == 0 or wa == wb:
                continue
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

    # Upgrade terminal cleanup to Multi-CCZ_IF!
    best_term = None
    for br in range(8):
        end0 = combo_hmr_multi_cczif(base185, q185, H_full, max_ccz=0, try_conjugated=False, seed=sched_seed + 37 * br)
        if end0 is not None:
            if best_term is None or float(br) < best_term[0]:
                best_term = (float(br), list(events), dict(q185), list(all_hist_185), dict(S_hist185), n_high_ccx, end0, br, 0)
            break
        endc = combo_hmr_multi_cczif(base185, q185, H_full, max_ccz=max_ccz, try_conjugated=True, conj_tries=160, seed=sched_seed + 37 * br)
        if endc is not None:
            n_ccz = sum(
                sum(1 for t in ev[2] if len(t) == 3)
                if ev[0] == "M" else (len(ev[3]) if ev[0] == "M_CONJ" else 0)
                for ev in endc
            )
            if best_term is None or br + 0.5 * n_ccz < best_term[0]:
                best_term = (br + 0.5 * n_ccz, list(events), dict(q185), list(all_hist_185), dict(S_hist185), n_high_ccx, endc, br, n_ccz)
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
        best_g, found = -1, None
        for _ in range(200):
            mx = int(rng.integers(1, 1 << min(n_src, 30)))
            my = int(rng.integers(1, 1 << min(n_src, 30)))
            if mx == my:
                continue
            vx = l134._mul_basis(mx, src_pool)
            vy = l134._mul_basis(my, src_pool)
            p185 = vx & vy
            if l134._solve(S185_cur, p185) is not None:
                continue
            St = S_quad185.copy()
            g = int(l134._add(St, p185, 0) is None)
            for u in live_quad_vecs:
                if u != base185[128] and l134._add(St, p185 & u, 0) is None:
                    g += 1
            if g > best_g:
                best_g = g
                found = (l134._solve(S185_cur, vx), l134._solve(S185_cur, vy), p185)
        assert found is not None
        create_high(*found)
        p185 = found[2]
        anchors_184.append(p185 & mask184)
        l134._add(S_quad185, p185, 0)
        for u in live_quad_vecs:
            if u != base185[128]:
                l134._add(S_quad185, p185 & u, 0)
        live_quad_vecs.append(p185)
        l134._add(S_hist185, p185, 1 << len(all_hist_185))
        all_hist_185.append(p185)

    assert best_term is not None
    _, events, _, all_hist_185, S_hist185, n_high_ccx, end_events, n_term, n_ccz_est = best_term

    # Emit exact Kickmix circuit!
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

    def out_wire(b: int) -> int:
        if b < 30:
            return ns + brot * (b // 6) + (b % 6)
        return ns + brot * (b - 30) + 6

    bld = l134.InvolutionBuilder(ns, brot, J)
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
            _, t_w, z_terms = ev
            bld.add("HMR", t_w)
            for term in z_terms:
                if term == (128,): bld.add_if("Z", t_w, 0)
                elif len(term) == 1: bld.add_if("Z", t_w, term[0])
                elif len(term) == 2: bld.add_if("CZ", t_w, term[0], term[1])
        elif op == "P":
            _, wG, wF, s_int, y7, z7, _, _ = ev
            cG = 1 if (wG >> 128) & 1 else 0
            cF = 1 if (wF >> 128) & 1 else 0
            u_list = [w for w in l134._bits(wG) if w != 128] + low_wires_from_tt7(z7)
            v_list = [w for w in l134._bits(wF) if w != 128] + low_wires_from_tt7(y7)
            bld.emit_product_to_outputs(u_list, cG, v_list, cF, [out_wire(b) for b in l134._bits(s_int)])

    # Uncompute 4 low wires
    bld.add("HMR", lo_wires[3]); bld.add_if("CZ", lo_wires[3], lo_wires[0], 2)
    bld.add("HMR", lo_wires[2]); bld.add_if("CZ", lo_wires[2], 1, 2)
    bld.add("HMR", lo_wires[1]); bld.add_if("CZ", lo_wires[1], 0, 2)
    bld.add("HMR", lo_wires[0]); bld.add_if("CZ", lo_wires[0], 0, 1)

    # Emit Multi-CCZ_IF terminal events
    for ev in end_events:
        if ev[0] == "C":
            bld.add("CX", ev[1], ev[2])
        elif ev[0] == "M":
            _, t_w, terms = ev
            bld.add("HMR", t_w)
            for term in terms:
                clean = tuple(q for q in term if q != 128)
                if len(clean) == 0: bld.add_if("Z", t_w, 0)
                elif len(clean) == 1: bld.add_if("Z", t_w, clean[0])
                elif len(clean) == 2: bld.add_if("CZ", t_w, clean[0], clean[1])
                elif len(clean) == 3: bld.add_if("CCZ", t_w, clean[0], clean[1], clean[2])
                else: raise ValueError(f"Unsupported degree {len(clean)}")
        elif ev[0] == "M_CONJ":
            _, t_w, conj_cx, terms, _ = ev
            for c_q, dst_q in conj_cx: bld.add("CX", c_q, dst_q)
            bld.add("HMR", t_w)
            for term in terms:
                clean = tuple(q for q in term if q != 128)
                if len(clean) == 0: bld.add_if("Z", t_w, 0)
                elif len(clean) == 1: bld.add_if("Z", t_w, clean[0])
                elif len(clean) == 2: bld.add_if("CZ", t_w, clean[0], clean[1])
                elif len(clean) == 3: bld.add_if("CCZ", t_w, clean[0], clean[1], clean[2])
            for c_q, dst_q in reversed(conj_cx): bld.add("CX", c_q, dst_q)

    bld.emit_gauge_conjugation()
    ops = bld.ops
    raw = serialize_ops(ops, j=5, ns=11)
    nx = sum(o[0] == "CCX" for o in ops)
    nz = sum(o[0] == "CCZ" for o in ops)
    return raw, dict(
        sched_seed=sched_seed, n_pref_lock=n_pref_lock, n_keep_anc=n_keep_anc,
        prefix_start=prefix_start, pool=pool, cut=cut,
        emitted_pref=emitted_pref, stalls=len(stalls), stall_idx=stalls,
        n_extra_185=n_extra_185, n_term=n_term,
        lo=4, hi=n_high_ccx, W=W_cnt, ccx=nx, ccz_if=nz, expected_one_way=nx + 0.5 * nz,
        seconds=round(time.monotonic() - t0, 2), peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )


def main():
    t0 = time.monotonic()
    out_dir = WORK_DIR / "shave_134"
    out_dir.mkdir(exist_ok=True)
    with np.load(INP_134_SUB, allow_pickle=False) as z:
        w134 = z["angle_words"].astype(np.uint8)
    B0 = w134[:, :5].copy()
    z0 = np.zeros_like(B0)
    G = [pack93(col) for col in gd(w134[::8, :5]).T]
    pairs0 = l134.solve_m8_paired_planes(dbits(B0), [], [18], 77, 1, 96, 6)

    cfgs = [
        # (seed, nl, anc, ps, pool, cut)
        (294, 11, 5, 67, 27, 18),
        (294, 11, 4, 67, 27, 18),
        (294, 12, 5, 66, 27, 18),
        (294, 12, 4, 66, 27, 18),
        (140, 11, 5, 67, 27, 18),
        (140, 12, 5, 66, 27, 18),
        (777, 11, 5, 67, 27, 18),
        (777, 12, 4, 66, 27, 18),
        (294, 11, 3, 68, 27, 18),
        (294, 12, 3, 67, 27, 18),
        (294, 10, 4, 69, 27, 18),
        (140, 11, 4, 68, 24, 18),
    ]
    best = (279.0, None, None)
    trials = []
    for sd, nl, anc, ps, pool, cut in cfgs:
        if time.monotonic() - t0 > 240 or best[0] <= 276.0:
            break
        raw, meta = run_b0_pool_cczif(
            w134, G, pairs0, sched_seed=sd, n_pref_lock=nl, n_keep_anc=anc,
            prefix_start=ps, pool=pool, cut=cut, budget=10_000_000, max_ccz=6, abort_stalls=4,
        )
        trials.append(meta)
        if raw is None:
            print(f"  sd={sd} nl={nl} anc={anc} ps={ps} -> MISS ({meta})", flush=True)
            continue
        print(
            f"  >>> HIT! sd={sd} nl={nl} anc={anc} ps={ps} -> exp={meta['expected_one_way']:5.1f} "
            f"(ccx={meta['ccx']}, ccz={meta['ccz_if']}, stalls={meta['stalls']}, extra={meta['n_extra_185']}, "
            f"term={meta['n_term']}, pref={meta['emitted_pref']}) [{meta['seconds']}s]",
            flush=True,
        )
        if meta["expected_one_way"] < best[0]:
            v = verify_single_kmb(raw, z0, B0, mode="strict", salt=f"140-B0-pool-{sd}-{nl}", repeats=16)
            assert v["verified"] and v["qubits"] <= 128 and v["z_pow"] == 0
            p_kmb = out_dir / f"angle_k_0_exp{meta['expected_one_way']:.1f}.kmb"
            p_kmb.write_bytes(raw)
            best = (meta["expected_one_way"], raw, dict(kmb=p_kmb.name, meta=meta, verify=v))
            print(
                f"  *** NEW #134 B0 RECORD VERIFIED! {meta['expected_one_way']:.1f} CCX "
                f"(obs={v['observed_mean_one_way']:.5f}, mut={v['mutations_rejected']}, Q={v['qubits']}, rss={v['peak_rss_mb']}MB) ***",
                flush=True,
            )

    fam = None
    if best[1] is not None:
        (out_dir / "angle_k_0.kmb").write_bytes(best[1])
        kmb_list = [best[1]] + [(DIR_134 / "release" / f"angle_k_{k}.kmb").read_bytes() for k in range(1, 15)]
        fam = verify_family_64shot(
            kmb_list, w134, j=5, salt_prefix="140-NEW134", repeats=16,
            sub_npz=INP_134_SUB, tree_edges=INP_134_TREE,
        )
        lam_134 = 46.93039132458625
        new_ccx = fam["expected_one_way_pass"]
        new_score = lam_134 * 405 * (6439 + 2.0 * new_ccx)
        old_score = lam_134 * 405 * (6439 + 2.0 * 3597.0)
        print(
            f"\n*** FULL 15-LOADER 64-SHOT OFFICIAL VERIFIED NEW #134 RECORD! ***\n"
            f"  PASS  : {new_ccx:.1f} CCX/pass (was 3,597.0, SHAVED {new_ccx-3597.0:+.1f} CCX at 0.000 mHa!)\n"
            f"  OBS   : {fam['observed_mean_one_way_pass']:.5f}, CCZ_IF={fam['total_ccz_if']}, Q={fam['max_qubits']}, 0 errs!\n"
            f"  SCORE : {new_score:,.2f} (vs {old_score:,.2f}, GAIN = {new_score-old_score:+,.2f} pts!)\n"
            f"  SUB_SHA: {fam['submission_or_family_sha256']}\n"
            f"  RSS   : {fam['peak_rss_mb']} MB",
            flush=True,
        )

    out = dict(
        baseline_b0=279.0,
        baseline_total_ccx=3597.0,
        best_b0_ccx=best[0],
        new_total_ccx=round(3597.0 - 279.0 + best[0], 2),
        shaved_ccx=round(best[0] - 279.0, 2),
        best_b0=best[2],
        upgraded_15batch_verify=fam,
        trials=trials,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    safe_dump_json(WORK_DIR / "shave_134_b0_pool_cczif_results.json", out)
    print(f"DONE B0 Pool+CCZ_IF Strike in {out['elapsed_s']}s! best={best[0]:.1f} rss={out['peak_rss_mb']}MB", flush=True)


if __name__ == "__main__":
    main()
