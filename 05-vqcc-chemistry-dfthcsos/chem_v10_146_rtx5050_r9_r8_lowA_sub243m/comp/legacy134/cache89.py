# Adapted #94, symbolic gates only.
# SPDX-License-Identifier: Apache-2.0
# Modified for Astra 134. See NOTICE.
"""Astra 89. Delayed choice of phase repair anchors and prefix-constrained high products.
Adaptation of Astra 86 / Neon 77. Generate a quadratic pool while the cache is
empty, then retain only the space needed to start the terminal phase repair.
"""
import leader as l
from leader import (_bits,_pack192,_mul_basis,_add,_span,_solve,_lookup,_gf2_nullspace,
    _gf2_solve_mat,solve_m8_paired_planes,_choose_phi_184,_measure_185,_extend_quad,
    _terminal_185,_intersect_spans,_steer_call,lib,ctypes,combinations,time,np,
    InvolutionBuilder)
def compile_leader_38(
    aw: np.ndarray,
    k: int,
    G_high_185: list[int],
    Z_dead_banks: list[int] | None = None,
    d_target_list: list[int] | None = None,
    seed: int = 77,
    n_threads: int = 1,
    lock_slack: int = 21,
    n_pref_lock: int = 14,
    n_keep_anc_override: int | None = None,
    sched_seed: int | None = None,
    pairs_cached: tuple | None = None,
    verify: bool = True,
    prefix_start=None, pool=36, cut=24, budget=6000000, debug=False, hop=None, protect_late=None, stream_hops=None,
):
    t0 = time.time()
    A = aw.shape[0]; assert A == 1473
    ns, brot, J = 11, 7, 5
    if Z_dead_banks is None: Z_dead_banks = []
    next_J = aw[:, k * J : (k + 1) * J].astype(np.int64).copy()
    prev_J = np.zeros_like(next_J) if k == 0 else aw[:, (k - 1) * J : k * J].astype(np.int64).copy()
    D_J = prev_J ^ next_J

    for a in range(A):
        h = a >> 3
        for j in range(J):
            b65 = ((int(next_J[a, j]) >> 6) ^ (int(next_J[a, j]) >> 5)) & 1
            assert b65 == ((G_high_185[j] >> h) & 1), f"Bad sign-gauge at k={k} a={a} j={j}"
            if k > 0:
                d65 = ((int(D_J[a, j]) >> 6) ^ (int(D_J[a, j]) >> 5)) & 1
                assert d65 == 0

    m = 6 * J
    D_active = np.stack([(D_J[:, j] >> b) & 1 for j in range(J) for b in range(6)], axis=1).astype(np.uint8)
    if d_target_list is None: d_target_list = [18, 16]

    if pairs_cached is not None:
        pairs_raw, dt_used = pairs_cached
    else:
        pairs_raw, dt_used = solve_m8_paired_planes(D_active, Z_dead_banks, d_target_list, seed=seed + 7919 * k, n_threads=n_threads)
    W_cnt = len(pairs_raw)
    s_sched = seed if sched_seed is None else sched_seed

    H_full = 185; H_steer = 184; mask184 = (1 << 184) - 1
    base185 = {128: (1 << 185) - 1}
    for j in range(8):
        base185[3 + j] = sum((((h >> j) & 1) << h) for h in range(185))
    if k >= 1:
        for j in range(J):
            base185[ns + brot * j + 6] = G_high_185[j]
    free184 = [v & mask184 for v in base185.values()]
    n_base = len(base185)

    first_scr = ns + brot * J  # 46
    all_scr = list(range(first_scr, 128))  # 82
    lo_wires = all_scr[:4]
    hi_scr = list(all_scr[4:])  # 78
    cap_emit = n_base + len(hi_scr)  # 92 for k>=1, 87 for k==0

    all_pair_vecs = [x for (_, _, _, F, G) in pairs_raw for x in (F, G)]
    H_sub_184 = len(_span(free184 + all_pair_vecs))
    hi_min_exact = H_sub_184 - n_base
    z0_mask = 1 | sum(1 << h for h in Z_dead_banks)

    n_keep_anc = n_keep_anc_override if n_keep_anc_override is not None else (8 if k == 0 else 2)

    rng = np.random.default_rng(s_sched + 1009 * k)
    q185 = base185.copy()
    events = []
    n_high_ccx = 0

    def free_hi_wires():
        used = set(q185.keys())
        return [w for w in hi_scr if w not in used]

    def create_high(wire_a: int, wire_b: int, prod_185: int) -> int:
        nonlocal n_high_ccx
        fw = free_hi_wires(); assert fw
        t = fw[0]
        events.append(("A", t, wire_a, wire_b, prod_185))
        q185[t] = prod_185
        n_high_ccx += 1
        return t

    def release_high(protect_184: list[int]):
        live_184 = [v & mask184 for v in q185.values()]
        phi = _choose_phi_184(live_184, protect_184, free184, H_steer)
        hits = [w for w, v in q185.items() if ((v & mask184) & phi).bit_count() & 1]
        assert hits and min(hits) >= first_scr
        t = hits[0]
        for w in hits[1:]:
            q185[w] ^= q185[t]; events.append(("C", t, w))
        events.append(_measure_185(q185, t, H_full))

    events.append(("L_BUILD",))

    S_quad185 = {}
    live_quad_vecs = list(base185.values())
    for v in live_quad_vecs: _add(S_quad185, v, 0)
    b_nc = [v for w, v in base185.items() if w != 128]
    for x, y in combinations(b_nc, 2): _add(S_quad185, x & y, 0)
    anchors_184 = []

    lo_tt = [sum((((l & idx) == idx) << (l - 1)) for l in range(1, 8)) for idx in range(1, 8)]
    S_lo = {}
    for idx_m, tt in enumerate(lo_tt): _add(S_lo, tt, 1 << idx_m)
    lo_wire_for_bit = [0, 1, lo_wires[0], 2, lo_wires[1], lo_wires[2], lo_wires[3]]

    def low_wires_from_tt7(tt7: int) -> list[int]:
        anf = _solve(S_lo, tt7); assert anf is not None
        return [lo_wire_for_bit[b] for b in _bits(anf)]

    pairs_pack = [x & mask184 for (_, _, _, F, G) in pairs_raw for x in (F, G)]
    ord_arr = (ctypes.c_int * W_cnt)()
    lib.order_greedy_suf_192(
        W_cnt, len(free184), _pack192(free184), _pack192(pairs_pack),
        min(W_cnt, n_pref_lock), 12000, s_sched + 503 * k, ord_arr,
    )
    pairs = [pairs_raw[int(ord_arr[i])] for i in range(W_cnt)]
    lock_targets = [x for (_, _, _, F, G) in pairs[:n_pref_lock] for x in (F, G)]
    suf_targets_init = [x for (_, _, _, F, G) in pairs[n_pref_lock:] for x in (F, G)]
    all_targets = lock_targets + suf_targets_init

    unemitted = list(range(W_cnt))

    def try_emit_ready():
        nonlocal unemitted
        S184 = _lookup(q185, mask184)
        still = []; emitted_now = 0
        for pi in unemitted:
            s_int, y7, z7, F184, G184 = pairs[pi]
            wF = _solve(S184, F184); wG = _solve(S184, G184)
            if wF is not None and wG is not None:
                events.append(("P", wG, wF, s_int, y7, z7, F184, G184))
                emitted_now += 1
            else:
                still.append(pi)
        unemitted = still
        return emitted_now

    # Draw independent products from the public high wires. Any linear
    # combination can be erased using only CZ/Z terms over those wires.
    ws=list(base185)[1:]
    pool_values=[]
    # #94 guard against requesting a larger quadratic pool than the address prefix admits.
    assert pool<=len(_span(free184+[x&y for x,y in combinations(free184,2)]))-len(free184)
    while len(pool_values)<pool:
        a,b=[sum(1<<w for w in ws if rng.integers(2)) for _ in range(2)]
        v=_mul_basis(a,[base185.get(i,0) for i in range(128)]) & _mul_basis(b,[base185.get(i,0) for i in range(128)])
        if _solve(_lookup(q185,mask184),v&mask184) is None:
            create_high(a,b,v)
            pool_values.append(v)
    # Choose the anchor subspace *inside* the suffix. This avoids preserving
    # independent extra columns while the first few blocks are emitted.
    candidates=_intersect_spans([x&mask184 for x in pool_values],free184+[x for p in pairs[cut:] for x in p[3:]],184)
    for x in candidates:
        if len(anchors_184)==n_keep_anc:break
        p=_mul_basis(_solve(_lookup(q185,mask184),x),[q185.get(i,0) for i in range(129)])
        anchors_184.append(x)
        live_quad_vecs.append(p)
        _add(S_quad185,p)
        for u in live_quad_vecs:_add(S_quad185,p&u)
    assert len(anchors_184)==n_keep_anc
    # Fill at low cost, then capture the entire prefix as early as the
    # steering budget permits. Track the search offsets for quick replay.
    tlog={}
    try_emit_ready()
    while unemitted and len(q185)<cap_emit:
        d_cur=len(q185)
        St_lk=_lookup(q185,mask184)
        rem_lock=[v for v in lock_targets if _add(St_lk,v,0) is None]
        got=None
        if rem_lock and d_cur>=prefix_start:
            lim=budget if d_cur<=prefix_start+3 else max(100000,min(budget,1<<max(12,190-2*d_cur-len(rem_lock))))
            if hop is None or str(d_cur) in hop:
                at=lim if hop is None else -int(hop[str(d_cur)])
                got=_steer_call(H_steer,q185,rem_lock,rng,at,n_threads,z0_mask)
                if hop is not None:assert got is not None and got[3]==-at
            else:
                rng.integers(1,(1<<62)-1)
            if got:
                tlog[str(d_cur)]=got[3]
            if debug and d_cur<=prefix_start+6:print("prefix",k,d_cur,len(rem_lock),got and got[3],round(time.time()-t0,2),flush=True)
        if got is None:
            St=_lookup(q185,mask184)
            need=[v for v in all_targets if _add(St,v,0) is None]
            nw=max(1,H_sub_184-2*d_cur-3)
            got=_steer_call(H_steer,q185,need[:nw],rng,8192,n_threads,z0_mask)
            if got is None:got=_steer_call(H_steer,q185,need,rng,100000,n_threads,z0_mask)
        assert got is not None
        create_high(*got[:3])
        try_emit_ready()
    if hop is not None:assert tlog==hop
    cover={}
    for w in q185.values():_add(cover,w)
    stalls=[]
    n_stream_steers = 0
    while unemitted:
        if try_emit_ready(): continue
        S184 = _lookup(q185, mask184)
        ready_halves = []
        for pi in unemitted:
            _, _, _, F184, G184 = pairs[pi]
            hasF = _solve(S184, F184) is not None; hasG = _solve(S184, G184) is not None
            if hasF and not hasG: ready_halves.append(F184)
            elif hasG and not hasF: ready_halves.append(G184)

        live_184 = [v & mask184 for v in q185.values()]
        R_vecs = free184 + [v for pi in unemitted for v in (pairs[pi][3], pairs[pi][4])]
        keep_basis = _intersect_spans(live_184, R_vecs, H_steer)
        protect = anchors_184 + ready_halves + keep_basis
        if len(_span(protect+free184))==len(q185):stalls.append(n_stream_steers)
        if debug and n_stream_steers<12:print("str",n_stream_steers,len(unemitted),len(keep_basis),len(_span(R_vecs)),len(_span(live_184+R_vecs)),len(_span(protect+free184)),len(ready_halves),flush=True)
        if protect_late is not None:
            protect += protect_late(n_stream_steers,free184,anchors_184,live_184,R_vecs)
        release_high(protect)

        S184 = _lookup(q185, mask184)
        cur_1away = []; cur_all = []
        for pi in unemitted:
            _, _, _, F184, G184 = pairs[pi]
            hasF = _solve(S184, F184) is not None; hasG = _solve(S184, G184) is not None
            if hasF and not hasG: cur_1away.append(G184); cur_all.append(G184)
            elif hasG and not hasF: cur_1away.append(F184); cur_all.append(F184)
            elif not hasF and not hasG: cur_all.append(F184); cur_all.append(G184)

        got = None
        if stream_hops is not None:
            # Astra 134. Revisit the successful Gray iteration, recomputing
            # both product controls and the solve against the current basis.
            it = stream_hops[n_stream_steers]
            got = _steer_call(H_steer,q185,[(cur_1away or cur_all)[0]],rng,-it,n_threads,z0_mask)
            assert got is not None and got[3]==it
        elif cur_1away:
            got = _steer_call(H_steer, q185, [cur_1away[0]], rng, 2_000_000 if k >= 1 else 16_000_000, n_threads, z0_mask)
            if got is None and len(cur_1away) > 1:
                got = _steer_call(H_steer, q185, cur_1away[:min(4, len(cur_1away))], rng, 8_000_000, n_threads, z0_mask)
            if got is None:
                got = _steer_call(H_steer, q185, cur_1away, rng, 16_000_000, n_threads, z0_mask)
        if got is None:
            got = _steer_call(H_steer, q185, [cur_all[0]], rng, 2_000_000 if k >= 1 else 16_000_000, n_threads, z0_mask)
            if got is None and len(cur_all) > 1:
                got = _steer_call(H_steer, q185, cur_all[:min(6, len(cur_all))], rng, 16_000_000, n_threads, z0_mask)
            if got is None:
                got = _steer_call(H_steer, q185, cur_all, rng, 32_000_000, n_threads, z0_mask)
        assert got is not None
        if n_stream_steers in stalls and len(cover)==n_high_ccx+n_base:
            # At the first unavoidable turnover we can concurrently resolve
            # the high value at the last legal address.
            for attempt in range(20):
                if _solve(cover,got[2]) is None:break
                nxt=_steer_call(H_steer,q185,[got[2]&mask184],rng,200000,1,z0_mask)
                if nxt is not None:got=nxt
        create_high(got[0],got[1],got[2])
        _add(cover,got[2])
        n_stream_steers += 1
        try_emit_ready()

    all_hist_185 = list(base185.values()) + [ev[4] for ev in events if ev[0] == "A"]
    S_hist185 = {}
    for idx_h, v185 in enumerate(all_hist_185): _add(S_hist185, v185, 1 << idx_h)

    q_sim = base185.copy(); p_replay = []
    for ev in events:
        op = ev[0]
        if op == "A": q_sim[ev[1]] = ev[4]
        elif op == "C": q_sim[ev[2]] ^= q_sim[ev[1]]
        elif op == "M": del q_sim[ev[1]]
        elif op == "P":
            _, wG, wF, s_int, y7, z7, _, _ = ev
            valG_185 = 0
            for w in _bits(wG): valG_185 ^= q_sim[w]
            valF_185 = 0
            for w in _bits(wF): valF_185 ^= q_sim[w]
            p_replay.append((s_int, y7, z7, valG_185, valF_185))

    res_1473 = [0] * m
    for b in range(m):
        v = 0
        for a in np.flatnonzero(D_active[:, b]): v |= 1 << int(a)
        res_1473[b] = v
    for s_int, y7, z7, valG_185, valF_185 in p_replay:
        y8 = y7 << 1; z8 = z7 << 1
        c00 = y8 & z8; c01 = y8 & (z8 ^ 255); c10 = (y8 ^ 255) & z8; c11 = (y8 ^ 255) & (z8 ^ 255)
        p_vec = 0
        for h in range(184):
            gb = (valG_185 >> h) & 1; fb = (valF_185 >> h) & 1
            byte = (c11 if fb else c10) if gb else (c01 if fb else c00)
            p_vec |= byte << (8 * h)
        if ((valG_185 >> 184) & 1) and ((valF_185 >> 184) & 1): p_vec |= 1 << 1472
        for b in _bits(s_int): res_1473[b] ^= p_vec

    n_out_high = 35 if k == 0 else 30
    high_targets_185 = []; low_targets_7 = [0] * 30
    for b in range(30):
        r = res_1473[b]; h185 = 0
        for h in range(185):
            if (r >> (8 * h)) & 1: h185 |= 1 << h
        rem = r
        for h in range(184):
            if (h185 >> h) & 1: rem ^= 255 << (8 * h)
        if (h185 >> 184) & 1: rem ^= 1 << 1472
        l_byte = rem & 255; assert (l_byte & 1) == 0
        for h in range(184): assert ((rem >> (8 * h)) & 255) == l_byte
        assert ((rem >> 1472) & 1) == 0
        high_targets_185.append(h185); low_targets_7[b] = l_byte >> 1
    if k == 0:
        for j in range(J): high_targets_185.append(G_high_185[j])

    n_extra_185 = 0
    while any(_solve(S_hist185, ht) is None for ht in high_targets_185):
        assert n_extra_185 < 40, f"Too many extra 185 completions ({n_extra_185})!"
        missing_hts = [ht for ht in high_targets_185 if _solve(S_hist185, ht) is None]
        # Compute how many distinct dimensions outside S_hist185 are needed by missing_hts
        St_need = S_hist185.copy()
        for ht in missing_hts:
            _add(St_need, ht, 0)
        dim_needed = len(St_need) - len(S_hist185)
        dim_rem_full = H_full - len(S_hist185)

        if len(q185) >= cap_emit:
            release_high(anchors_184)
        all_w = [w for w in q185 if w != 128]
        S_qcur = _lookup(q185)
        found = None
        if dim_needed < dim_rem_full and len(S_hist185) >= 150:
            # Steer directly into span(S_hist185 + missing_hts) over H=185 (or 184 if bit 184 already covered)!
            # Use steer_192_mt on H=185 with W=S_hist185? No, steer_192_mt needs live q185!
            # Actually fast random check hitting St_need first:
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
                for w in _bits(wa): vx ^= q185[w]
                vy = 0
                for w in _bits(wb): vy ^= q185[w]
                p185 = vx & vy
                if _solve(S_qcur, p185) is not None: continue
                if _solve(S_hist185, p185) is None and _solve(St_need, p185) is not None:
                    found = (wa, wb, p185); break
        if found is None:
            # Fast random new direction outside S_hist185 (0-overhead when dim_needed == dim_rem_full!)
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
                for w in _bits(wa): vx ^= q185[w]
                vy = 0
                for w in _bits(wb): vy ^= q185[w]
                p185 = vx & vy
                if _solve(S_qcur, p185) is not None: continue
                if _solve(S_hist185, p185) is None:
                    found = (wa, wb, p185); break
        assert found is not None, "Failed to find extra 185 pure-high completion!"
        create_high(found[0], found[1], found[2])
        _add(S_hist185, found[2], 1 << len(all_hist_185))
        all_hist_185.append(found[2])
        n_extra_185 += 1

    n_term = 0
    end_events = _terminal_185(base185, q185, H_full)
    while end_events is None:
        assert n_term < 12
        release_high(anchors_184)
        S185_cur = _lookup(q185)
        src_pool = [v for v in live_quad_vecs if v != base185[128] and _solve(S185_cur, v) is not None]
        if len(src_pool) < 2: src_pool = [q185[w] for w in base185 if w != 128]
        n_src = len(src_pool); best_g = -1; found = None
        for _ in range(200):
            mx = int(rng.integers(1, 1 << min(n_src, 30))); my = int(rng.integers(1, 1 << min(n_src, 30)))
            if mx == my: continue
            vx = _mul_basis(mx, src_pool); vy = _mul_basis(my, src_pool); p185 = vx & vy
            if _solve(S185_cur, p185) is not None: continue
            St = S_quad185.copy(); g = int(_add(St, p185, 0) is None)
            for u in live_quad_vecs:
                if u != base185[128] and _add(St, p185 & u, 0) is None: g += 1
            if g > best_g:
                wa = _solve(S185_cur, vx); wb = _solve(S185_cur, vy)
                best_g = g; found = (wa, wb, p185)
        assert found is not None
        create_high(found[0], found[1], found[2])
        p185 = found[2]; anchors_184.append(p185 & mask184); _add(S_quad185, p185, 0)
        for u in live_quad_vecs:
            if u != base185[128]: _add(S_quad185, p185 & u, 0)
        live_quad_vecs.append(p185)
        _add(S_hist185, p185, 1 << len(all_hist_185)); all_hist_185.append(p185)
        n_term += 1; end_events = _terminal_185(base185, q185, H_full)

    high_fan = [0] * len(all_hist_185)
    for b in range(n_out_high):
        sol = _solve(S_hist185, high_targets_185[b]); assert sol is not None
        for idx_h in _bits(sol): high_fan[idx_h] |= 1 << b
    low_fan = [0] * 7
    for b in range(30):
        anf = _solve(S_lo, low_targets_7[b]); assert anf is not None
        for idx_m in _bits(anf): low_fan[idx_m] |= 1 << b

    def out_wire(b: int) -> int:
        if b < 30: return ns + brot * (b // 6) + (b % 6)
        return ns + brot * (b - 30) + 6

    bld = InvolutionBuilder(ns, brot, J)
    bld.emit_gauge_conjugation()
    for idx_b, w_wire in enumerate(base185.keys()):
        for b in _bits(high_fan[idx_b]):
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
                for b in _bits(low_fan[idx_m]): bld.add("CX", lw, out_wire(b))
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
        elif op == "P":
            _, wG, wF, s_int, y7, z7, _, _ = ev
            c_u = 1 if (wG >> 128) & 1 else 0; c_v = 1 if (wF >> 128) & 1 else 0
            U = [w for w in _bits(wG) if w != 128] + low_wires_from_tt7(y7)
            V = [w for w in _bits(wF) if w != 128] + low_wires_from_tt7(z7)
            targets = [out_wire(b) for b in _bits(s_int)]
            bld.emit_product_fanout_inplace(U, c_u, V, c_v, targets)

    assert pos_hist == len(all_hist_185)
    for ev in end_events:
        if ev[0] == "C": bld.add("CX", ev[1], ev[2])
        elif ev[0] == "M": bld.emit_hmr_and_repair(ev[1], ev[2])

    bld.emit_hmr_and_repair(lo_wires[3], [(lo_wires[0], 2)])
    bld.emit_hmr_and_repair(lo_wires[2], [(1, 2)])
    bld.emit_hmr_and_repair(lo_wires[1], [(0, 2)])
    bld.emit_hmr_and_repair(lo_wires[0], [(0, 1)])
    bld.emit_gauge_conjugation()

    ops = bld.ops
    stats = {
        "k": k, "mode": "3+8 projected anchors", "locks":tlog,"stalls":stalls, "W": W_cnt, "d_target": dt_used, "lo": 4,
        "hi": n_high_ccx, "hi_min_exact": hi_min_exact, "hi_ovh": n_high_ccx - hi_min_exact,
        "n_stream_steers": n_stream_steers, "n_extra_185": n_extra_185, "n_term": n_term,
        "ccx": bld.ccx_count, "hmr": bld.next_bit, "n_gates": len(bld.ops),
        "elapsed_s": round(time.time() - t0, 2),
    }
    return ops, stats


