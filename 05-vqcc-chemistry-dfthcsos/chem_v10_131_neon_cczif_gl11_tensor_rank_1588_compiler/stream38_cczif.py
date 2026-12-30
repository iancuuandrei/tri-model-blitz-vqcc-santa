# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #131 Track 1A: 3|8 Streaming Compiler with UNRESTRICTED Multi-CCZ_IF
Terminal/Eviction Engine + 0-CCX GL(11,2) Shears + Sign-Anchor Borrowing.

Supports A in [1025..2048] (including A=1473, A=1501, A=1588, and FIRST-EVER A=1714!).
"""
from __future__ import annotations

import itertools
import time
import numpy as np

from guard131 import DIR_121, setup_apache_paths, peak_rss_bytes
setup_apache_paths()

import compile_table as d
import engines as eng112
import window as w
from native import Emit, Lin, broadcast, dot, each, pack
from gl11_shears import apply_affine_vec, rotate_table, sample_bt_shear, synthesize_affine_ops
from verify131 import serialize_ops, signok


def synthesize_linear_to_wires(target_masks: list[int], wire_pool: list[int]) -> tuple[list[tuple], tuple[int, ...]] | None:
    """Given 3 linearly independent bitmasks U1, U2, U3 over wire_pool (excluding 128),
    synthesize pure CX ops on wire_pool so 3 distinct qubits (a, b, c) hold (U1, U2, U3),
    plus optional X gates if bit 128 (constant 1) is set in any Ui!
    Wait: applying C before CCZ(a,b,c) and C^{-1} after applies (-1)^{b * U1 * U2 * U3}!
    """
    ONE = 1 << 128
    # Strip constant bit 128 separately
    consts = [bool(u & ONE) for u in target_masks]
    lin = [u & (ONE - 1) for u in target_masks]
    if any(v == 0 for v in lin):
        return None
    # Verify linear independence of lin[0], lin[1], lin[2]
    piv = {}
    for v in lin:
        x = v
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                piv[p] = x
                break
        else:
            return None  # linearly dependent!

    # Pick 3 distinct pivot qubits a, b, c that can carry lin[0], lin[1], lin[2]:
    # Reduce 3xN matrix via row operations? Simpler: pick a in lin[0] \ span?
    # Better: find 3 distinct qubits (q0, q1, q2) such that the 3x3 submatrix of (lin[0], lin[1], lin[2])
    # on columns (q0, q1, q2) is invertible over GF(2)!
    supp = sorted({q for v in lin for q in each(v)})
    # Greedy column selection for 3x3 full rank
    chosen_cols = []
    col_vecs = []
    for q in supp:
        cv = sum(((lin[r] >> q) & 1) << r for r in range(3))
        if cv == 0:
            continue
        # Check linear independence among 3-bit column vectors
        x = cv
        for b in col_vecs:
            if (x ^ b) < x:
                x ^= b
        if x:
            chosen_cols.append(q)
            col_vecs.append(x)
            col_vecs.sort(reverse=True)
            if len(chosen_cols) == 3:
                break
    if len(chosen_cols) != 3:
        return None
    q0, q1, q2 = chosen_cols

    # Now build exact CX circuit on `supp` mapping q_r -> lin[r] (for r=0,1,2) while leaving
    # the 3x3 action invertible!
    # Step 1: Invert the 3x3 matrix M3[r, c] = (lin[r] >> chosen_cols[c]) & 1 over GF(2)
    # Using CX among (q0, q1, q2) so after Step 1, the 3 wires hold M3 @ [q0, q1, q2]^T,
    # and Step 2 XORs the remaining qubits (outside chosen_cols) directly into q0, q1, q2!
    # Check order! If we FIRST apply Step 1 (CX among q0, q1, q2) so q_r holds sum_c M3[r,c] q_c,
    # and THEN XOR every other qubit u not in chosen_cols with (lin[r] >> u) & 1 into q_r,
    # then q_r holds (sum_c M3[r,c] q_c) ^ (sum_{u not in chosen} lin[r]_u u) == lin[r]!!
    M3 = np.array([[(lin[r] >> chosen_cols[c]) & 1 for c in range(3)] for r in range(3)], dtype=np.uint8)
    # Synthesize M3 on indices 0,1,2 using row elimination (exact same proof as gl11_shears!)
    A = M3.copy()
    rev_ops = []

    def rxor(src, dst):
        A[dst] ^= A[src]
        rev_ops.append(("CX", chosen_cols[src], chosen_cols[dst]))

    def rswap(i, j):
        if i == j:
            return
        rxor(i, j)
        rxor(j, i)
        rxor(i, j)

    for col in range(3):
        piv_r = next(r for r in range(col, 3) if A[r, col])
        if piv_r != col:
            rswap(col, piv_r)
        for r in range(3):
            if r != col and A[r, col]:
                rxor(col, r)
    ops = list(reversed(rev_ops))
    chosen_set = set(chosen_cols)
    for r in range(3):
        for u in each(lin[r]):
            if u not in chosen_set:
                ops.append(("CX", u, chosen_cols[r]))
        if consts[r]:
            ops.append(("X", chosen_cols[r]))

    # Fast exact symbolic sanity check on the 3 wires!
    expr = {q: 1 << q for q in supp}
    cbit = {q: 0 for q in supp}
    for op in ops:
        if op[0] == "CX":
            expr[op[2]] ^= expr[op[1]]
            cbit[op[2]] ^= cbit[op[1]]
        else:
            cbit[op[1]] ^= 1
    for r in range(3):
        assert expr[chosen_cols[r]] == lin[r] and bool(cbit[chosen_cols[r]]) == consts[r]
    return ops, (q0, q1, q2)


def combo_hmr_multi_cczif(
    base_state: dict[int, int],
    full_state: dict[int, int],
    max_rank: int,
    max_ccz: int = 32,
    try_conjugated: bool = True,
    conj_tries: int = 600,
    seed: int = 131,
) -> list[tuple] | None:
    """Unrestricted Multi-CCZ_IF combo-HMR uncomputation schedule!

    Extends quadratic combo_hmr_schedule with:
      1) 0-CCX quadratic phase repair (NEG/Z/CZ) whenever possible
      2) 0.5-CCX single raw cubic CCZ_IF (live[u] & live[v] & live[t])
      3) 0.5-CCX single conjugated cubic CCZ_IF (U1 & U2 & U3 via free CX/X bracket!)
      4) Multi-CCZ_IF raw cubic linear combination (minimum-weight k cubics = 0.5*k CCX)
    Returns list of events:
      ("C", src, dst)
      ("M", wire, quad_and_raw_cubic_terms)
      ("M_CONJ", wire, quad_terms, [(cx_ops, (q0, q1, q2)), ...])
    """
    live = base_state.copy()
    q = full_state.copy()
    pending = [w for w in q if w not in base_state]
    if not pending:
        return []

    S: dict[int, tuple[int, int]] = {}
    terms: list[tuple] = []
    for w_i in live:
        d._extend_quad_basis(S, terms, live, w_i, max_rank)

    shift = max(8192, max_rank + 128)
    mask_terms = (1 << shift) - 1
    cx_events: list[tuple] = []
    hmr_events: list[tuple] = []
    ccz_used = 0
    rng = np.random.default_rng(seed)

    while pending:
        R = S.copy()
        hit_w = None
        hit_tag = None
        for w_i in pending:
            res = d._add(R, q[w_i], 1 << (shift + w_i))
            if res is not None:
                hit_w = w_i
                hit_tag = res
                break

        if hit_w is not None:
            # 0-CCX quadratic HMR!
            cx_mask = (hit_tag >> shift) ^ (1 << hit_w)
            for j in each(cx_mask):
                q[hit_w] ^= q[j]
                cx_events.append(("C", j, hit_w))
            live[hit_w] = q[hit_w]
            pending.remove(hit_w)
            repair_mask = hit_tag & mask_terms
            hmr_events.append(("M", hit_w, [terms[idx] for idx in each(repair_mask)]))
            d._extend_quad_basis(S, terms, live, hit_w, max_rank)
            continue

        # No 0-CCX quadratic step exists! Try CCZ_IF cubic steps!
        if ccz_used >= max_ccz:
            return None

        live_nonconst = [j for j in live if j != 128]
        # Tier A: Single raw cubic live[u] & live[v] & live[t] (0.5 CCX!)
        found_raw = None
        for u, v, t in itertools.combinations(live_nonconst, 3):
            code = d._solve(R, live[u] & live[v] & live[t])
            if code is not None and (code >> shift):
                found_raw = (code, [(u, v, t)])
                break

        if found_raw is not None:
            code, extra_cubics = found_raw
            w_i = next(each(code >> shift))
            for j in each((code >> shift) ^ (1 << w_i)):
                q[w_i] ^= q[j]
                cx_events.append(("C", j, w_i))
            live[w_i] = q[w_i]
            pending.remove(w_i)
            repair_mask = code & mask_terms
            hmr_events.append(("M", w_i, [terms[idx] for idx in each(repair_mask)] + extra_cubics))
            ccz_used += len(extra_cubics)
            d._extend_quad_basis(S, terms, live, w_i, max_rank)
            continue

        # Tier B: Single conjugated cubic U1 & U2 & U3 (0.5 CCX via CX/X bracket!)
        found_conj = None
        if try_conjugated and len(live_nonconst) >= 3:
            nl = len(live_nonconst)
            l_vals = [live[j] for j in live_nonconst]
            l_bits = [1 << j for j in live_nonconst]
            for _ in range(conj_tries):
                # Sample 3 random linear combinations over live_nonconst
                ms = [int(rng.integers(1, 1 << min(nl, 28))) for _ in range(3)]
                if nl > 28:
                    # Pick 3 random sparse combos across all live_nonconst
                    us = []
                    u_masks = []
                    for _k in range(3):
                        k_sz = int(rng.integers(1, min(6, nl) + 1))
                        idxs = rng.choice(nl, size=k_sz, replace=False)
                        val = 0
                        wm = 0
                        for idx in idxs:
                            val ^= l_vals[int(idx)]
                            wm ^= l_bits[int(idx)]
                        us.append(val)
                        u_masks.append(wm)
                else:
                    us = [dot(m, l_vals) for m in ms]
                    u_masks = [dot(m, l_bits) for m in ms]
                prod = us[0] & us[1] & us[2]
                code = d._solve(R, prod)
                if code is not None and (code >> shift):
                    syn = synthesize_linear_to_wires(u_masks, live_nonconst)
                    if syn is not None:
                        found_conj = (code, syn)
                        break

        if found_conj is not None:
            code, (c_ops, triple_q) = found_conj
            w_i = next(each(code >> shift))
            for j in each((code >> shift) ^ (1 << w_i)):
                q[w_i] ^= q[j]
                cx_events.append(("C", j, w_i))
            live[w_i] = q[w_i]
            pending.remove(w_i)
            repair_mask = code & mask_terms
            hmr_events.append(("M_CONJ", w_i, [terms[idx] for idx in each(repair_mask)], [(c_ops, triple_q)]))
            ccz_used += 1
            d._extend_quad_basis(S, terms, live, w_i, max_rank)
            continue

        # Tier C: Multi-CCZ_IF (only accept k <= 2 cubics per wire = <= 1.0 CCX, since a
        # quadratic bridge costs 1.0 CCX; never waste k >= 3 cubics on one wire!)
        Rc = R.copy()
        cubics: list[tuple[int, int, int]] = []
        c_shift = shift + 256
        hit_multi = None
        for u, v, t in itertools.combinations(live_nonconst, 3):
            if len(cubics) >= 256:
                break
            tag_c = 1 << (c_shift + len(cubics))
            res = d._add(Rc, live[u] & live[v] & live[t], tag_c)
            if res is not None:
                p_bits = (res >> shift) & ((1 << 256) - 1)
                if p_bits:
                    c_bits = (res ^ tag_c) >> c_shift
                    k_cub = c_bits.bit_count() + 1
                    if k_cub <= 2 and ccz_used + k_cub <= max_ccz:
                        used_cubs = [cubics[ci] for ci in each(c_bits)] + [(u, v, t)]
                        hit_multi = (res, used_cubs)
                        break
            else:
                cubics.append((u, v, t))

        if hit_multi is not None:
            res, used_cubs = hit_multi
            p_bits = (res >> shift) & ((1 << 256) - 1)
            w_i = next(each(p_bits))
            for j in each(p_bits ^ (1 << w_i)):
                q[w_i] ^= q[j]
                cx_events.append(("C", j, w_i))
            live[w_i] = q[w_i]
            pending.remove(w_i)
            repair_mask = res & mask_terms
            hmr_events.append(("M", w_i, [terms[idx] for idx in each(repair_mask)] + used_cubs))
            ccz_used += len(used_cubs)
            d._extend_quad_basis(S, terms, live, w_i, max_rank)
            continue

        return None

    return cx_events + hmr_events[::-1]


def emit_hmr_events(e: Emit, events: list[tuple]) -> None:
    """Emit standard and conjugated multi-CCZ_IF HMR events into Emit instance e."""
    for ev in events:
        if ev[0] == "C":
            e.ops.append(("CX", ev[1], ev[2]))
        elif ev[0] == "M":
            e.measure(ev[1], [tuple(q for q in z if q != 128) for z in ev[2]])
        elif ev[0] == "M_CONJ":
            q_w, quad_terms, conj_list = ev[1], ev[2], ev[3]
            assert q_w >= 46 and q_w not in e.free
            e.free.add(q_w)
            b_id = e.nb
            e.ops.append(("HMR", q_w, b_id))
            for t in quad_terms:
                tt = tuple(x for x in t if x != 128)
                assert q_w not in tt
                e.ops.append((("NEG", "Z", "CZ", "CCZ")[len(tt)], *tt, b_id))
            for c_ops, (a, b, c) in conj_list:
                e.ops.extend(c_ops)
                e.ops.append(("CCZ", a, b, c, b_id))
                e.ops.extend(reversed(c_ops))
            e.nb += 1
        else:
            raise ValueError(ev[0])


def compile_38_cczif(
    delta: np.ndarray,
    *,
    mode: str = "strict",        # "strict" | "sign_low" | "sign_high"
    borrow_count: int | None = None,
    nanchor: int = 3,
    seed: int = 112,
    speed: float = 2.0,
    nseeds_plane: int = 3,
    cap: int = 18,
    locksize: int = 11,
    max_ccz: int = 24,
    terminal: bool = False,
    carriers: dict[int, int] | None = None,
    gl11_M: np.ndarray | None = None,
    gl11_c: int = 0,
    override_pairs=None,
    wide_gap: int | None = None,
    trace: bool = False,
) -> tuple[bytes, dict]:
    """3|8 streaming compiler with unrestricted Multi-CCZ_IF terminal cleanup,
    0-CCX GL(11,2) selection shear conjugation, and optional sign-anchor borrowing!
    """
    t0 = time.monotonic()
    A = len(delta)
    assert delta.shape[1] == 5

    # Optional 0-CCX GL(11,2) rotation
    cx_bracket = []
    if gl11_M is not None:
        cx_bracket = synthesize_affine_ops(gl11_M, gl11_c)
        delta_work, _ = rotate_table(delta, gl11_M, gl11_c)
    else:
        delta_work = delta.copy()

    # Sign-borrowing setup: expose bit6 ^ bit5 == 0 on borrowed word registers
    borrow_low = (4 if borrow_count is None else borrow_count) if mode == "sign_low" else 0
    borrow_high = (5 if borrow_count is None else borrow_count) if mode == "sign_high" else 0
    n_flips = max(borrow_low, borrow_high)
    flips = []
    if mode in ("sign_low", "sign_high") and n_flips > 0:
        assert signok(delta_work) and carriers is None
        flips = [("CX", 16 + 7 * k, 17 + 7 * k) for k in range(n_flips)]
        delta_work = delta_work.copy()
        delta_work[:, :n_flips] ^= (delta_work[:, :n_flips] & 32) << 1

    X, fan, high, low = eng112.tensor(delta_work, 8)
    H = len(X)
    original_rank = len(fan)
    extra = []
    if original_rank < 30:
        from fold112 import folded
        X, fan, extra = folded(delta_work)

    if override_pairs is not None:
        sd, plan, groups = override_pairs(X, fan, seed)
    else:
        sd, plan, groups = eng112.choose_groups(X, fan, seed, nseeds_plane)
    groups[-1].extend(extra)

    e = Emit()
    e.ops.extend(flips)
    base = eng112.basehi(H, 3)
    if carriers:
        base.update(carriers)

    T = None
    if terminal:
        from fold112 import extend38
        groups, T = extend38(delta_work, base, groups)

    live = base.copy()
    rng = np.random.default_rng(seed)
    birth = []
    pure = Lin()
    stack = []
    sign_high_nodes = []

    def record(t):
        if pure.add(live[t], 1 << len(birth)):
            birth.append((len(e.ops), t))

    for t in live:
        record(t)

    # If sign_high: compute 5 quadratic high anchors directly in the 5 borrowed sign qubits!
    # They act as 5 EXTRA protected base wires for BOTH streaming AND combo_hmr_multi_cczif!
    if borrow_high:
        # Pick 5 quadratic products of q3..q10 (or T-compatible if terminal)
        q_pairs = [(3, 4), (3, 5), (4, 5), (6, 7), (8, 9)]
        for k_s, (qa, qb) in enumerate(q_pairs[:borrow_high]):
            qt = 17 + 7 * k_s
            val = live[qa] & live[qb]
            e.gate(1 << qa, 1 << qb, 1 << qt, "sign_compute")
            live[qt] = val
            base[qt] = val
            record(qt)
            sign_high_nodes.append((qt, qa, qb))

    protected = list(base.values())
    anchors = []
    slots = []
    ll = Lin((x, 1 << j) for j, x in enumerate([85, 102, 120]))

    def addlow(n):
        while len(stack) < n:
            a, b, z = plan[len(stack)]
            a, b = dot(a, [1, 2, 4] + slots), dot(b, [1, 2, 4] + slots)
            if len(stack) < borrow_low:
                t = 17 + 7 * len(stack)
                e.gate(a, b, 1 << t, "low_borrow")
            else:
                t = e.scratch(a, b, "low")
            stack.append((t, a, b))
            slots.append(1 << t)
            assert ll.add(z, 1 << t)

    steps = 0
    twos = 0

    def new(goals, bud):
        nonlocal steps, twos
        steps += 1
        if steps > 300:
            raise ValueError("steer budget exceeded")
        p = d._steer_cut_call(H, live, goals, rng, bud, 1) if bud else None
        if p is None:
            p = d._coset_2and_call(H, live, goals[:1], rng, max_tries=64)
            if p is None:
                raise ValueError("coset 2-AND failed")
            twos += 1
        t = e.alloc()
        eng112.record_product(e, live, p, t, "high")
        record(t)

    def release(keep):
        phi = d._choose_release_phi(list(live.values()), keep, protected, H)
        hit = [t for t, x in live.items() if (x & phi).bit_count() % 2]
        t = hit[0]
        assert t >= 46
        for i in hit[1:]:
            live[i] ^= live[t]
            e.ops.append(("CX", t, i))
        ev = d._measure_single_quad(live, t, H)
        assert ev
        e.measure(t, [tuple(q for q in z if q != 128) for z in ev[2]])

    def writes(pending):
        B = d._lookup(live)
        left = []
        for o, a, b, x, y in pending:
            u = d._solve(B, x)
            v = d._solve(B, y)
            if u is None or v is None:
                left.append((o, a, b, x, y))
                continue
            e.gate(u ^ ll.solve(b), v ^ ll.solve(a), o << 11, "writes")
            w.accumulate(high, x & y, o)
            w.accumulate(low, (a & b) << 1, o)
        return left

    def directions(g):
        return [z for r in g for z in r[3:]]

    def need(targets):
        S = d._span(live.values())
        return [v for v in targets if d._add(S, v) is None]

    def budget(k):
        gap = H + 2 - 2 * len(live) - k
        if speed >= 4 and gap <= cap:
            return min(1 << 20, max(512, int(speed * (2 ** max(0, gap + 1)))))
        return 0 if gap > cap else min(1 << 18, max(128, int(speed * (2 ** max(0, gap + 1)))))

    addlow(2)
    allpairs = sum(groups, [])
    # Initial quadratic starters: skip pairs already created in sign_high_nodes
    used_q_pairs = {(qa, qb) for _, qa, qb in sign_high_nodes}
    avail_q_pairs = [qp for qp in itertools.combinations(range(3, 11), 2) if qp not in used_q_pairs]
    initial_quads = min(len(avail_q_pairs), 22 if borrow_high else (23 if T is not None else 27))
    lock = allpairs[: min(locksize, len(groups[0]))]

    q_idx = 0
    while e.free:
        dim = len(live)
        goals = need(directions(allpairs) + ([] if T is not None else high))
        if not goals:
            break
        prefix = need(directions(lock))
        if q_idx < initial_quads:
            if T is None:
                u, v = avail_q_pairs[q_idx]
                z = live[u] & live[v]
                pair = (1 << u, 1 << v, z)
            else:
                S = d._span(live.values())
                for _ in range(4096):
                    u, v = [int(rng.integers(1, 256)) << 3 for _ in range(2)]
                    z = dot(u, live) & dot(v, live)
                    if ((z & T).bit_count() & 1) == (z >> (H - 1)) and d._solve(S, z) is None:
                        break
                else:
                    raise ValueError("terminal anchors")
                pair = (u, v, z)
            q_idx += 1
            t = e.alloc()
            eng112.record_product(e, live, pair, t, "high")
            record(t)
            anchors.append(z)
            steps += 1
            if q_idx == initial_quads:
                if nanchor == 0:
                    anchors = []
                else:
                    tail = protected + directions(
                        allpairs[max(16, len(allpairs) - (H - len(base)) // 2 + 6, len(groups[0])) :]
                    )
                    keep = d._intersect_spans(anchors, tail, H)
                    anchors = (
                        (keep + anchors)[:nanchor]
                        if len(keep) >= nanchor
                        else [v for v, _ in d._span(keep + anchors).values()][:nanchor]
                    )
        else:
            threshold = min(cap, 14) if dim >= max(40, H // 2 - 24) else 5
            if speed >= 4 and dim >= 79 and cap >= 17:
                threshold = 17
            count = min(len(goals), max(1, len(prefix), H + 2 - 2 * dim - threshold))
            p = d._steer_cut_call(H, live, goals[:count], rng, 262144 if threshold > 14 else 65536, 1)
            if p is None:
                p = d._steer_cut_call(H, live, goals, rng, 16384, 1)
            if p is None:
                # For H=215 when dim is near 80 and count=len(goals) still has gap>17, use coset 2-AND fallback
                p = d._coset_2and_call(H, live, goals[:1], rng, max_tries=64)
                if p is None:
                    raise ValueError(("prefix", dim, len(goals), count))
                twos += 1
            t = e.alloc()
            eng112.record_product(e, live, p, t, "high")
            record(t)
            steps += 1

    if trace:
        print(f"  [3|8] H={H} mode={mode} nanchor={nanchor} prefix_done dim={len(live)} twos={twos}", flush=True)

    for idx, group in enumerate(groups):
        remaining = sum(groups[idx + 1 :], [])

        def keep_for(g):
            return d._intersect_spans(list(live.values()), protected + directions(g), H)

        if idx:
            if not e.free:
                release(anchors + keep_for(group + remaining))
            addlow(idx + 2)
        todo = writes(group)
        while todo:
            keep = keep_for(todo + remaining)
            dead = len(live) - len(d._span(keep + anchors))
            # Minimum missing directions needed in commit so 1-AND steering keeps gap <= wide_gap!
            min_need = max(2, H + 2 - 2 * len(live) - wide_gap) if wide_gap is not None else 2
            quota = max(dead, min_need) if (idx or dead >= 2 or wide_gap is not None) else min(18, len(need(directions(todo))))
            # Never exceed available scratch capacity minus anchors & base!
            max_quota = max(2, len(live) - len(d._span(protected + anchors)) - 4)
            quota = min(quota, max_quota)
            commit = []
            S = d._span(live.values())
            # Order todo by fewest missing dims first when wide_gap active so commit fires early!
            cand_todo = todo
            if wide_gap is not None:
                def _mc(p):
                    U = S.copy()
                    return int(d._add(U, p[3]) is None) + int(d._add(U, p[4]) is None)
                cand_todo = sorted(todo, key=_mc)
            for p in cand_todo:
                U = S.copy()
                for z in p[3:]:
                    d._add(U, z)
                if len(U) - len(live) <= quota:
                    commit.append(p)
                    S = U
            if not commit:
                commit = [cand_todo[0]]
            issued = commit.copy()
            while commit:
                # Sliding-window commit refill: if wide_gap active and commit's pending drops below
                # min_need while remaining pairs in todo can safely fit without overflowing capacity,
                # pull in more pairs from todo so 1-AND steering stays active!
                if wide_gap is not None:
                    pending_now = need(directions(commit))
                    want_p = max(2, H + 2 - 2 * len(live) - wide_gap)
                    if len(pending_now) < want_p:
                        S_com = d._span(protected + anchors + directions(commit))
                        cap_com = len(live) - 4
                        unissued = [p for p in todo if p not in issued]
                        for p in unissued:
                            U = S_com.copy()
                            for z in p[3:]:
                                d._add(U, z)
                            if len(U) <= cap_com:
                                commit.append(p)
                                issued.append(p)
                                S_com = U
                                if len(need(directions(commit))) >= want_p:
                                    break
                pending = need(directions(commit))
                if not pending:
                    break
                keep = keep_for(todo + remaining)
                available = len(live) - len(d._span(keep + anchors))
                candidate = None
                if available >= 4 and not e.free and len(pending) <= 8:
                    cost = budget(len(pending))
                    if cost:
                        p = d._steer_cut_call(H, live, pending, rng, cost * 2, 1)
                        if p:
                            S = d._span(live.values())
                            for i_p, x_p in enumerate(pending):
                                d._add(S, x_p, 1 << i_p)
                            residue = p[2] ^ dot(d._solve(S, p[2]), pending)
                            u, v = dot(p[0], live), dot(p[1], live)
                            release(keep + anchors + [residue, u, v])
                            B = d._lookup(live)
                            candidate = (d._solve(B, u), d._solve(B, v), p[2])
                if candidate:
                    t = e.alloc()
                    eng112.record_product(e, live, candidate, t, "high")
                    record(t)
                    steps += 1
                else:
                    if not e.free:
                        release(keep_for(commit) + anchors + keep)
                    targets = need(directions(commit))
                    new(targets, budget(len(targets)))
                commit = writes(commit)
            todo = [p for p in todo if p not in issued]
            todo = writes(todo)

    assert e.stats["writes"] <= len(allpairs)
    for i, x in enumerate(low):
        e.lin(ll.solve((x ^ (255 if x & 1 else 0)) >> 1), 1 << i)
    for t, a, b in reversed(stack):
        if t < 46:
            e.gate(a, b, 1 << t, "return_borrow")
        else:
            e.undo(t, a, b)

    if T is not None:
        assert all((x & T).bit_count() % 2 == (x >> (H - 1)) for x in high)
    while any(pure.reduce(x)[0] for x in high):
        if not e.free:
            release(anchors)
        missing = [x for x in high if pure.reduce(x)[0]]
        new(missing, budget(len(missing)))

    # MULTI-CCZ_IF TERMINAL CLEANUP!
    # At each bridge count, try 0-CCZ first, then cheap multi-CCZ_IF (max_ccz <= 8, k<=2 per wire)!
    # Remember: 1 bridge costs 1.0 CCX, so a multi-CCZ_IF solution saving bridges ALWAYS wins if ccz <= 2*saved_bridges!
    end = None
    best_term = None  # (cost = bridge_it + 0.5*ccz, ops_snapshot, free_snapshot, stats_snapshot, end_events)
    for bridge_it in range(16):
        # First check 0-CCZ quadratic schedule (instant!)
        end0 = combo_hmr_multi_cczif(base, live, H, max_ccz=0, try_conjugated=False, seed=seed + 37 * bridge_it)
        if end0 is not None:
            cost0 = float(bridge_it)
            if best_term is None or cost0 < best_term[0]:
                best_term = (cost0, list(e.ops), set(e.free), dict(e.stats), end0)
            break  # Adding more bridges can only raise cost above bridge_it!
        # Next try cheap multi-CCZ_IF (up to 6 CCZ = 3.0 CCX!)
        if max_ccz > 0:
            endc = combo_hmr_multi_cczif(
                base, live, H, max_ccz=min(max_ccz, 8), try_conjugated=True, conj_tries=120, seed=seed + 37 * bridge_it
            )
            if endc is not None:
                n_ccz = sum(
                    sum(1 for t in ev[2] if len(t) == 3) if ev[0] == "M" else (len(ev[3]) if ev[0] == "M_CONJ" else 0)
                    for ev in endc
                )
                costc = bridge_it + 0.5 * n_ccz
                if best_term is None or costc < best_term[0]:
                    best_term = (costc, list(e.ops), set(e.free), dict(e.stats), endc)
                if n_ccz <= 1:
                    break  # Cannot beat bridge_it + 0.5 by adding +1 bridge!
        if best_term is not None and bridge_it + 1 >= best_term[0]:
            break
        if not e.free:
            release(anchors)
        known = protected[1:] + anchors
        B = d._lookup(live)
        assert all(d._solve(B, x) is not None for x in known)
        for _ in range(512):
            u, v = [dot(int(rng.integers(1, 1 << len(known))), known) for _ in range(2)]
            z = u & v
            if d._solve(B, z) is None:
                break
        else:
            break
        t = e.alloc()
        eng112.record_product(e, live, (d._solve(B, u), d._solve(B, v), z), t, "terminal")
        anchors.append(z)

    if best_term is None:
        raise ValueError("no terminal schedule found")
    _, e.ops, e.free, e.stats, end = best_term
    emit_hmr_events(e, end)

    # Broadcast pure-high corrections at wire birth times
    adds = {}
    for i, x in enumerate(high):
        for j in each(pure.solve(x)):
            adds[j] = adds.get(j, 0) ^ (1 << i)
    for j in sorted(adds, reverse=True):
        pos, q_w = birth[j]
        e.ops[pos:pos] = broadcast(1 << q_w, adds[j])

    # Uncompute sign_high anchors at 0 CCX via scratch-swap + HMR + CZ_IF!
    # (qt holds qa & qb, q_tmp is |0>; CX(qt,q_tmp); CX(q_tmp,qt) moves qa & qb to scratch
    # qubit q_tmp >= 46 and zeros qt, then e.undo(q_tmp, qa, qb) HMR-clears q_tmp at 0 CCX!)
    for qt, qa, qb in reversed(sign_high_nodes):
        q_tmp = e.alloc()
        e.ops.extend([("CX", qt, q_tmp), ("CX", q_tmp, qt)])
        e.undo(q_tmp, 1 << qa, 1 << qb)
    e.ops.extend(flips)
    assert len(e.free) == 82, f"Expected 82 free scratch wires, got {len(e.free)}"

    full_ops = cx_bracket + e.ops + list(reversed(cx_bracket))
    raw = serialize_ops(full_ops, j=5, ns=11)
    nx = sum(o[0] == "CCX" for o in full_ops)
    nz = sum(o[0] == "CCZ" for o in full_ops)
    meta = dict(
        engine="stream38_cczif",
        A=A,
        H=H,
        mode=mode,
        nanchor=nanchor,
        seed=seed,
        plane_seed=sd,
        rank=original_rank,
        groups=list(map(len, groups)),
        components=dict(e.stats),
        ccx=nx,
        ccz_if=nz,
        expected_one_way=nx + 0.5 * nz,
        two_ands=twos,
        terminal_bridges=e.stats.get("terminal", 0),
        bracket_cx_x=len(cx_bracket),
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    return raw, meta
