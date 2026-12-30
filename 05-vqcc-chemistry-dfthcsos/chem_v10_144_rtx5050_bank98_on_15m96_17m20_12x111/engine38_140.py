# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 Flagship 3|8 Compiler Engine (engine38_140.py) for B=95 / B=111 / B=127 & General A.

Unifies and upgrades #136 `engine38_v10` + `smash_sub295_g0trim` + #134 `leader.dll` beam L=7 solver:
  1) Removes the hardcoded dt<=16 cap: unlocks dt=18 (96 writes!) across A in {1311, 1406, 1408, 1473, 1501}
     via `eng112.planes(goal=18)` + fallback to `leader.dll`'s `solve_pairs_beam_l7_gen(dt=18)`!
  2) Generalized 0-CCX Exact Quadratic T-Hyperplane Lift (`H_eff = H - 1`) with automatic feasibility check
     (active on A=1473 rem8=1, A=1501 rem8=5, A=1588 rem8=4; clean full-H on A=1408 rem8=0, A=1406, A=1311).
  3) `g0`-Trim (moving overflow pairs from groups[0] -> front of groups[1] at 0 extra low CCX) + priority-sorted
     commit + Multi-CCZ_IF terminal cleanup + 0-CCX Joint High-Bank & Low-Bit GL(11,2) bijections!
  4) Full support for ALL four modes: `sign` (zero-carrier), `strict` (universal 35-bit, e.g. #134 B0!),
     `zero_mask` (up to 10 borrowed zeros), and `planted` (planted pure-high controls, e.g. #134 B1..B13!).
"""
from __future__ import annotations

import ctypes
import itertools
import time

import numpy as np

from guard140 import DIR_131, peak_rss_bytes, setup_apache_paths

setup_apache_paths()
import compile_table as d
import engines as eng112
import window as w
from gl11_shears import rotate_table, synthesize_affine_ops
from native import Emit, Lin, broadcast, dot, each, pack
from stream38_cczif import combo_hmr_multi_cczif, emit_hmr_events
from t_hyperplane_140 import (
    detect_invariant_controls,
    pack_bits_35,
    sample_joint_gl11_b95,
    solve_exact_terminal_lift,
    synthesize_word_basis_transform,
    unpack_bits_35,
)
from verify140 import serialize_ops

_BEAM_LIB = None


def _get_beam_lib():
    global _BEAM_LIB
    if _BEAM_LIB is None:
        lib = ctypes.CDLL(str(__import__("guard143").NATIVE_100 / "leader.dll"))
        lib.solve_pairs_beam_l7_gen.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
        ]
        lib.solve_pairs_beam_l7_gen.restype = ctypes.c_int
        _BEAM_LIB = lib
    return _BEAM_LIB


def _beam_pairs_l7(X: np.ndarray, fan: list[int], dt: int, seed: int, beam: int = 128, restarts: int = 6):
    """Call leader.dll's beam L=7 paired-plane solver for dt=18 (96 writes on m=30)."""
    H, L, m = X.shape
    assert L == 7
    M = X[1:].reshape(H - 1, 7 * m)
    phi0 = d._gf2_nullspace(M)
    d_phi = len(phi0)
    if dt > d_phi or (7 * m - dt) % 2:
        return None
    phi_7 = np.zeros((d_phi, 7), dtype=np.uint64)
    wts = np.uint64(1) << np.arange(m, dtype=np.uint64)
    for l in range(7):
        phi_7[:, l] = (phi0[:, l * m : (l + 1) * m].astype(np.uint64) @ wts).astype(np.uint64)
    phi_c = np.ascontiguousarray(phi_7, dtype=np.uint64)
    out_s = np.zeros(256, dtype=np.uint64)
    out_y = np.zeros(256, dtype=np.uint32)
    out_z = np.zeros(256, dtype=np.uint32)
    out_qlo = np.zeros(32, dtype=np.uint64)
    out_qhi = np.zeros(32, dtype=np.uint64)
    npairs = ctypes.c_int(0)
    lib = _get_beam_lib()
    ok = lib.solve_pairs_beam_l7_gen(
        m, d_phi, dt, beam,
        phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        seed + 1000 * dt, restarts, 1,
        out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_qlo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        out_qhi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.byref(npairs),
    )
    if not ok:
        return None
    n = int(npairs.value)
    s_arr = out_s[:n].astype(int)
    y_arr = out_y[:n].astype(int)
    z_arr = out_z[:n].astype(int)
    cols = eng112.matrix(np.repeat(s_arr, 2), m)
    coords = eng112.matrix(np.column_stack((y_arr, z_arr)).ravel(), 7)
    B = (coords[:, None, :] * cols[None, :, :]).reshape(7 * m, -1)
    G = d._gf2_solve_mat(B, M.T)
    assert G is not None and np.array_equal((B @ G) & 1, M.T)
    return [
        (dot(int(sv), fan), int(av), int(bv), pack(G[2 * i]) << 1, pack(G[2 * i + 1]) << 1)
        for i, (sv, av, bv) in enumerate(zip(s_arr, y_arr, z_arr))
    ]


def choose_groups_140(
    X: np.ndarray,
    fan: list[int],
    seed: int,
    nseeds: int = 24,
    use_beam_dt18: bool = True,
    beam_width: int = 96,
    beam_restarts: int = 4,
):
    """Deep plane-group search unlocking dt=18 (96 writes) across A <= 1501 while keeping RSS low."""
    H, _, m = X.shape
    d_phi = 7 * m - (H - 1)
    goal = min(18 if m >= 30 else 15, max(2, d_phi))

    best = None

    def _eval_pairs(pairs, sd_tag):
        nonlocal best
        for key, plan in eng112.LOW:
            a, b, c = [], [], []
            t = key | {x ^ plan[2][2] for x in key}
            for p in pairs:
                (a if p[1] in key and p[2] in key else b if p[1] in t and p[2] in t else c).append(p)
            score = (len(pairs), len(c) + (10 if len(a) < 6 else 0), -min(len(a), 16))
            if best is None or score < best[0]:
                best = (score, sd_tag, plan, [a, b, c])

    # Fast plane84 search across seeds (low RAM, ~50 MB!)
    for sd in range(seed, seed + nseeds):
        try:
            pairs = eng112.planes(X[:, 1:], fan, sd, goal, 1, 6)
            _eval_pairs(pairs, sd)
        except Exception:
            continue

    # If m==30 and d_phi >= 26 (e.g. A=1473) and plane84 did not achieve 96 writes (dt=18), try low-RAM beam solver!
    # (For d_phi <= 24 like A=1501, dt=18 is past the phase transition so skip beam to save ~8s & 60MB RSS.)
    if use_beam_dt18 and m == 30 and d_phi >= 26 and (best is None or best[0][0] > 96):
        bp = _beam_pairs_l7(X[:, 1:], fan, 18, seed, beam=beam_width, restarts=beam_restarts)
        if bp is not None:
            _eval_pairs(bp, -1)

    assert best is not None
    return best[1:]


def compile_38_140(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "auto",              # "auto" | "sign" | "strict" | "zero_mask" | "planted"
    borrow_count: int | None = None,
    use_t_hyperplane: bool = True,
    g0_cap: int = 6,
    locksize: int | None = None,
    iq: int | None = None,
    nanchor: int = 5,
    cap: int = 22,
    speed: float = 8.0,
    seed: int = 140,
    nseeds_plane: int = 24,
    use_beam_dt18: bool = True,
    max_ccz: int = 8,
    gl11_M: np.ndarray | None = None,
    gl11_c: int = 0,
) -> tuple[bytes, dict, str]:
    """Flagship V10-140 3|8 compiler with g0-trim, dt=18 beam, T-hyperplane, GL(11,2), and Multi-CCZ_IF."""
    t0 = time.monotonic()
    A, j = prev.shape
    assert j == 5
    delta = (prev ^ nxt).astype(np.uint8)
    det = detect_invariant_controls(prev, nxt, low_bits=3)

    zero_masks: list[int] = []
    planted_masks: list[int] = []
    planted_vecs: list[int] = []

    if mode == "strict":
        vmode = "strict"
    elif mode == "sign":
        assert det["is_zero_carrier"]
        k_use = 5 if borrow_count is None else min(5, borrow_count)
        zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(k_use)]
        vmode = "sign"
    elif mode == "zero_mask":
        k_use = len(det["invariant_zero_masks"]) if borrow_count is None else min(len(det["invariant_zero_masks"]), borrow_count)
        zero_masks = det["invariant_zero_masks"][:k_use]
        vmode = "zero_mask" if len(zero_masks) > 5 else ("sign" if det["is_zero_carrier"] else "strict")
    elif mode == "planted":
        if det["is_zero_carrier"]:
            zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
        planted_masks = det["planted_high_masks"]
        planted_vecs = det["planted_high_vecs"]
        vmode = "trajectory" if planted_masks else ("sign" if det["is_zero_carrier"] else "strict")
    else:  # auto
        if det["planted_high_masks"]:
            if det["is_zero_carrier"]:
                zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
            planted_masks = det["planted_high_masks"]
            planted_vecs = det["planted_high_vecs"]
            vmode = "trajectory"
        elif len(det["invariant_zero_masks"]) > 5 and not np.any(prev):
            k_use = min(10, len(det["invariant_zero_masks"]))
            zero_masks = det["invariant_zero_masks"][:k_use]
            vmode = "zero_mask"
        elif det["is_zero_carrier"]:
            zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(5)]
            vmode = "sign"
        else:
            vmode = "strict"

    all_ctrl = zero_masks + planted_masks
    word_cx_ops, piv_qubits, M_word = synthesize_word_basis_transform(all_ctrl, n_word_bits=35, word_offset=11)
    borrow_wires = piv_qubits[: len(zero_masks)]
    planted_wires = piv_qubits[len(zero_masks) :]

    dt_bits = (unpack_bits_35(delta) @ M_word.T) & 1
    delta_t_base = pack_bits_35(dt_bits, j=5)

    cx_br = []
    if gl11_M is not None:
        assert not planted_masks or np.array_equal(gl11_M[3:, 3:], np.eye(8, dtype=np.uint8)), (
            "Planted high controls require bank-preserving low-only GL(11,2) shear!"
        )
        cx_br = synthesize_affine_ops(gl11_M, gl11_c)
        delta_w, _ = rotate_table(delta_t_base, gl11_M, gl11_c)
    else:
        delta_w = delta_t_base.copy()

    rem8 = A % 8
    X_full, fan_full, high, low = eng112.tensor(delta_w, 8)
    H = len(X_full)
    H_steer = A // 8
    orig_rank = len(fan_full)
    T_mask = None

    # Check algebraic feasibility of 3|8 T-hyperplane before solving
    can_try_t = (
        use_t_hyperplane
        and rem8 > 0
        and (rem8 - 1) * orig_rank + 9 + len(planted_vecs) < H_steer
    )
    if can_try_t:
        X_m, fan_m, _, _ = eng112.tensor(delta_w[: A - rem8], 8)
        sd, plan, gm = choose_groups_140(X_m, fan_m, seed, nseeds_plane, use_beam_dt18=use_beam_dt18)
        lr = solve_exact_terminal_lift(
            delta_w, gm, low_bits=3, extra_base_vecs=planted_vecs if planted_vecs else None
        )
        if lr is not None:
            T_mask, groups = lr
        else:
            X, fan = X_full, fan_full
            extra = []
            if orig_rank < 30:
                from fold112 import folded
                X, fan, extra = folded(delta_w)
            sd, plan, groups = choose_groups_140(X, fan, seed, nseeds_plane, use_beam_dt18=use_beam_dt18)
            groups[-1].extend(extra)
    else:
        X, fan = X_full, fan_full
        extra = []
        if orig_rank < 30:
            from fold112 import folded
            X, fan, extra = folded(delta_w)
        sd, plan, groups = choose_groups_140(X, fan, seed, nseeds_plane, use_beam_dt18=use_beam_dt18)
        groups[-1].extend(extra)

    H_eff = (H - 1) if T_mask is not None else H

    # Apply g0-trim (move overflow pairs from groups[0] -> front of groups[1])
    if g0_cap is not None and len(groups[0]) > g0_cap:
        overflow = groups[0][g0_cap:]
        groups = [groups[0][:g0_cap], overflow + groups[1], groups[2]]

    e = Emit()
    e.ops.extend(word_cx_ops)
    base = eng112.basehi(H, 3)

    # Inject planted pure-high controls directly into base at 0 CCX!
    for qw, hv in zip(planted_wires, planted_vecs):
        assert qw not in base
        if T_mask is not None:
            assert (hv & T_mask).bit_count() % 2 == 0
        base[qw] = hv

    if T_mask is not None:
        assert all((v & T_mask).bit_count() % 2 == 0 for v in base.values())
        for g in groups:
            for _, _, _, u_h, v_h in g:
                assert (u_h & T_mask).bit_count() % 2 == 0
                assert (v_h & T_mask).bit_count() % 2 == 0

    live = base.copy()
    rng = np.random.default_rng(seed)
    birth = []
    pure = Lin()
    stack = []
    sign_high_nodes = []
    recomps = 0

    def record(t):
        nonlocal recomps
        if pure.add(live[t], 1 << len(birth)):
            birth.append((len(e.ops), t))
        else:
            recomps += 1

    for t in live:
        record(t)

    def in_T(z: int) -> bool:
        return T_mask is None or ((z & T_mask).bit_count() % 2 == 0)

    # Borrowed invariant-zero quadratic anchors
    used_qp = set()
    if borrow_wires:
        S_cur = d._span(live.values())
        cands = []
        for qa, qb in itertools.combinations(range(3, 11), 2):
            z = live[qa] & live[qb]
            if in_T(z):
                cands.append((1 << qa, 1 << qb, z, (qa, qb)))
        for _ in range(2048):
            if len(cands) >= len(borrow_wires) + 16:
                break
            ma = int(rng.integers(1, 256)) << 3
            mb = int(rng.integers(1, 256)) << 3
            if ma != mb:
                z = dot(ma, live) & dot(mb, live)
                if in_T(z):
                    cands.append((ma, mb, z, None))
        for qt in borrow_wires:
            for um, vm, z, qp in cands:
                if d._solve(S_cur, z) is None:
                    e.gate(um, vm, 1 << qt, "sign_compute")
                    live[qt] = z
                    base[qt] = z
                    record(qt)
                    d._add(S_cur, z)
                    sign_high_nodes.append((qt, um, vm))
                    if qp is not None:
                        used_qp.add(qp)
                    break
            else:
                raise ValueError("Could not find T-compatible sign_high anchors")

    protected = list(base.values())
    anchors = []
    slots = []
    ll = Lin((x, 1 << j_i) for j_i, x in enumerate([85, 102, 120]))

    def addlow(n):
        while len(stack) < n:
            am, bm, z = plan[len(stack)]
            am, bm = dot(am, [1, 2, 4] + slots), dot(bm, [1, 2, 4] + slots)
            t = e.scratch(am, bm, "low")
            stack.append((t, am, bm))
            slots.append(1 << t)
            assert ll.add(z, 1 << t)

    steps = 0
    twos = 0

    def new(goals, bud):
        nonlocal steps, twos
        steps += 1
        if steps > 320:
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
        for o, am, bm, xh, yh in pending:
            u = d._solve(B, xh)
            v = d._solve(B, yh)
            if u is None or v is None:
                left.append((o, am, bm, xh, yh))
                continue
            e.gate(u ^ ll.solve(bm), v ^ ll.solve(am), o << 11, "writes")
            w.accumulate(high, xh & yh, o)
            w.accumulate(low, (am & bm) << 1, o)
        return left

    def directions(g):
        return [z for r in g for z in r[3:]]

    def need(targets):
        S = d._span(live.values())
        return [v for v in targets if d._add(S, v) is None]

    def budget(k):
        gap = H_eff + 2 - 2 * len(live) - k
        if speed >= 8 and gap <= cap:
            return min(1 << 22, max(1024, int(speed * (2 ** max(0, gap + 1)))))
        if speed >= 4 and gap <= cap:
            return min(1 << 20, max(512, int(speed * (2 ** max(0, gap + 1)))))
        return 0 if gap > cap else min(1 << 18, max(128, int(speed * (2 ** max(0, gap + 1)))))

    start_low = 2 if groups[0] else 3
    addlow(start_low)
    active_groups = groups if groups[0] else groups[1:]
    allpairs = sum(active_groups, [])
    avail_qp = [qp for qp in itertools.combinations(range(3, 11), 2) if qp not in used_qp]
    ls = len(active_groups[0]) if locksize is None else min(locksize, len(active_groups[0]))
    lock = allpairs[:ls]
    default_iq = max(6, min(14, 22 - len(borrow_wires) - len(planted_wires)))
    iq_use = default_iq if iq is None else iq

    q_idx = 0
    while e.free:
        dim = len(live)
        goals = need(directions(allpairs) + ([] if T_mask is not None else high))
        if not goals:
            break
        prefix = need(directions(lock))
        if q_idx < iq_use:
            S = d._span(live.values())
            pair = None
            for qa, qb in avail_qp:
                z = live[qa] & live[qb]
                if in_T(z) and d._solve(S, z) is None:
                    pair = (1 << qa, 1 << qb, z)
                    break
            if pair is None:
                for _ in range(1024):
                    um = int(rng.integers(1, 256)) << 3
                    vm = int(rng.integers(1, 256)) << 3
                    z = dot(um, live) & dot(vm, live)
                    if in_T(z) and d._solve(S, z) is None:
                        pair = (um, vm, z)
                        break
            if pair is None:
                # Sample from all live non-const wires (e.g. when T_mask cuts degree-2 q3..q10 space)
                live_nc = [k_w for k_w in live if k_w != 128]
                nl = len(live_nc)
                for _ in range(2048):
                    k1 = int(rng.integers(1, min(5, nl) + 1))
                    k2 = int(rng.integers(1, min(5, nl) + 1))
                    um = 0
                    for idx_w in rng.choice(nl, size=k1, replace=False):
                        um |= 1 << live_nc[int(idx_w)]
                    vm = 0
                    for idx_w in rng.choice(nl, size=k2, replace=False):
                        vm |= 1 << live_nc[int(idx_w)]
                    if um == vm:
                        continue
                    z = dot(um, live) & dot(vm, live)
                    if in_T(z) and d._solve(S, z) is None:
                        pair = (um, vm, z)
                        break
            if pair is None:
                # Stop anchor phase early and switch directly to steered prefix!
                iq_use = q_idx
                continue
            q_idx += 1
            t = e.alloc()
            eng112.record_product(e, live, pair, t, "high")
            record(t)
            anchors.append(pair[2])
            steps += 1
            if q_idx == iq_use:
                if nanchor == 0:
                    anchors = []
                else:
                    tail = protected + directions(
                        allpairs[max(16, len(allpairs) - (H_eff - len(base)) // 2 + 6, len(active_groups[0])) :]
                    )
                    keep = d._intersect_spans(anchors, tail, H)
                    anchors = (
                        (keep + anchors)[:nanchor]
                        if len(keep) >= nanchor
                        else [v for v, _ in d._span(keep + anchors).values()][:nanchor]
                    )
        else:
            threshold = min(cap, 14) if dim >= max(40, H_eff // 2 - 24) else 5
            if speed >= 4 and dim >= 75 and cap >= 17:
                threshold = 17
            count = min(len(goals), max(1, len(prefix), H_eff + 2 - 2 * dim - threshold))
            p = d._steer_cut_call(H, live, goals[:count], rng, 262144 if threshold > 14 else 65536, 1)
            if p is None:
                p = d._steer_cut_call(H, live, goals, rng, 16384, 1)
            if p is None:
                p = d._coset_2and_call(H, live, goals[:1], rng, max_tries=64)
                if p is None:
                    raise ValueError("prefix 2-AND failed")
                twos += 1
            t = e.alloc()
            eng112.record_product(e, live, p, t, "high")
            record(t)
            steps += 1

    for idx, group in enumerate(active_groups):
        remaining = sum(active_groups[idx + 1 :], [])

        def keep_for(g):
            return d._intersect_spans(list(live.values()), protected + directions(g), H)

        if idx:
            if not e.free:
                release(anchors + keep_for(group + remaining))
            addlow(start_low + idx)
        todo = writes(group)
        while todo:
            keep = keep_for(todo + remaining)
            dead = len(live) - len(d._span(keep + anchors))
            quota = max(dead, 2) if (idx or dead >= 2) else min(18, len(need(directions(todo))))
            quota = min(quota, max(2, len(live) - len(d._span(protected + anchors)) - 4))
            commit = []
            S = d._span(live.values())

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
                            for ip, xp in enumerate(pending):
                                d._add(S, xp, 1 << ip)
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

    recomp_w = recomps
    for i, x_lo in enumerate(low):
        e.lin(ll.solve((x_lo ^ (255 if x_lo & 1 else 0)) >> 1), 1 << i)
    for t, am, bm in reversed(stack):
        e.undo(t, am, bm)

    while any(pure.reduce(xh)[0] for xh in high):
        if not e.free:
            release(anchors)
        missing = [xh for xh in high if pure.reduce(xh)[0]]
        new(missing, budget(len(missing)))

    best_term = None
    for br in range(12):
        end0 = combo_hmr_multi_cczif(base, live, H, max_ccz=0, try_conjugated=False, seed=seed + 37 * br)
        if end0 is not None:
            if best_term is None or float(br) < best_term[0]:
                best_term = (float(br), list(e.ops), set(e.free), dict(e.stats), end0)
            break
        if max_ccz > 0:
            endc = combo_hmr_multi_cczif(
                base, live, H, max_ccz=min(max_ccz, 8), try_conjugated=True, conj_tries=120, seed=seed + 37 * br
            )
            if endc is not None:
                n_ccz = sum(
                    sum(1 for t in ev[2] if len(t) == 3)
                    if ev[0] == "M"
                    else (len(ev[3]) if ev[0] == "M_CONJ" else 0)
                    for ev in endc
                )
                if best_term is None or br + 0.5 * n_ccz < best_term[0]:
                    best_term = (br + 0.5 * n_ccz, list(e.ops), set(e.free), dict(e.stats), endc)
                if n_ccz <= 1:
                    break
        if best_term is not None and br + 1 >= best_term[0]:
            break
        if not e.free:
            release(anchors)
        known = protected[1:] + anchors
        B = d._lookup(live)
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

    assert best_term is not None, "No terminal schedule found"
    _, e.ops, e.free, e.stats, end = best_term
    emit_hmr_events(e, end)

    adds = {}
    for i, xh in enumerate(high):
        for jb in each(pure.solve(xh)):
            adds[jb] = adds.get(jb, 0) ^ (1 << i)
    for jb in sorted(adds, reverse=True):
        pos, qw = birth[jb]
        e.ops[pos:pos] = broadcast(1 << qw, adds[jb])

    for qt, um, vm in reversed(sign_high_nodes):
        qtmp = e.alloc()
        e.ops.extend([("CX", qt, qtmp), ("CX", qtmp, qt)])
        e.undo(qtmp, um, vm)
    e.ops.extend(reversed(word_cx_ops))
    assert len(e.free) == 82, f"Expected 82 free scratch wires, got {len(e.free)}"

    full_ops = cx_br + e.ops + list(reversed(cx_br))
    raw = serialize_ops(full_ops, j=5, ns=11)
    nx = sum(o[0] == "CCX" for o in full_ops)
    nz = sum(o[0] == "CCZ" for o in full_ops)
    meta = dict(
        engine="engine38_140",
        A=A,
        H=H,
        H_eff=H_eff,
        t_hyperplane=T_mask is not None,
        mode=vmode,
        n_borrow_zero=len(borrow_wires),
        n_planted_high=len(planted_wires),
        g0_cap=g0_cap,
        locksize=ls,
        iq=iq_use,
        nanchor=nanchor,
        seed=seed,
        plane_seed=sd,
        rank=orig_rank,
        groups=list(map(len, groups)),
        components=dict(e.stats),
        recomp_w=recomp_w,
        twos=twos,
        terminal_bridges=e.stats.get("terminal", 0),
        ccx=nx,
        ccz_if=nz,
        expected_one_way=nx + 0.5 * nz,
        bracket_cx_x=len(cx_br),
        word_cx=len(word_cx_ops),
        zero_rels=zero_masks,
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    return raw, meta, vmode
